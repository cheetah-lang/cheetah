## Cheetah

Cheetah is a small experimental DSL for CUDA/C++ metaprogramming in Python.

It lets you define kernels and helper functions in Python using a typed, expression-based API and then render them to CUDA/C++ source code. You can also express dataflow-friendly index relationships (loops, vectorization, scoped constraints) and emit inline PTX when needed.

> Note on tensors: Tensor support is explicitly targeted at PyTorch and is fairly minimal. It primarily exists to help generate wrapper code for PyTorch CUDA plugins (e.g., `torch::Tensor` arguments/allocations) rather than as a full tensor programming model.

### Status
- Early-stage and research-oriented. Expect rough edges and breaking changes.

## Installation

```bash
# from the repo root
pip install -e .
```

If you want to compile and run the produced code with PyTorch/pybind11, you will need a CUDA toolchain and the usual Torch extension build deps installed.


## Public API (User Guide)

This section is a practical guide to the API with examples and line-by-line explanations.

### Types (`cheetah.api.ty`)
- **Primitives**: `ty.i32`, `ty.u32`, `ty.f32`, `ty.bool`, `ty.bf16`, `ty.f16`, `ty.f64`, etc.
- **Pointers**: `ty.ptr_mut(elem)`, `ty.ptr_const(elem)`, `ty.ptr_volatile(elem)`; use `None` elem for `void*`.
- **Tensors (PyTorch-focused)**: `ty.tensor_mut(elem)`, `ty.tensor_const(elem)` (emitted as `torch::Tensor` with corresponding dtype). Intended primarily for wrapper code in Torch extensions.

### Declaring functions
- **Kernel** (CUDA `__global__`, must return `void`):
  ```python
  @ch.kernel(ch.Params(n=ty.u32, x=ty.ptr_mut(ty.i32)))
  def mul2(n, x):
      ...
  ```
- **Helper function** (host/device options, optional return type):
  ```python
  @ch.fn(ch.Params(a=ty.i32, b=ty.i32), device=True, force_inline=True, ret=ty.i32)
  def add(a, b):
      return a + b
  ```

### Expressions and operators
- Standard numeric and comparison ops: `+ - * / // % << >> < <= > >= == !=`.
  - `/` is float-only; `//` is int-only.
- Logical ops: `&& ||` via `ch.and_(...)`, `ch.or_(...)`, `ch.not_(x)` or overloaded for `Expr`.
- Pointers: `ptr.val` for load/store, `ptr.offset(i)`, `ptr[i]` for indexing.
- Casts: `expr.cast(ty.i32)` and pointer casts; tensors can cast to pointer via their data pointer.
- Raw code: `ch.raw_expr("...$name...", out_ty, name=expr)` and `ch.raw_stmt("...$0...", expr)`.

### Control flow
- If:
  ```python
  with ch.if_(cond):
      ...
  ```
- If/Else that returns a value:
  ```python
  result = ch.cond(cond, then=lambda: expr1, else_=lambda: expr2)
  ```
- If/Else (structured):
  ```python
  with ch.if_else(cond) as h:
      with h.then():
          ...
      with h.else_():
          ...
  ```
- For:
  ```python
  with ch.for_(lo, hi, step, unroll=True) as i:
      ...
  ```
- Return: `ch.ret([expr])`

### CUDA grid/thread builtins
- `ch.thread_idx_x/y/z()`, `ch.block_idx_x/y/z()`, `ch.block_dim_x/y/z()`, `ch.grid_dim_x/y/z()`.

### Memory utilities
- Stack/shared/tensor allocations:
  - `ch.alloc(ty, init=..., name=...)`, `ch.alloc_array(ty, count)`
  - `ch.alloc_shared(ty)`, `ch.alloc_shared_array(ty, count)`, `ch.alloc_extern_shared(ty)`
  - `ch.alloc_tensor(ty, count)` → `torch::Tensor`

### Inline PTX
- Mixed positional/named outputs/inputs, volatile, memory clobber:
  ```python
  (out.val,) = ch.asm("add.u32 $0, $a, $b;", ty.u32, a=a, b=b)
  v = ch.asm("mov.u32 $0, %clock;", ch.AsmVolatile(), ty.u32)
  ```

### Index tools (`cheetah.index_tools`)
Index tools automate various index equations. 

The structure is as follows:
- Dimensions are created. They have a range of values and can be turned into indices.
- Equations (possibly restrained to certain *scopes*) relate different dimensions to each other
  - e.g. if `matrix_dim = (row_dim,col_dim)`
    - `|matrix_dim| = |row_dim| * |col_dim|`
    - `matrix_idx = row_idx * |col_dim| + col_idx`
- Dimensions can only be turned into indices if the sizes of all dimensions have been solved
- During runtime, the values of certain indices are set and used to solve for other indices.
- Scopes can be invoked to temporarily set certain equations to be active

Code pattern:
- Dimensions and scope-local equations:
  - `dims = ixt.Dims()`: creates a dimensions object
  - `N = dims.new_dim("N", 1<<20)`; `B = dims.new_dim("B")`; `T = dims.new_dim("T", 1024)`: create dimensions with optional specified range
  - `dims.eq(N, (B, T))` means `B` has range `1<<20/1024=1024` and `N = B * 1024 + T`.
- Scopes: `s = dims.new_scope("name")`; attach equations inside `with dims.scope(s): ...`.
- Solve sizes and produce `Indices`: `ix = dims.init()`.
- Set runtime indices: `ix.set_index(B, ch.block_idx_x())`; use resolved indices: `ix[N]`.
- Loop/vectorize helpers: `with ix.loop(dim[, unroll])`, `with ix.vectorize(dim, size)`.

### Rendering and optional binding
- Basic:
  ```python
  code = ch.render(kernel_or_fn, headers=["cuda_runtime.h"])
  ```
- Export name and multiple entry points:
  ```python
  code = ch.render(("export_name", kernel))
  code = ch.render([kernel1, ("name2", kernel2)])
  ```
- PyBind11 stub (single binding):
  ```python
  code = ch.render(("mul2", kernel), headers=["torch/extension.h"], bind=True, bind_name="mul2")
  ```


## Worked examples 

### Example 1: Minimal kernel
```python
import cheetah.api as ch
from cheetah.api import ty

@ch.kernel(ch.Params(n=ty.u32, x=ty.ptr_mut(ty.i32)))
def mul2(n, x):
    i = ch.block_idx_x() * ch.block_dim_x() + ch.thread_idx_x()
    with ch.if_(i < n):
        x[i] *= 2

src = ch.render(mul2)
```
- Line 1–2: Import the API and types.
- Line 4: Declare a CUDA kernel with params `n: u32`, `x: int32*` (mutable).
- Line 5: Define the kernel body.
- Line 6: Compute global thread index along x-dimension.
- Line 7–8: Guard the update if `i < n`; multiply `x[i]` by 2 (load/update/store on pointer).
- Line 10: Render to CUDA/C++ source.

### Example 2: Inline PTX
```python
@ch.kernel(ch.Params(out=ty.ptr_mut(ty.u32), a=ty.u32, b=ty.u32))
def add_u32(out, a, b):
    (out.val,) = ch.asm("add.u32 $0, $a, $b;", ty.u32, a=a, b=b)
```
- Line 1: Kernel takes `out` pointer and two `u32` scalars.
- Line 3: Emit PTX `add.u32` with one positional output `$0` (typed `u32`) and named inputs `$a`, `$b`. Assign the resulting expression to `*out` via `out.val`.

### Example 3: Shape/index constraints
```python
import cheetah.index_tools as ixt

dims = ixt.Dims()
N = dims.new_dim("N", 16 << 20)
T = dims.new_dim("T", 1024)
B = dims.new_dim("B")
dims.eq(N, (B, T))  # N = B * T

@ch.kernel(ch.Params(out=ty.ptr_mut(ty.f32), a=ty.ptr_const(ty.f32), b=ty.ptr_const(ty.f32)))
def add_vec(out, a, b):
    ix = dims.init()
    ix.set_index(T, ch.thread_idx_x())
    ix.set_index(B, ch.block_idx_x())
    out[ix[N]] = a[ix[N]] + b[ix[N]]

print(ch.render(add_vec))
```
- Lines 1–2: Import index tools and create a solver context.
- Lines 3–7: Define dimensions and constraint `N = B * T` with known `N` and `T`.
- Line 9: Declare a kernel operating on `float*` buffers.
- Line 11: Solve sizes; `dims.init()` checks equations and prepares `Indices`.
- Lines 12–13: Set runtime loop indices for `T` and `B` from CUDA builtins.
- Line 14: Use `ix[N]` (the resolved linear index) to compute addresses consistently.


## Gotchas and limitations (API behavior)
- **Global context**: The DSL uses a module-level `core.Context()` (`cheetah.api.ctx`). Definitions are not thread-safe; avoid interleaving builds.
- **Division rules**: `/` for floats; `//` for ints. Mismatches raise errors during IR building.
- **Pointer casts from tensors**: `expr.cast(ptr_ty)` will first resolve a tensor expression to its data pointer when needed.
- **Inline PTX placeholders**: `$name`/`$0` parsing is simple; stick to alnum/underscore names. Input/output sets must be disjoint.
- **Index solver strictness**: Equations must resolve to integers (no fractions). Over/under-constrained systems raise `DimsError` with scope context.
- **Name instrumentation**: Variable names are captured by AST rewriting at decoration time; dynamic contexts/REPL may degrade naming.


## Internals and codebase structure

This section explains how things are implemented and where to look in the repo.

### Major modules
- `cheetah/api.py`: User-facing DSL. Builds up a typed IR via operator overloading and context managers. Holds a global `core.Context()`.
- `cheetah/index_tools.py`: Dimension algebra and scoped equations (build-time) + an `Indices` runtime view that maps dims to expressions.
- `cheetah/internal/core_ir.py`: Core IR (types, expressions, blocks), type-checking/validation, function state machine, and builders.
- `cheetah/internal/codegen_ir.py`: A structured C++/CUDA codegen IR (types, expressions, statements, function decl/def) plus pretty printer with correct precedence and indentation.
- `cheetah/internal/core_to_codegen.py`: Lowering from core IR to codegen IR, inlining strategy, name generation, and header/pybind integration.
- `cheetah/internal/instrument.py`: AST instrumentation to register variable names so user names appear in generated code when possible.

### Data flow
1. You write Python using `cheetah.api` constructs.
2. The decorator (`@ch.kernel` / `@ch.fn`) instruments the function and records the body in the global `core.Context`.
3. `ch.render(...)` calls `internal/core_to_codegen.render(...)`:
   - Gathers transitive function dependencies.
   - Assigns export and internal names (with deconfliction and stable suffixing).
   - Walks all blocks, selecting expressions to inline, and lowering to `codegen_ir`.
   - Emits headers, prototypes, definitions, and optional pybind11 stub.

### Naming, inlining, and effects
- Naming comes from: user-assigned names (`ch.set_name`), instrumented locals/args, and synthesized prefixes by type.
- Expressions are inlined when pure and used once (with control/memory epoch checks to avoid reordering hazards).
- Side effects (ptr writes, control boundaries, raw code/asm, function calls) gate inlining and epoch increments.

### CUDA/Tensor types
- Primitive types are mapped to CUDA-compatible C++ types.
- Tensor values are emitted as `torch::Tensor` with dtype from the element primitive.

### Tests (pytest + golden files)
- This repo uses `pytest` for testing and golden files for codegen comparisons.
- Install test deps and run tests:
  ```bash
  pip install -e .[test]
  pytest
  ```
- Update goldens when you intend to change generated code shape:
  ```bash
  pytest --update-golden
  ```


## Building and loading generated code (optional)

To compile and load via PyTorch:
```python
from pathlib import Path
from torch.utils.cpp_extension import load

code = ch.render(("mul2", mul2), headers=["cuda_runtime.h", "torch/extension.h"], bind=True, bind_name="mul2")
(Path("/tmp")/"cheetah_mul2.cu").write_text(code)
module = load(name="cheetah_mul2", sources=["/tmp/cheetah_mul2.cu"], verbose=True)
```

## License
TBD.
