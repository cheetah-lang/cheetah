from contextlib import contextmanager
from typing import Optional, Iterator, no_type_check, Literal, cast, TypeAlias
from dataclasses import dataclass

import cheetah.internal.core_ir as core
import cheetah.internal.core_to_codegen as core_to_codegen
from cheetah.internal.instrument import instrument_function
from cheetah.internal.core_ir import prim_type, ptr_type, tensor_type

ctx = core.Context()


class Type:
    ctx: core.Context
    id: core.TypeId

    def __init__(self, ctx: core.Context, id: core.TypeId):
        self.ctx = ctx
        self.id = id

    def try_to_prim(self) -> Optional[core.Prim]:
        match core.type_content(self.id):
            case core.PrimType(prim):
                return prim
            case _:
                return None

    def try_to_ptr(self) -> Optional[tuple[Optional["Type"], core.Mutability]]:
        match core.type_content(self.id):
            case core.PtrType(mut, elem):
                if elem is not None:
                    elem_wrapper = Type(self.ctx, elem)
                else:
                    elem_wrapper = None
                return (elem_wrapper, mut)
            case _:
                return None

    def try_to_tensor(self) -> Optional[tuple[Optional["Type"], core.Mutability]]:
        match core.type_content(self.id):
            case core.TensorType(mut, elem):
                return (Type(self.ctx, elem), mut)
            case _:
                return None

    def __repr__(self):
        return f"Type({core.type_content(self.id)})"

    def __eq__(self, other):
        if not isinstance(other, Type):
            return False
        return self.ctx is other.ctx and self.id == other.id

    def __hash__(self):
        return hash((id(self.ctx), self.id))


class TypeBuilder:
    @property
    def i8(self) -> Type:
        global ctx
        return Type(ctx, prim_type(core.Prim.I8))

    @property
    def i16(self) -> Type:
        global ctx
        return Type(ctx, prim_type(core.Prim.I16))

    @property
    def i32(self) -> Type:
        global ctx
        return Type(ctx, prim_type(core.Prim.I32))

    @property
    def i64(self) -> Type:
        global ctx
        return Type(ctx, prim_type(core.Prim.I64))

    @property
    def ix2(self) -> Type:
        global ctx
        return Type(ctx, prim_type(core.Prim.I2))

    @property
    def ix4(self) -> Type:
        global ctx
        return Type(ctx, prim_type(core.Prim.I4))

    @property
    def u8(self) -> Type:
        global ctx
        return Type(ctx, prim_type(core.Prim.U8))

    @property
    def u16(self) -> Type:
        global ctx
        return Type(ctx, prim_type(core.Prim.U16))

    @property
    def u32(self) -> Type:
        global ctx
        return Type(ctx, prim_type(core.Prim.U32))

    @property
    def u64(self) -> Type:
        global ctx
        return Type(ctx, prim_type(core.Prim.U64))

    @property
    def bf16(self) -> Type:
        global ctx
        return Type(ctx, prim_type(core.Prim.BF16))

    @property
    def bf16x2(self) -> Type:
        global ctx
        return Type(ctx, prim_type(core.Prim.BF162))

    @property
    def f16(self) -> Type:
        global ctx
        return Type(ctx, prim_type(core.Prim.F16))

    @property
    def f32(self) -> Type:
        global ctx
        return Type(ctx, prim_type(core.Prim.F32))

    @property
    def f32x2(self) -> Type:
        global ctx
        return Type(ctx, prim_type(core.Prim.F322))

    @property
    def f64(self) -> Type:
        global ctx
        return Type(ctx, prim_type(core.Prim.F64))

    @property
    def bool(self) -> Type:
        global ctx
        return Type(ctx, prim_type(core.Prim.BOOL))

    def ptr(self, mut: core.Mutability, elem: Optional[Type]) -> Type:
        global ctx
        if elem is not None:
            elem_id = elem.id
        else:
            elem_id = None
        return Type(ctx, ptr_type(mut, elem_id))

    def ptr_const(self, elem: Optional[Type]) -> Type:
        return self.ptr(core.Mutability.CONST, elem)

    def ptr_mut(self, elem: Optional[Type]) -> Type:
        return self.ptr(core.Mutability.MUT, elem)

    def ptr_volatile(self, elem: Optional[Type]) -> Type:
        return self.ptr(core.Mutability.VOLATILE, elem)

    def tensor(self, mut: core.Mutability, elem: Type) -> Type:
        return Type(ctx, tensor_type(mut, elem.id))

    def tensor_const(self, elem: Type) -> Type:
        return self.tensor(core.Mutability.CONST, elem)

    def tensor_mut(self, elem: Type) -> Type:
        return self.tensor(core.Mutability.MUT, elem)


ty = TypeBuilder()


class Expr:
    ctx: core.Context
    id: core.VarId

    def __init__(self, ctx: core.Context, id: core.VarId):
        self.ctx = ctx
        self.id = id

    def _prim_type(self) -> core.Prim:
        match core.type_content(self.ctx.var_type(self.id)):
            case core.PrimType(prim):
                return prim
            case _:
                raise ValueError("Expected prim type")

    def type(self) -> Type:
        return Type(self.ctx, self.ctx.var_type(self.id))

    def const_like(self, value) -> "Expr":
        ty = self.ctx.var_type(self.id)
        return _to_expr(self.ctx, ty, value)

    def __add__(self, other) -> "Expr":
        other_expr = _to_expr(self.ctx, self.ctx.var_type(self.id), other)
        return Expr(
            self.ctx, self.ctx.add_bin_op(core.BinOp.ADD, self.id, other_expr.id)
        )

    def __radd__(self, other) -> "Expr":
        other_expr = _to_expr(self.ctx, self.ctx.var_type(self.id), other)
        return Expr(
            self.ctx, self.ctx.add_bin_op(core.BinOp.ADD, other_expr.id, self.id)
        )

    def __sub__(self, other) -> "Expr":
        other_expr = _to_expr(self.ctx, self.ctx.var_type(self.id), other)
        return Expr(
            self.ctx, self.ctx.add_bin_op(core.BinOp.SUB, self.id, other_expr.id)
        )

    def __rsub__(self, other) -> "Expr":
        other_expr = _to_expr(self.ctx, self.ctx.var_type(self.id), other)
        return Expr(
            self.ctx, self.ctx.add_bin_op(core.BinOp.SUB, other_expr.id, self.id)
        )

    def __mul__(self, other) -> "Expr":
        other_expr = _to_expr(self.ctx, self.ctx.var_type(self.id), other)
        return Expr(
            self.ctx, self.ctx.add_bin_op(core.BinOp.MUL, self.id, other_expr.id)
        )

    def __rmul__(self, other) -> "Expr":
        other_expr = _to_expr(self.ctx, self.ctx.var_type(self.id), other)
        return Expr(
            self.ctx, self.ctx.add_bin_op(core.BinOp.MUL, other_expr.id, self.id)
        )

    def __truediv__(self, other) -> "Expr":
        prim = self._prim_type()
        if prim not in core.prims_float:
            raise ValueError("Cannot divide integers with '/'; use '//' instead")
        other_expr = _to_expr(self.ctx, self.ctx.var_type(self.id), other)
        return Expr(
            self.ctx, self.ctx.add_bin_op(core.BinOp.DIV, self.id, other_expr.id)
        )

    def __rtruediv__(self, other) -> "Expr":
        prim = self._prim_type()
        if prim not in core.prims_float:
            raise ValueError("Cannot divide integers with '/'; use '//' instead")
        other_expr = _to_expr(self.ctx, self.ctx.var_type(self.id), other)
        return Expr(
            self.ctx, self.ctx.add_bin_op(core.BinOp.DIV, other_expr.id, self.id)
        )

    def __floordiv__(self, other) -> "Expr":
        prim = self._prim_type()
        if prim not in core.prims_int:
            raise ValueError("Cannot divide floats with '//'; use '/' instead")
        other_expr = _to_expr(self.ctx, self.ctx.var_type(self.id), other)
        return Expr(
            self.ctx, self.ctx.add_bin_op(core.BinOp.DIV, self.id, other_expr.id)
        )

    def __rfloordiv__(self, other) -> "Expr":
        prim = self._prim_type()
        if prim not in core.prims_int:
            raise ValueError("Cannot divide floats with '//'; use '/' instead")
        other_expr = _to_expr(self.ctx, self.ctx.var_type(self.id), other)
        return Expr(
            self.ctx, self.ctx.add_bin_op(core.BinOp.DIV, other_expr.id, self.id)
        )

    def __rshift__(self, other) -> "Expr":
        other_expr = _to_expr(self.ctx, self.ctx.var_type(self.id), other)
        return Expr(
            self.ctx, self.ctx.add_bin_op(core.BinOp.BIT_RSHIFT, self.id, other_expr.id)
        )

    def __lshift__(self, other) -> "Expr":
        other_expr = _to_expr(self.ctx, self.ctx.var_type(self.id), other)
        return Expr(
            self.ctx, self.ctx.add_bin_op(core.BinOp.BIT_LSHIFT, self.id, other_expr.id)
        )

    def __mod__(self, other) -> "Expr":
        other_expr = _to_expr(self.ctx, self.ctx.var_type(self.id), other)
        return Expr(
            self.ctx, self.ctx.add_bin_op(core.BinOp.MOD, self.id, other_expr.id)
        )

    def __rmod__(self, other) -> "Expr":
        other_expr = _to_expr(self.ctx, self.ctx.var_type(self.id), other)
        return Expr(
            self.ctx, self.ctx.add_bin_op(core.BinOp.MOD, other_expr.id, self.id)
        )

    @no_type_check
    def __eq__(self, other) -> "Expr":
        other_expr = _to_expr(self.ctx, self.ctx.var_type(self.id), other)
        return Expr(
            self.ctx, self.ctx.add_bin_op(core.BinOp.EQ, self.id, other_expr.id)
        )

    @no_type_check
    def __ne__(self, other) -> "Expr":
        other_expr = _to_expr(self.ctx, self.ctx.var_type(self.id), other)
        return Expr(
            self.ctx, self.ctx.add_bin_op(core.BinOp.NE, self.id, other_expr.id)
        )

    def __lt__(self, other) -> "Expr":
        other_expr = _to_expr(self.ctx, self.ctx.var_type(self.id), other)
        return Expr(
            self.ctx, self.ctx.add_bin_op(core.BinOp.LT, self.id, other_expr.id)
        )

    def __le__(self, other) -> "Expr":
        other_expr = _to_expr(self.ctx, self.ctx.var_type(self.id), other)
        return Expr(
            self.ctx, self.ctx.add_bin_op(core.BinOp.LE, self.id, other_expr.id)
        )

    def __gt__(self, other) -> "Expr":
        other_expr = _to_expr(self.ctx, self.ctx.var_type(self.id), other)
        return Expr(
            self.ctx, self.ctx.add_bin_op(core.BinOp.GT, self.id, other_expr.id)
        )

    def __ge__(self, other) -> "Expr":
        other_expr = _to_expr(self.ctx, self.ctx.var_type(self.id), other)
        return Expr(
            self.ctx, self.ctx.add_bin_op(core.BinOp.GE, self.id, other_expr.id)
        )

    def __rshift__(self, other) -> "Expr":
        other_expr = _to_expr(self.ctx, self.ctx.var_type(self.id), other)
        return Expr(
            self.ctx, self.ctx.add_bin_op(core.BinOp.BIT_RSHIFT, self.id, other_expr.id)
        )

    def __lshift__(self, other) -> "Expr":
        other_expr = _to_expr(self.ctx, self.ctx.var_type(self.id), other)
        return Expr(
            self.ctx, self.ctx.add_bin_op(core.BinOp.BIT_LSHIFT, self.id, other_expr.id)
        )

    @property
    def val(self) -> "Expr":
        return Expr(self.ctx, self.ctx.add_ptr_read(self.id))

    @val.setter
    def val(self, value) -> None:
        ty = self.ctx.var_type(self.id)
        ty_content = core.type_content(ty)
        if not isinstance(ty_content, core.PtrType):
            raise ValueError("Expected pointer type")
        elem_ty = ty_content.elem
        if elem_ty is None:
            raise ValueError("Cannot write to void pointer")
        value_expr = _to_expr(self.ctx, elem_ty, value)
        self.ctx.add_ptr_write(self.id, value_expr.id)

    def id_repr(self, id):
        ty = self.ctx.var_type(id)
        ty_content = core.type_content(ty)
        return f"Expr({ty_content})"

    def __repr__(self):
        return self.id_repr(self.id)

    def offset(self, index) -> "Expr":
        index_expr = _to_expr(self.ctx, core.prim_type(core.Prim.I32), index)
        return Expr(self.ctx, self.ctx.add_ptr_offset(self.id, index_expr.id))

    def __getitem__(self, index) -> "Expr":
        return self.offset(index).val

    def __setitem__(self, index, value) -> None:
        self.offset(index).val = value

    def cast(self, cast_ptr_type: Type) -> "Expr":
        ty_content = core.type_content(cast_ptr_type.id)
        if isinstance(ty_content, core.PrimType):
            return Expr(self.ctx, self.ctx.add_prim_cast(self.id, ty_content.prim))
        elif isinstance(ty_content, core.PtrType):
            if isinstance(core.type_content(self.type().id), core.TensorType):
                # first, cast to data_ptr
                ptr_type = ty.ptr(ty_content.mut, None)
                ptr = raw_expr(
                    "$self.data_ptr()",
                    ptr_type,
                    self=self,
                )
                assert type(ptr) == Expr
                id = ptr.id
            else:
                id = self.id
            return Expr(
                self.ctx,
                self.ctx.add_ptr_cast(id, ty_content.mut, ty_content.elem),
            )
        else:
            raise ValueError("Unsupported type for cast")


def _to_expr(ctx: core.Context, ty: core.TypeId, value) -> Expr:
    if isinstance(value, Expr):
        return value
    ty_content = core.type_content(ty)
    if not isinstance(ty_content, core.PrimType):
        raise ValueError(f"Expected primitive type, got {ty_content}")
    prim = ty_content.prim
    if prim in core.prims_int:
        if isinstance(value, int):
            return Expr(ctx, ctx.add_int_lit(value, prim))
        else:
            raise ValueError(f"Expected int, got {value}")
    elif prim in core.prims_float:
        if isinstance(value, int):
            return Expr(ctx, ctx.add_float_lit(float(value), prim))
        elif isinstance(value, float):
            return Expr(ctx, ctx.add_float_lit(value, prim))
        else:
            raise ValueError(f"Expected float, got {value}")
    elif prim == core.Prim.BOOL:
        if isinstance(value, bool):
            return Expr(ctx, ctx.add_bool_lit(value))
        else:
            raise ValueError(f"Expected bool, got {value}")
    else:
        raise ValueError(f"Unsupported prim {prim}")


def const(value, ty: Type) -> Expr:
    if isinstance(value, Expr):
        raise ValueError("Expected constant value")
    return _to_expr(ctx, ty.id, value)


def set_name(name: str, val, force: bool = False) -> None:
    if isinstance(val, Expr):
        val.ctx.set_name(val.id, name, force=force)


@contextmanager
def if_(cond: Expr):
    cond_id = cond.id
    cond.ctx.begin_if(cond_id)
    cond.ctx.begin_if_then()
    yield
    cond.ctx.finish_if_then()
    cond.ctx.finish_if()


class IfElseHandle:
    ctx: core.Context

    def __init__(self, ctx: core.Context):
        self.ctx = ctx

    @contextmanager
    def then(self):
        self.ctx.begin_if_then()
        yield
        self.ctx.finish_if_then()

    @contextmanager
    def else_(self):
        self.ctx.begin_if_else()
        yield
        self.ctx.finish_if_else()


@contextmanager
def if_else(cond) -> Iterator[IfElseHandle]:
    cond_id = _to_expr(ctx, prim_type(core.Prim.BOOL), cond).id
    cond.ctx.begin_if(cond_id)
    yield IfElseHandle(cond.ctx)
    cond.ctx.finish_if()


def cond(cond, then, else_):
    cond_id = _to_expr(ctx, prim_type(core.Prim.BOOL), cond).id
    cond.ctx.begin_if(cond_id)
    cond.ctx.begin_if_then()
    val_then = then()
    if val_then is not None and not isinstance(val_then, Expr):
        raise ValueError("Expected an expression from 'then' block")
    cond.ctx.finish_if_then(None if val_then is None else val_then.id)
    cond.ctx.begin_if_else()
    val_else = else_()
    if val_else is not None and not isinstance(val_else, Expr):
        raise ValueError("Expected an expression from 'else' block")
    cond.ctx.finish_if_else(None if val_else is None else val_else.id)
    return Expr(ctx, cond.ctx.finish_if())


@contextmanager
def for_(
    a: Expr | int,
    b: Optional[Expr | int] = None,
    c: Optional[Expr | int] = None,
    /,
    *,
    unroll: Optional[int | Literal[True]] = None,
) -> Iterator[Expr]:
    prim_type_id = prim_type(core.Prim.I32)
    if a is not None and isinstance(a, Expr):
        prim_type_id = ctx.var_type(a.id)
    if b is not None and isinstance(b, Expr):
        prim_type_id = ctx.var_type(b.id)
    if c is not None and isinstance(c, Expr):
        prim_type_id = ctx.var_type(c.id)
    if a is not None:
        a = _to_expr(ctx, prim_type_id, a)
    if b is not None:
        b = _to_expr(ctx, prim_type_id, b)
    if c is not None:
        c = _to_expr(ctx, prim_type_id, c)
    match (a, b, c):
        case (a_expr, None, None):
            lo, hi, step = a_expr.const_like(0), a_expr, a_expr.const_like(1)
        case (a_expr, b_expr, None):
            assert b_expr is not None
            lo, hi, step = a_expr, b_expr, a_expr.const_like(1)
        case (a_expr, b_expr, c_expr):
            assert b_expr is not None
            assert c_expr is not None
            lo, hi, step = a_expr, b_expr, c_expr
        case _:
            raise ValueError("Invalid arguments")
    loop_var = a.ctx.begin_for(lo.id, hi.id, step.id, unroll=unroll)
    yield Expr(a.ctx, loop_var)
    a.ctx.finish_for()


def ret(value: Expr | None = None) -> None:
    if value is not None:
        ctx.add_ret(value.id, None)
    else:
        ctx.add_ret(None, None)


def alloc(ty: Type, init=None, name=None) -> Expr:
    result = Expr(ty.ctx, ty.ctx.add_stack_alloc(ty.id, 1))
    if init is not None:
        result.val = init
    if name is not None:
        set_name(name, result)
    return result


def alloc_array(ty: Type, count: int) -> Expr:
    return Expr(ctx, ctx.add_stack_alloc(ty.id, count))


def alloc_shared(ty: Type) -> Expr:
    return Expr(ty.ctx, ty.ctx.add_shared_alloc(ty.id, 1))


def alloc_shared_array(ty: Type, count: int) -> Expr:
    return Expr(ty.ctx, ty.ctx.add_shared_alloc(ty.id, count))


def alloc_extern_shared(ty: Type) -> Expr:
    return Expr(ty.ctx, ty.ctx.add_extern_shared_alloc(ty.id))


def alloc_tensor(ty: Type, count: int) -> Expr:
    return Expr(ty.ctx, ty.ctx.add_tensor_alloc(ty.id, count))


def and_(*args) -> Expr:
    global ctx
    if not args:
        return Expr(ctx, ctx.add_bool_lit(True))
    result = args[0]
    for arg in args[1:]:
        result = Expr(
            ctx,
            ctx.add_bin_op(
                core.BinOp.LOG_AND,
                result.id,
                _to_expr(ctx, prim_type(core.Prim.BOOL), arg).id,
            ),
        )
    return result


def or_(*args) -> Expr:
    global ctx
    if not args:
        return Expr(ctx, ctx.add_bool_lit(False))
    result = args[0]
    for arg in args[1:]:
        result = Expr(
            ctx,
            ctx.add_bin_op(
                core.BinOp.LOG_OR,
                result.id,
                _to_expr(ctx, prim_type(core.Prim.BOOL), arg).id,
            ),
        )
    return result


def not_(arg):
    return Expr(
        ctx,
        ctx.add_un_op(core.UnOp.NOT, _to_expr(ctx, prim_type(core.Prim.BOOL), arg).id),
    )


def raw_expr(
    src: str, out_ty: Optional[Type] = None, /, *args: Expr, **kwargs: Expr
) -> Optional[Expr]:
    out_ty_id = out_ty.id if out_ty is not None else None
    assert "out_ty" not in kwargs, "out_ty cannot be passed as a keyword argument"
    result = ctx.add_raw_expr(
        src,
        out_ty_id,
        [arg.id for arg in args],
        {name: arg.id for name, arg in kwargs.items()},
    )
    if result is None:
        return None
    return Expr(ctx, result)


def raw_stmt(src: str, /, *args: Expr, **kwargs: Expr) -> None:
    # TODO: Harmonize acronyms
    ctx.add_raw_stat(
        src, [arg.id for arg in args], {name: arg.id for name, arg in kwargs.items()}
    )


@dataclass(frozen=True)
class AsmVolatile:
    volatile: bool = True


@dataclass(frozen=True)
class AsmMemoryClobber:
    memory_clobber: bool = True


AsmOperand: TypeAlias = Type | Expr
AsmOption: TypeAlias = AsmOperand | AsmVolatile | AsmMemoryClobber


def asm(
    src: str, *args: AsmOption, **kwargs: AsmOperand
) -> tuple[Expr, ...] | dict[str | int, Expr]:
    volatile = False
    memory_clobber = False

    all_operands: list[tuple[str | int, AsmOperand]] = []
    for arg in args:
        if isinstance(arg, AsmVolatile):
            volatile = arg.volatile
        elif isinstance(arg, AsmMemoryClobber):
            memory_clobber = arg.memory_clobber
        else:
            all_operands.append((len(all_operands), arg))
    for kwarg_name, arg in kwargs.items():
        all_operands.append((kwarg_name, arg))

    out_operands: list[tuple[str | int, Type]] = []
    in_operands: list[tuple[str | int, Expr]] = []

    for name, arg in all_operands:
        if isinstance(arg, Type):
            out_operands.append((name, arg))
        elif isinstance(arg, Expr):
            in_operands.append((name, arg))
        # in the future, add tuple support for '+' and '=' ptx constraints
        else:
            raise ValueError(f"Invalid argument {name}: {arg}")

    out_operands_core: list[tuple[str, core.PtxOutModifier, core.TypeId]] = []
    for name, ty in out_operands:
        out_operands_core.append((str(name), "=", ty.id))
    in_operands_core: list[tuple[str, core.VarId]] = []
    for name, arg in in_operands:
        in_operands_core.append((str(name), arg.id))

    result = ctx.add_raw_asm(
        src, out_operands_core, in_operands_core, volatile, memory_clobber
    )
    if all(isinstance(name, int) for name, _ in out_operands):
        return tuple(Expr(ctx, val) for val in result)
    else:
        return {name: Expr(ctx, val) for (name, _), val in zip(out_operands, result)}


def asm_volatile(
    src: str, *args: AsmOption, **kwargs: AsmOperand
) -> tuple[Expr, ...] | dict[str | int, Expr]:
    return asm(src, AsmVolatile(), *args, **kwargs)


def thread_idx_x() -> Expr:
    return Expr(ctx, ctx.add_thread_idx_x())


def thread_idx_y() -> Expr:
    return Expr(ctx, ctx.add_thread_idx_y())


def block_dim_x() -> Expr:
    return Expr(ctx, ctx.add_block_dim_x())


def block_dim_y() -> Expr:
    return Expr(ctx, ctx.add_block_dim_y())


def block_dim_z() -> Expr:
    return Expr(ctx, ctx.add_block_dim_z())


def block_idx_x() -> Expr:
    return Expr(ctx, ctx.add_block_idx_x())


def block_idx_y() -> Expr:
    return Expr(ctx, ctx.add_block_idx_y())


def block_idx_z() -> Expr:
    return Expr(ctx, ctx.add_block_idx_z())


def grid_dim_x() -> Expr:
    return Expr(ctx, ctx.add_grid_dim_x())


def grid_dim_y() -> Expr:
    return Expr(ctx, ctx.add_grid_dim_y())


def grid_dim_z() -> Expr:
    return Expr(ctx, ctx.add_grid_dim_z())


@dataclass(frozen=True)
class Func:
    ctx: core.Context
    id: core.FuncId

    def void_ptr(self) -> Expr:
        return Expr(self.ctx, self.ctx.add_func_void_ptr(self.id))

    def __call__(self, *args: Expr) -> Expr:
        return Expr(self.ctx, self.ctx.add_func_call(self.id, [arg.id for arg in args]))


class Params:
    params: dict[str, Type]

    def __init__(self, **kwargs: Type):
        self.params = kwargs


def _fn(
    params: Params,
    *,
    kind: core.FuncKind,
    ret: Optional[Type] = None,
    raw_attrs: Optional[list[str]] = None,
):
    def decorate(func):
        func = instrument_function(func, set_name)

        params_list = list(params.params.items())
        param_types = [ty.id for _, ty in params_list]
        ret_ty = ret.id if ret is not None else None
        func_id = ctx.declare_func(kind, param_types, ret_ty, raw_attrs=raw_attrs)
        param_vars = ctx.begin_define_func(func_id)
        params_map = {
            name: Expr(ctx, var) for (name, _), var in zip(params_list, param_vars)
        }
        ret_val = func(**params_map)
        if ret_ty is not None:
            ret_expr = _to_expr(ctx, ret_ty, ret_val)
        else:
            ret_expr = None
        ctx.finish_define_func(ret_expr.id if ret_expr is not None else None)
        ctx.set_func_internal_name(func_id, func.__name__)
        return Func(ctx, func_id)

    return decorate


def kernel(params, *, raw_attrs: Optional[list[str]] = None):
    return _fn(params, kind=core.FuncKindKernel(), ret=None, raw_attrs=raw_attrs)


def fn(
    params,
    *,
    host: bool = False,
    device: bool = False,
    force_inline: bool = False,
    ret: Optional[Type] = None,
    raw_attrs: Optional[list[str]] = None,
):
    return _fn(
        params,
        kind=core.FuncKindNormal(host=host, device=device, force_inline=force_inline),
        ret=ret,
        raw_attrs=raw_attrs,
    )


def render(
    entry_points: list[Func | tuple[str, Func]] | tuple[str, Func] | Func,
    headers: list[str] = [],
    bind: bool = False,
    bind_name: Optional[str] = None,
) -> str:
    """Render the code for the given entry points.

    Args:
        entry_points: One of:
            - A Func (no export name)
            - A tuple of (export_name, Func)
            - A list of Funcs and/or (export_name, Func) tuples

    Returns:
        The generated code as a string.
    """
    # Convert single Func or single tuple to list
    if isinstance(entry_points, Func):
        entry_points = [entry_points]
    elif (
        isinstance(entry_points, tuple)
        and len(entry_points) == 2
        and isinstance(entry_points[0], str)
        and isinstance(entry_points[1], Func)
    ):
        entry_points = [entry_points]
    elif not isinstance(entry_points, (list, tuple)):
        raise ValueError(
            "Entry points must be a Func, a (str, Func) tuple, or a list of these"
        )

    if not entry_points:
        raise ValueError("No entry points provided")

    entry_point_pairs: list[tuple[core.FuncId, Optional[str]]] = []
    for entry in entry_points:
        if isinstance(entry, Func):
            entry_point_pairs.append((entry.id, None))
        elif (
            isinstance(entry, tuple)
            and len(entry) == 2
            and isinstance(entry[0], str)
            and isinstance(entry[1], Func)
        ):
            entry_point_pairs.append((entry[1].id, entry[0]))
        else:
            raise ValueError(
                "Each entry point must be either a Func or a (str, Func) tuple"
            )

    return core_to_codegen.render(
        entry_point_pairs, headers=headers, bind=bind, bind_name=bind_name
    )
