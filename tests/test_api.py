from .golden import golden

import cheetah.api as ch
from cheetah.api import ty
import cheetah.index_tools as ixt


@golden
def test_mul2():
    @ch.kernel(ch.Params(n=ty.u32, x=ty.ptr_mut(ty.i32)))
    def kernel(n, x):
        i = ch.block_idx_x() * ch.block_dim_x() + ch.thread_idx_x()
        with ch.if_(i < n):
            x[i] *= 2

    return ch.render(kernel)


@golden
def test_mul2_with_export_name():
    @ch.kernel(ch.Params(n=ty.u32, x=ty.ptr_mut(ty.i32)))
    def kernel(n, x):
        i = ch.block_idx_x() * ch.block_dim_x() + ch.thread_idx_x()
        with ch.if_(i < n):
            x[i] *= 2

    return ch.render(("mul2", kernel))


@golden
def test_asm():
    @ch.kernel(
        ch.Params(out=ty.ptr_mut(ty.u32), a=ty.u32, b=ty.u32, p=ty.ptr_const(ty.u32))
    )
    def kernel(out, a, b, p):
        # named
        out.val = ch.asm("add.u32 $out, $a, $b;", out=ty.u32, a=a, b=b)["out"]
        # positional
        (out.val,) = ch.asm("add.u32 $0, $1, $2;", ty.u32, a, b)
        # mixed
        (out.val,) = ch.asm("add.u32 $0, $a, $b;", ty.u32, a=a, b=b)
        # volatile
        (out.val,) = ch.asm("add.u32 $0, $a, $b;", ch.AsmVolatile(), ty.u32, a=a, b=b)
        # volatile (alternate API)
        (out.val,) = ch.asm_volatile("add.u32 $0, $a, $b;", ty.u32, a=a, b=b)
        # memory clobber
        (out.val,) = ch.asm(
            "add.u32 $0, $a, $b;", ch.AsmMemoryClobber(), ty.u32, a=a, b=b
        )
        # percent escaping
        (out.val,) = ch.asm_volatile("mov.u32 $0, %clock;", ty.u32)
        # pointer argument
        ch.asm("st.u32 [$0], $1;", out, a)
        # inlining arguments
        ch.asm("st.u32 [$0], $1;", out, a + b)
        # vector output (positional)
        v4 = ch.asm(
            "ld.global.v4.u32 {$0, $1, $2, $3}, [$p];",
            ty.u32,
            ty.u32,
            ty.u32,
            ty.u32,
            p=p,
        )
        out.val = v4[0] + v4[1] + v4[2] + v4[3]
        # vector output (named)
        v4 = ch.asm(
            "ld.global.v4.u32 {$a, $b, $c, $d}, [$p];",
            a=ty.u32,
            b=ty.u32,
            c=ty.u32,
            d=ty.u32,
            p=p,
        )
        out.val = v4["a"] + v4["b"] + v4["c"] + v4["d"]
        return out

    return ch.render(kernel)


@golden
def test_dims_0():
    dims = ixt.Dims()
    global_idx = dims.new_dim("global_idx", 16 << 20)
    thread_idx = dims.new_dim("thread_idx", 1024)
    block_idx = dims.new_dim("block_idx")
    dims.eq(global_idx, (block_idx, thread_idx))

    @ch.kernel(
        ch.Params(
            out=ty.ptr_mut(ty.f32), a=ty.ptr_const(ty.f32), b=ty.ptr_const(ty.f32)
        )
    )
    def kernel(out, a, b):
        ix = dims.init()
        ix.set_index(thread_idx, ch.thread_idx_x())
        ix.set_index(block_idx, ch.block_idx_x())
        out[ix[global_idx]] = a[ix[global_idx]] + b[ix[global_idx]]

    return ch.render(kernel)


@golden
def test_dims_scopes_0():
    dims = ixt.Dims()

    a = dims.new_dim("a", 15)
    b = dims.new_dim("b", 5)
    c = dims.new_dim("c", 3)

    s0 = dims.new_scope()
    s1 = dims.new_scope()

    with dims.scope(s0):
        dims.eq(a, (b, c))

    with dims.scope(s1):
        dims.eq(a, (c, b))

    @ch.kernel(ch.Params())
    def kernel():
        ix = dims.init()
        ix.set_index(a, ch.const(13, ty.u32))

        with ix.scope(s0):
            ch.raw_stmt("// ix[b]: $0", ix[b])
            ch.raw_stmt("// ix[c]: $0", ix[c])

        with ix.scope(s1):
            ch.raw_stmt("// ix[b]: $0", ix[b])
            ch.raw_stmt("// ix[c]: $0", ix[c])

    return ch.render(kernel)

@golden
def test_dims_scopes_1():
    dims = ixt.Dims()

    a = dims.new_dim("a", 15)
    b = dims.new_dim("b", 5)
    c = dims.new_dim("c")
    d = dims.new_dim("d", 2)
    e = dims.new_dim("e")

    s0 = dims.new_scope()
    with dims.scope(s0):
        dims.eq(a, (b, c))
        s1 = dims.new_scope()
        with dims.scope(s1):
            dims.eq(e, (d, c))

    @ch.kernel(ch.Params())
    def kernel():
        ix = dims.init()
        ix.set_index(a, ch.const(1, ty.u32))
        ix.set_index(d, ch.const(1, ty.u32))
        ch.raw_stmt("// begin s0")
        with ix.scope(s0):
            ch.raw_stmt("// ix[b]: $0", ix[b])
            ch.raw_stmt("// ix[c]: $0", ix[c])
            ch.raw_stmt("// ix[d]: $0", ix[d])
            ch.raw_stmt("// begin s1")
            with ix.scope(s1):
                ch.raw_stmt("// ix[e]: $0", ix[e])

    return ch.render(kernel)



@golden
def test_scope_fn_0():

    @ixt.scope_fn
    def simple_copy(dims, worker_idx, elem_idx):
        loop_idx = dims.new_dim("loop_idx")
        dims.eq(elem_idx, (loop_idx, worker_idx))

        def generate(ix, src, dst):
            with ix.loop(loop_idx):
                dst[ix[elem_idx]] = src[ix[elem_idx]]

        return generate

    @ixt.scope_fn
    def strided_copy(dims, worker_idx, elem_idx):
        loop_idx = dims.new_dim("loop_idx")
        dims.eq(elem_idx, (worker_idx, loop_idx))

        def generate(ix, src, dst):
            with ix.loop(loop_idx):
                dst[ix[elem_idx]] = src[ix[elem_idx]]

        return generate

    dims = ixt.Dims()
    thread_idx = dims.new_dim("thread_idx", 1024)
    block_idx = dims.new_dim("block_idx", 128)
    worker_idx = dims.new_dim("worker_idx")
    dims.eq(worker_idx, (block_idx, thread_idx))

    elem_idx = dims.new_dim("elem_idx", 16 << 20)

    copy_fn = simple_copy(dims, worker_idx, elem_idx)
    strided_copy_fn = strided_copy(dims, worker_idx, elem_idx)


    @ch.kernel(ch.Params(src=ty.ptr_const(ty.f32), dst=ty.ptr_mut(ty.f32)))
    def kernel(src, dst):
        ix = dims.init()
        ix.set_index(thread_idx, ch.thread_idx_x().cast(ty.i32))
        ix.set_index(block_idx, ch.block_idx_x().cast(ty.i32))
        ch.raw_stmt("// before copy_fn")
        copy_fn(ix, src, dst)
        ch.raw_stmt("// after copy_fn")
        ch.raw_stmt("// before strided_copy_fn")
        strided_copy_fn(ix, src, dst)
        ch.raw_stmt("// after strided_copy_fn")

    return ch.render(kernel)

@golden
def test_scope_fn_1():
    dims = ixt.Dims()

    class SimpleCopy(ixt.ScopeFn):
        def setup(self, worker_idx, elem_idx):
            self.elem_idx = elem_idx
            self.loop_idx = self.dims.new_dim("loop_idx")
            self.dims.eq(elem_idx, (self.loop_idx, worker_idx))

        def generate(self, ix, src, dst):
            with ix.loop(self.loop_idx):
                dst[ix[self.elem_idx]] = src[ix[self.elem_idx]]

    class StridedCopy(ixt.ScopeFn):
        def setup(self, worker_idx, elem_idx):
            self.elem_idx = elem_idx
            self.loop_idx = self.dims.new_dim("loop_idx")
            self.dims.eq(elem_idx, (worker_idx, self.loop_idx))

        def generate(self, ix, src, dst):
            with ix.loop(self.loop_idx):
                dst[ix[self.elem_idx]] = src[ix[self.elem_idx]]

    dims = ixt.Dims()
    thread_idx = dims.new_dim("thread_idx", 1024)
    block_idx = dims.new_dim("block_idx", 128)
    worker_idx = dims.new_dim("worker_idx")
    dims.eq(worker_idx, (block_idx, thread_idx))
    elem_idx = dims.new_dim("elem_idx", 16 << 20)

    simple_copy = SimpleCopy(dims, worker_idx, elem_idx)
    strided_copy = StridedCopy(dims, worker_idx, elem_idx)

    @ch.kernel(ch.Params(src=ty.ptr_const(ty.f32), dst=ty.ptr_mut(ty.f32)))
    def kernel(src, dst):
        ix = dims.init()
        ix.set_index(thread_idx, ch.thread_idx_x().cast(ty.i32))
        ix.set_index(block_idx, ch.block_idx_x().cast(ty.i32))
        ch.raw_stmt("// before copy_fn")
        simple_copy(ix, src, dst)
        ch.raw_stmt("// after copy_fn")
        ch.raw_stmt("// before strided_copy_fn")
        strided_copy(ix, src, dst)
        ch.raw_stmt("// after strided_copy_fn")

    return ch.render(kernel)


@golden
def test_readme_minimal_kernel():
    @ch.kernel(ch.Params(n=ty.u32, x=ty.ptr_mut(ty.i32)))
    def mul2(n, x):
        i = ch.block_idx_x() * ch.block_dim_x() + ch.thread_idx_x()
        with ch.if_(i < n):
            x[i] *= 2

    return ch.render(mul2)


@golden
def test_torch_tensor_alloc():
    @ch.kernel(ch.Params())
    def kernel():
        t = ch.alloc_tensor(ty.f32, 16)
        ch.set_name("t", t)

    return ch.render(kernel)


@golden
def test_torch_tensor_params():
    @ch.kernel(ch.Params(x=ty.tensor_mut(ty.f32), y=ty.tensor_const(ty.f16)))
    def kernel(x, y):
        pass

    return ch.render(kernel)


@golden
def test_scope_fn_decorator():
    @ixt.scope_fn
    def simple_copy(dims, worker_idx, elem_idx):
        loop_idx = dims.new_dim("loop_idx")
        dims.eq(elem_idx, (loop_idx, worker_idx))

        def generate(ix, src, dst):
            with ix.loop(loop_idx):
                dst[ix[elem_idx]] = src[ix[elem_idx]]

        return generate

    dims = ixt.Dims()
    thread_idx = dims.new_dim("thread_idx", 1024)
    block_idx = dims.new_dim("block_idx", 128)
    worker_idx = dims.new_dim("worker_idx")
    dims.eq(worker_idx, (block_idx, thread_idx))
    elem_idx = dims.new_dim("elem_idx", 16 << 20)

    copy_fn = simple_copy(dims, worker_idx, elem_idx)

    @ch.kernel(ch.Params(src=ty.ptr_const(ty.f32), dst=ty.ptr_mut(ty.f32)))
    def kernel(src, dst):
        ix = dims.init()
        ix.set_index(thread_idx, ch.thread_idx_x().cast(ty.i32))
        ix.set_index(block_idx, ch.block_idx_x().cast(ty.i32))
        ch.raw_stmt("// before copy_fn")
        copy_fn(ix, src, dst)
        ch.raw_stmt("// after copy_fn")

    return ch.render(kernel)


@golden
def test_scope_fn_class():
    class SimpleCopy(ixt.ScopeFn):
        def setup(self, worker_idx, elem_idx):
            self.elem_idx = elem_idx
            self.loop_idx = self.dims.new_dim("loop_idx")
            self.dims.eq(elem_idx, (self.loop_idx, worker_idx))

        def generate(self, ix, src, dst):
            with ix.loop(self.loop_idx):
                dst[ix[self.elem_idx]] = src[ix[self.elem_idx]]

    dims = ixt.Dims()
    thread_idx = dims.new_dim("thread_idx", 1024)
    block_idx = dims.new_dim("block_idx", 128)
    worker_idx = dims.new_dim("worker_idx")
    dims.eq(worker_idx, (block_idx, thread_idx))
    elem_idx = dims.new_dim("elem_idx", 16 << 20)

    simple_copy = SimpleCopy(dims, worker_idx, elem_idx)

    @ch.kernel(ch.Params(src=ty.ptr_const(ty.f32), dst=ty.ptr_mut(ty.f32)))
    def kernel(src, dst):
        ix = dims.init()
        ix.set_index(thread_idx, ch.thread_idx_x().cast(ty.i32))
        ix.set_index(block_idx, ch.block_idx_x().cast(ty.i32))
        ch.raw_stmt("// before copy_fn")
        simple_copy(ix, src, dst)
        ch.raw_stmt("// after copy_fn")

    return ch.render(kernel)
