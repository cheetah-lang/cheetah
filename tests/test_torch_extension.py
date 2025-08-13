import os
import sys
import tempfile
import importlib
import types

import pytest
from .golden import golden


@pytest.mark.skipif(
    os.environ.get("CHEETAH_ENABLE_TORCH_TEST", "0") != "1",
    reason="Set CHEETAH_ENABLE_TORCH_TEST=1 to run torch extension import test",
)
def test_compile_and_import_simple_kernel():
    try:
        import torch
        from torch.utils.cpp_extension import load, CUDA_HOME
    except Exception as e:  # pragma: no cover
        pytest.skip(f"PyTorch extension tooling unavailable: {e}")

    # Skip if nvcc (CUDA toolkit) is not available; we don't require a GPU to build
    nvcc_path = None
    if CUDA_HOME:
        candidate = os.path.join(CUDA_HOME, "bin", "nvcc")
        if os.path.exists(candidate):
            nvcc_path = candidate
    if nvcc_path is None:  # pragma: no cover
        pytest.skip("CUDA toolkit (nvcc) not found; cannot build extension")

    # If no GPUs are visible, torch's helper may fail computing arch flags.
    # Provide a conservative default so we can build without a GPU present.
    if torch.cuda.device_count() == 0 and not os.environ.get("TORCH_CUDA_ARCH_LIST"):
        os.environ["TORCH_CUDA_ARCH_LIST"] = "8.0"

    import cheetah.api as ch
    from cheetah.api import ty

    # Minimal kernel
    @ch.kernel(ch.Params(n=ty.u32, x=ty.ptr_mut(ty.i32)))
    def mul2(n, x):
        i = ch.block_idx_x() * ch.block_dim_x() + ch.thread_idx_x()
        with ch.if_(i < n):
            x[i] *= 2

    # Host wrapper that launches the kernel
    @ch.fn(ch.Params(n=ty.u32, x=ty.tensor_mut(ty.i32)), host=True)
    def mul2_wrapper(n, x):
        ptr = x.cast(ty.ptr_mut(ty.i32))
        grid = (n + ch.const(255, ty.u32)) // ch.const(256, ty.u32)
        block = ch.const(256, ty.u32)
        ch.raw_stmt("mul2_kernel<<<$0, $1>>>($2, $3);", grid, block, n, ptr)

    # Render both the wrapper (bound) and the kernel (for definition)
    code = ch.render(
        [("mul2", mul2_wrapper), ("mul2_kernel", mul2)],
        headers=["cuda_runtime.h", "torch/extension.h"],
        bind=True,
        bind_name="mul2",
    )

    # Write to a temporary .cu file and build the extension
    with tempfile.TemporaryDirectory() as tmpdir:
        cu_path = os.path.join(tmpdir, "cheetah_mul2.cu")
        with open(cu_path, "w") as f:
            f.write(code)

        mod = load(
            name="cheetah_mul2",
            sources=[cu_path],
            verbose=True,
        )

        assert isinstance(mod, types.ModuleType)
        assert hasattr(mod, "mul2")

        # If CUDA runtime is available, validate the kernel actually doubles values
        if torch.cuda.is_available():
            n = 1024
            x = torch.arange(n, dtype=torch.int32, device="cuda")
            x_before = x.clone()
            mod.mul2(n, x)
            torch.cuda.synchronize()
            assert torch.equal(x, x_before * 2)
        else:  # pragma: no cover
            pytest.skip("CUDA runtime not available to execute kernel")


@golden
def test_torch_binding_minimal():
    import cheetah.api as ch
    from cheetah.api import ty

    @ch.kernel(ch.Params(n=ty.u32, x=ty.ptr_mut(ty.i32)))
    def mul2(n, x):
        i = ch.block_idx_x() * ch.block_dim_x() + ch.thread_idx_x()
        with ch.if_(i < n):
            x[i] *= 2

    @ch.fn(ch.Params(n=ty.u32, x=ty.tensor_mut(ty.i32)), host=True)
    def mul2_wrapper(n, x):
        ptr = x.cast(ty.ptr_mut(ty.i32))
        grid = (n + ch.const(255, ty.u32)) // ch.const(256, ty.u32)
        block = ch.const(256, ty.u32)
        ch.raw_stmt("mul2_kernel<<<$0, $1>>>($2, $3);", grid, block, n, ptr)

    return ch.render(
        [("mul2", mul2_wrapper), ("mul2_kernel", mul2)],
        headers=["cuda_runtime.h", "torch/extension.h"],
        bind=True,
        bind_name="mul2",
    )
