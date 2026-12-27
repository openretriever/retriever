# SPDX-License-Identifier: Apache-2.0
"""Exercise the CUDA compilation boundary without requiring a GPU."""

import ctypes as ct
import shutil
import subprocess
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest

from retriever.verify import _cubin, _cuda


@pytest.mark.parametrize("double", [False, True])
def test_source_has_c_linkage_before_any_directive(double):
    code = _cuda.source(6, double)
    assert code.startswith('extern "C" {')
    assert "constexpr int ATOMS = 6;" in code
    assert f"using Sample = {'double' if double else 'float'};" in code
    subprocess.run(
        ["c++", "-std=c++17", "-fsyntax-only", "-x", "c++", "-"],
        input=code,
        text=True,
        check=True,
    )
    # Let Clang check the device branch even on hosts without CUDA headers.
    if compiler := shutil.which("clang++"):
        builtins = """
#define __CUDACC_RTC__ 1
#define __device__ __attribute__((device))
#define __global__ __attribute__((global))
#define __forceinline__ inline __attribute__((always_inline))
struct Dim { unsigned x; };
extern __device__ Dim blockIdx, blockDim, threadIdx;
__device__ double __longlong_as_double(long long);
"""
        subprocess.run(
            [
                compiler,
                "-std=c++17",
                "-fsyntax-only",
                "-x",
                "cuda",
                "--cuda-device-only",
                "-nocudainc",
                "-nocudalib",
                "-",
            ],
            input=builtins + code,
            text=True,
            check=True,
        )


@pytest.fixture
def cuda(monkeypatch):
    torch = pytest.importorskip("torch")
    _cuda._kernel.cache_clear()
    monkeypatch.setattr(torch.cuda, "device", nullcontext)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev: (8, 9))
    for attr in ("compile_kernel", "_compile_kernel"):
        monkeypatch.delattr(torch.cuda, attr, raising=False)
    yield torch.cuda
    _cuda._kernel.cache_clear()


def test_torch_compiler_is_preferred_and_source_errors_propagate(cuda, monkeypatch):
    calls = []

    def compile_fn(code, name):
        calls.append((code, name))
        if len(calls) > 1:
            raise RuntimeError("bad kernel syntax")
        return object()

    monkeypatch.setattr(cuda, "_compile_kernel", compile_fn, raising=False)
    kernel, compiler = _cuda._kernel("cuda:0", 6, True)
    assert compiler == "torch_nvrtc"
    assert _cuda._kernel("cuda:0", 6, True)[0] is kernel
    assert calls == [(_cuda.source(6, True), "stage_scan")]
    with pytest.raises(RuntimeError, match="bad kernel syntax"):
        _cuda._kernel("cuda:0", 6, False)


def test_no_implicit_eager_fallback(cuda, monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda name: None)
    with pytest.raises(RuntimeError, match="nvcc was not found"):
        _cuda._kernel("cuda:0", 6, True)


@pytest.mark.parametrize(
    "ptx_error",
    [
        None,
        "the provided PTX was compiled with an unsupported toolchain",
        "CUDA_ERROR_UNSUPPORTED_PTX_VERSION",
    ],
)
def test_nvcc_fallback_arch_cache_stream_and_abi(cuda, monkeypatch, ptx_error):
    import torch

    if ptx_error:

        def incompatible(code, name):
            raise RuntimeError(ptx_error)

        monkeypatch.setattr(cuda, "_compile_kernel", incompatible, raising=False)

    compiler = "nvcc" if ptx_error else "/usr/local/cuda/bin/nvcc"
    monkeypatch.setattr(
        shutil, "which", lambda name: name if name == compiler else None
    )
    compiled = []

    def compile_cubin(argv, *, cwd, **kwargs):
        assert argv[:3] == [compiler, "--cubin", "-arch=sm_89"]
        src = Path(cwd) / "stage_scan.cu"
        assert src.read_text() == _cuda.source(6, False)
        compiled.append(src)
        (Path(cwd) / argv[-1]).write_bytes(b"stage\0image")
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(subprocess, "run", compile_cubin)
    stream = SimpleNamespace(cuda_stream=0)
    monkeypatch.setattr(cuda, "current_stream", lambda: stream)
    calls = []

    class Driver:
        def cuModuleLoadData(self, handle, data):
            assert data.raw == b"stage\0image\0"
            ct.cast(handle, ct.POINTER(ct.c_void_p))[0] = 123
            return 0

        def cuModuleGetFunction(self, handle, module, name):
            assert module.value == 123 and name == b"stage_scan"
            ct.cast(handle, ct.POINTER(ct.c_void_p))[0] = 456
            return 0

        def cuLaunchKernel(self, fn, *args):
            assert fn.value == 456
            assert args[:7] == (32, 1, 1, 128, 1, 1, 0)
            stream_ptr, params, extra = args[7:]
            assert extra is None
            assert [
                ct.c_void_p.from_address(p).value for p in params[: len(pointers)]
            ] == pointers
            assert [
                ct.c_int.from_address(p).value for p in params[len(pointers) :]
            ] == dims
            calls.append(stream_ptr)
            return 0

        def cuModuleUnload(self, module):
            calls.append(("unload", module.value))
            return 0

    monkeypatch.setattr(_cubin, "_driver", Driver)
    samples = SimpleNamespace(device="cuda:1", shape=(4096, 65, 6), dtype=torch.float32)
    assert _cuda.compiler_name(samples) == "nvcc_cubin"
    assert len(compiled) == 1 and not compiled[0].exists()
    pointers = [(1 << 40) + 8 * i for i in range(19)]
    buffers = [SimpleNamespace(data_ptr=lambda p=p: p) for p in pointers]
    dims = [4096, 65, 32, 5, 2, 7]
    for stream.cuda_stream in (0, 1 << 39):
        _cuda._kernel("cuda:1", 6, False)[0](
            grid=(32, 1, 1), block=(128, 1, 1), args=[*buffers, *dims]
        )
    _cuda._kernel.cache_clear()
    assert calls == [0, 1 << 39, ("unload", 123)]
    assert len(compiled) == 1
