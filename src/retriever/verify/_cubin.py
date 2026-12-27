# SPDX-License-Identifier: Apache-2.0
"""Load device-native stage code when Torch cannot supply compatible PTX."""

import ctypes as ct
import os
import shutil
import subprocess
import tempfile
import weakref
from pathlib import Path


def _compile(code, capability):
    nvcc = shutil.which("nvcc") or shutil.which("/usr/local/cuda/bin/nvcc")
    if not nvcc:
        raise RuntimeError(
            "No compatible Torch CUDA compiler and nvcc was not found. "
            "Put nvcc on PATH or explicitly request fused=False for eager evaluation."
        )
    major, minor = capability
    with tempfile.TemporaryDirectory(prefix="stage-scan-") as directory:
        src = Path(directory) / "stage_scan.cu"
        dst = src.with_suffix(".cubin")
        src.write_text(code, encoding="utf-8")
        proc = subprocess.run(
            [
                nvcc,
                "--cubin",
                f"-arch=sm_{major}{minor}",
                "-std=c++17",
                src.name,
                "-o",
                dst.name,
            ],
            cwd=directory,
            capture_output=True,
            text=True,
        )
        if proc.returncode:
            raise RuntimeError(f"nvcc stage compilation failed: {proc.stderr.strip()}")
        return dst.read_bytes()


def _driver():
    driver = ct.WinDLL("nvcuda.dll") if os.name == "nt" else ct.CDLL("libcuda.so.1")
    ptr = ct.c_void_p
    out = ct.POINTER(ptr)
    driver.cuModuleLoadData.argtypes = [out, ptr]
    driver.cuModuleGetFunction.argtypes = [out, ptr, ct.c_char_p]
    driver.cuModuleUnload.argtypes = [ptr]
    driver.cuLaunchKernel.argtypes = [ptr, *([ct.c_uint] * 7), ptr, out, out]
    return driver


def _check(fn, *args):
    result = fn(*args)
    if result:
        raise RuntimeError(f"{fn.__name__} failed with CUDA driver error {result}")


def _unload(driver, module, device):
    import torch

    with torch.cuda.device(device):
        _check(driver.cuModuleUnload, module)


class CubinKernel:
    """Keep the module in its owning Torch device context until cache eviction."""

    def __init__(self, code, device):
        import torch

        image = _compile(code, torch.cuda.get_device_capability(device))
        self.driver = _driver()
        module = ct.c_void_p()
        _check(
            self.driver.cuModuleLoadData,
            ct.byref(module),
            ct.create_string_buffer(image),
        )
        # At process exit the CUDA context owns cleanup and may be gone already.
        release = weakref.finalize(self, _unload, self.driver, module, device)
        release.atexit = False
        self.function = ct.c_void_p()
        _check(
            self.driver.cuModuleGetFunction,
            ct.byref(self.function),
            module,
            b"stage_scan",
        )

    def __call__(self, *, grid, block, args):
        import torch

        # Each parameter points to the storage of a device pointer or int32.
        # Keep that storage alive until the driver has copied the arguments.
        values = [
            ct.c_int(arg) if isinstance(arg, int) else ct.c_void_p(arg.data_ptr())
            for arg in args
        ]
        parameters = (ct.c_void_p * len(values))(*(ct.addressof(v) for v in values))
        stream = torch.cuda.current_stream().cuda_stream
        _check(
            self.driver.cuLaunchKernel,
            self.function,
            *grid,
            *block,
            0,
            stream,
            parameters,
            None,
        )
