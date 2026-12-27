# SPDX-License-Identifier: Apache-2.0
"""Optional fused CPU path using the same lane function as CUDA."""

import ctypes
import subprocess
import tempfile
from dataclasses import fields
from functools import lru_cache
from pathlib import Path

import numpy as np

from ._cuda import arguments, source
from .table import StageResult


@lru_cache(maxsize=32)
def kernel(columns, double):
    with tempfile.TemporaryDirectory() as tmp:
        lib = Path(tmp) / "stage.so"
        subprocess.run(
            [
                "c++",
                "-O2",
                "-std=c++17",
                "-shared",
                "-fPIC",
                "-x",
                "c++",
                "-",
                "-o",
                str(lib),
            ],
            input=source(columns, double),
            text=True,
            check=True,
        )
        fn = ctypes.CDLL(str(lib)).stage_scan
        fn.argtypes = [ctypes.c_void_p] * (11 + len(fields(StageResult))) + [
            ctypes.c_int
        ] * 6
        fn.restype = None
        return fn


def launch_cpu(table, samples, ids, xp):
    def empty(shape, dtype):
        if xp is np:
            return np.empty(shape, dtype=dtype)
        return xp.empty(shape, dtype=dtype, device="cpu")

    buffers, dims, result = arguments(table, samples, ids, xp, empty)
    fn = kernel(samples.shape[-1], samples.dtype == xp.float64)
    fn(*(x.ctypes.data if xp is np else x.data_ptr() for x in buffers), *dims)
    return result
