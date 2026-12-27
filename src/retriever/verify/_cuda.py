# SPDX-License-Identifier: Apache-2.0
"""Single launch for the predicate bank and automaton scan, one lane per thread."""

from functools import lru_cache
from pathlib import Path

from .table import StageResult


def source(columns, double):
    if type(columns) is not int or columns < 1:
        raise ValueError("expected a positive predicate count")
    scalar = "double" if double else "float"
    text = Path(__file__).with_name("stage_scan.cu").read_text()
    # Some Torch NVRTC versions prepend C linkage to the first token otherwise.
    return (
        'extern "C" {\n'
        f"constexpr int ATOMS = {columns};\nusing Sample = {scalar};\n"
        f"{text}\n}}\n"
    )


@lru_cache(maxsize=32)
def _kernel(device, columns, double):
    import torch

    from ._cubin import CubinKernel

    compile_fn = getattr(torch.cuda, "compile_kernel", None) or getattr(
        torch.cuda, "_compile_kernel", None
    )
    code = source(columns, double)
    with torch.cuda.device(device):
        if compile_fn is not None:
            try:
                return compile_fn(code, "stage_scan"), "torch_nvrtc"
            except RuntimeError as exc:
                # Only substitute a compiler for a driver/PTX version mismatch.
                # Source errors, OOMs and launch failures must remain visible.
                text = str(exc).lower()
                if not any(
                    token in text
                    for token in (
                        "unsupported toolchain",
                        "cuda_error_unsupported_ptx_version",
                        "unsupported ptx version",
                    )
                ):
                    raise
        return CubinKernel(code, device), "nvcc_cubin"


def compiler_name(samples):
    """Prepare or reuse a specialization and identify its compiler in receipts."""
    import torch

    return _kernel(samples.device, samples.shape[-1], samples.dtype == torch.float64)[1]


def arguments(table, samples, ids, xp, empty):
    """Validate the storage ABI before handing buffers to native code."""
    b, n, m = samples.shape
    k, q, c = table.trans_next.shape
    dims = (b, n, k, q, c, len(table.rule_names) - 1)
    if any(x <= 0 or x >= 2**31 for x in dims) or k != len(table.task_names):
        raise ValueError("invalid scan dimensions")
    layouts = (
        (samples, samples.dtype, (b, n, m)),
        (ids, xp.int64, (b,)),
        (table.params, xp.float64, (k, m, 2)),
        (table.boolean, xp.bool if xp.__name__ == "torch" else xp.bool_, (k, m)),
        (table.trans_next, xp.int64, (k, q, c)),
        (table.guard, xp.int8, (k, q, c, m)),
        (table.safety_mask, table.boolean.dtype, (k, q, m)),
        (table.invariant_mask, table.boolean.dtype, (k, m)),
        (table.accept_mask, table.boolean.dtype, (k, q)),
        (table.fail_mask, table.boolean.dtype, (k, q)),
        (table.fail_rule, xp.int64, (k, q)),
    )
    for x, dtype, shape in layouts:
        if x.dtype != dtype or x.shape != shape:
            raise ValueError("incorrect table array layout")
        if xp.__name__ == "torch":
            if not x.is_contiguous() or x.device != samples.device:
                raise ValueError("the fused scan needs contiguous inputs on one device")
        elif not x.flags.c_contiguous:
            raise ValueError("the native scan needs contiguous inputs")
    outputs = [
        empty((b,), dtype=t)
        for t in (xp.int8, xp.float64, xp.float64, *([xp.int64] * 5))
    ]
    return [x for x, _, _ in layouts] + outputs, dims, StageResult(*outputs)


def launch(table, samples, ids):
    import torch

    dev = samples.device

    def empty(shape, dtype):
        return torch.empty(shape, device=dev, dtype=dtype)

    buffers, dims, result = arguments(table, samples, ids, torch, empty)
    run, _ = _kernel(dev, samples.shape[-1], samples.dtype == torch.float64)
    with torch.cuda.device(dev):
        run(
            grid=((dims[0] + 127) // 128, 1, 1),
            block=(128, 1, 1),
            args=[*buffers, *dims],
        )
    return result
