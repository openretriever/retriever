"""Admission checks on raw inputs, before either backend normalizes missing values."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from retriever._internal.optional import np_module
from retriever.rt._step._types import Masked

if TYPE_CHECKING:
    from retriever.rt._step._torch import TorchKernels


_INPUT_KINDS = {
    "b": ("b", "bool"),
    "i": ("iu", "integer"),
    "u": ("iu", "integer"),
    "f": ("iuf", "real integer or float"),
}


def input_error(value: Any, dtype: Any, shape: tuple[int, ...] | None,
                batch_size: int | None, tensor: TorchKernels | None) -> str | None:
    """Return one reason for an invalid column while preserving explicit missing values."""
    if value is None or dtype is None or dtype.kind not in _INPUT_KINDS:
        return None
    allowed, expected = _INPUT_KINDS[dtype.kind]
    np = np_module()
    torch = None if tensor is None else tensor.torch
    known = None
    if isinstance(value, Masked):
        value, known = value
    elif isinstance(value, np.ma.MaskedArray):
        value, known = np.ma.getdata(value), ~np.ma.getmaskarray(value)

    on_tensor = torch is not None and isinstance(value, torch.Tensor)
    if on_tensor:
        data = value
        kind = tensor.input_kind(data)
    else:
        try:
            data = np.asarray(value)
        except (ValueError, TypeError, OverflowError):
            return "expected a rectangular sample with a numeric dtype"
        # NumPy represents sufficiently large Python integers with object dtype.
        kind = "i" if isinstance(value, int) and not isinstance(value, bool) else data.dtype.kind

    actual_shape = tuple(data.shape)
    if batch_size is None:
        if shape is not None and actual_shape != shape:
            return f"expected sample shape {shape}, got {actual_shape}"
    elif actual_shape[:1] != (batch_size,) or (shape is not None and actual_shape[1:] != shape):
        if shape is None:
            return f"expected a leading batch dimension of {batch_size}, got shape {actual_shape}"
        return f"expected batch shape {(batch_size, *shape)}, got {actual_shape}"

    mask_device = None
    if known is not None:
        try:
            if on_tensor or (torch is not None and isinstance(known, torch.Tensor)):
                mask_device = data.device if on_tensor else known.device
                known = tensor.as_tensor(known, mask_device, torch.bool).broadcast_to(actual_shape)
            else:
                known = np.broadcast_to(np.asarray(known, dtype=bool), actual_shape)
        except (TypeError, ValueError, RuntimeError, OverflowError):
            return f"expected a known mask broadcastable to shape {actual_shape}"

    if kind not in allowed:
        if known is not None and not bool(known.any()):
            return None
        if on_tensor or isinstance(value, np.ndarray):
            actual = f"dtype {data.dtype}"
        elif isinstance(value, str):
            actual = f"{type(value).__name__} {value[:80]!r}"
        else:
            actual = type(value).__name__
        return f"expected {expected}, got {actual}"

    if kind == "f":
        finite = torch.isfinite(data) if on_tensor else np.isfinite(data)
        if known is not None:
            if mask_device is not None and not on_tensor:
                finite = tensor.as_tensor(finite, mask_device, torch.bool)
            finite = finite | ~known
        if not bool(finite.all()):
            return "expected finite values, got NaN or infinity"
    return None
