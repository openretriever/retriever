"""Admission checks on raw inputs, before either backend normalizes missing values."""

from __future__ import annotations

import math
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
_NONFINITE = "expected finite values, got NaN or infinity"
_NOT_RECTANGULAR = "expected a rectangular sample with a numeric dtype"


def _type_error(value: Any, expected: str) -> str:
    if hasattr(value, "dtype"):
        actual = f"dtype {value.dtype}"
    elif isinstance(value, str):
        actual = f"{type(value).__name__} {value[:80]!r}"
    else:
        actual = type(value).__name__
    return f"expected {expected}, got {actual}"


def _scalar_error(value: Any, allowed: str, expected: str) -> str | None:
    scalar_type = type(value)
    if scalar_type is float:
        if "f" not in allowed:
            return _type_error(value, expected)
        return None if math.isfinite(value) else _NONFINITE
    if scalar_type is int:
        return None if "i" in allowed else _type_error(value, expected)
    if scalar_type is bool:
        return None if "b" in allowed else _type_error(value, expected)
    np = np_module()
    if isinstance(value, np.generic):
        kind = value.dtype.kind
    elif isinstance(value, bool):
        kind = "b"
    elif isinstance(value, int):
        kind = "i"
    elif isinstance(value, float):
        kind = "f"
    else:
        return _type_error(value, expected)
    if kind not in allowed:
        return _type_error(value, expected)
    if kind == "f" and not np.isfinite(value):
        return _NONFINITE
    return None


def _element_error(elements: Any, allowed: str, expected: str) -> str | None:
    for element in elements:
        reason = _scalar_error(element, allowed, expected)
        if reason is not None:
            return reason
    return None


def is_missing_mask(known: Any, torch: Any = None) -> bool:
    """A false scalar mask marks a missing sample without inspecting its payload."""
    if torch is not None and isinstance(known, torch.Tensor):
        return known.ndim == 0 and not bool(known)
    try:
        mask = np_module().asarray(known, dtype=bool)
    except (TypeError, ValueError, OverflowError):
        return False  # The regular mask check will report the invalid mask.
    return mask.ndim == 0 and not bool(mask)


def _shape_error(actual: tuple[int, ...], sample: tuple[int, ...] | None,
                 batch_size: int | None) -> str | None:
    if batch_size is None:
        if sample is not None and actual != sample:
            return f"expected sample shape {sample}, got {actual}"
    elif actual[:1] != (batch_size,) or (sample is not None and actual[1:] != sample):
        if sample is None:
            return f"expected a leading batch dimension of {batch_size}, got shape {actual}"
        return f"expected batch shape {(batch_size, *sample)}, got {actual}"
    return None


def admit_input(value: Any, dtype: Any, shape: tuple[int, ...] | None,
                batch_size: int | None, tensor: TorchKernels | None) -> tuple[Any, str | None]:
    """Return the value safe for ingestion and a reason if admission failed."""
    if value is None or dtype is None or dtype.kind not in _INPUT_KINDS:
        return value, None
    allowed, expected = _INPUT_KINDS[dtype.kind]
    if batch_size is None and shape in (None, ()) and type(value) in (bool, int, float):
        return value, _scalar_error(value, allowed, expected)
    np = np_module()
    if type(value) is np.ndarray:
        kind = value.dtype.kind
        reason = _shape_error(value.shape, shape, batch_size)
        if reason is not None:
            return value, reason
        if kind not in allowed:
            return value, _type_error(value, expected)
        if kind == "f" and not np.isfinite(value).all():
            return value, _NONFINITE
        return value, None

    torch = None if tensor is None else tensor.torch
    masked = isinstance(value, (Masked, np.ma.MaskedArray))
    known = None
    if isinstance(value, Masked):
        value, known = value
        if batch_size is None and is_missing_mask(known, torch):
            return None, None
    elif masked:
        value, known = np.ma.getdata(value), ~np.ma.getmaskarray(value)

    sequence = isinstance(value, (list, tuple))
    on_tensor = torch is not None and isinstance(value, torch.Tensor)
    if on_tensor:
        data = value
        kind = tensor.input_kind(data)
    else:
        try:
            # Keep the original element types until the mask has selected known values.
            preserve_elements = sequence or (masked and not isinstance(value, np.ndarray))
            data = np.asarray(value, dtype=object if preserve_elements else None)
        except (ValueError, TypeError, OverflowError):
            return value, _NOT_RECTANGULAR
        kind = "i" if isinstance(value, int) and not isinstance(value, bool) else data.dtype.kind

    reason = _shape_error(tuple(data.shape), shape, batch_size)
    if reason is not None:
        return value, reason

    if masked:
        return _admit_masked(data, known, dtype, allowed, expected, np, tensor, on_tensor)
    if sequence:
        reason = _element_error(data.flat, allowed, expected)
        if reason is not None:
            return value, reason
        if not data.size:
            return np.empty(data.shape, dtype=dtype), None
        if dtype.kind in "iu" and np.asarray(value).dtype.kind not in "iu":
            # NumPy can infer object for oversized integers, or float for
            # signed/unsigned mixtures. Keep the exact integers in both cases.
            return data, None
        return value, None
    if kind not in allowed:
        return value, _type_error(value, expected)
    if kind == "f" and not bool((torch.isfinite(data) if on_tensor else np.isfinite(data)).all()):
        return value, _NONFINITE
    return value, None


def _admit_masked(data: Any, known: Any, dtype: Any, allowed: str, expected: str,
                  np: Any, tensor: TorchKernels | None, on_tensor: bool) -> tuple[Any, str | None]:
    shape = tuple(data.shape)
    try:
        if on_tensor:
            torch = tensor.torch
            known = tensor.as_tensor(known, data.device, torch.bool).broadcast_to(shape)
        else:
            if tensor is not None and isinstance(known, tensor.torch.Tensor):
                known = known.detach().cpu().numpy()
            known = np.broadcast_to(np.asarray(known, dtype=bool), shape)
    except (TypeError, ValueError, RuntimeError, OverflowError):
        return data, f"expected a known mask broadcastable to shape {shape}"

    if on_tensor:
        kind = tensor.input_kind(data)
        if kind not in allowed:
            if bool(known.any()):
                return data, _type_error(data, expected)
            return tensor.missing(shape, data.device, dtype), None
        if kind == "f" and not bool((torch.isfinite(data) | ~known).all()):
            return data, _NONFINITE
        return Masked(tensor._fold_where(known, data, torch.zeros_like(data)), known), None

    if data.dtype.kind in allowed:
        if data.dtype.kind == "f" and not bool(np.isfinite(data, where=known, out=np.ones(shape, dtype=bool)).all()):
            return data, _NONFINITE
        clean = np.zeros_like(data)
        np.copyto(clean, data, where=known)
    else:
        elements = data[known]
        reason = _element_error(elements, allowed, expected)
        if reason is not None:
            return data, reason
        values = np.asarray(list(elements)) if elements.size else np.empty(0, dtype=dtype)
        if dtype.kind in "iu" and values.dtype.kind not in "iu":
            values = np.asarray(list(elements), dtype=object)
        clean = np.zeros(shape, dtype=values.dtype)
        clean[known] = values
    return Masked(clean, known), None
