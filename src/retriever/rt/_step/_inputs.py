"""Admission checks on raw inputs, before either backend normalizes missing values."""

from __future__ import annotations

import math
from array import array
from ctypes import Array, Structure, Union, _CFuncPtr, _Pointer, _SimpleCData
from functools import lru_cache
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
_SEQUENCES = (list, tuple, range)
_BUFFER_TYPES = (bytes, bytearray, memoryview, array)
_CTYPES = (Array, Structure, Union, _CFuncPtr, _Pointer, _SimpleCData)
_MAX_ARRAY_RANK = 64
_NONFINITE = "expected finite values, got NaN or infinity"
_NOT_RECTANGULAR = "expected a rectangular sample with a numeric dtype"
_STRUCTURED = "structured dtypes are not supported"
_NESTED_MASK = "one mask per column; pass one Masked or one masked array"


def checks_dtype(dtype: Any) -> bool:
    return dtype is not None and dtype.kind in _INPUT_KINDS


def _type_error(value: Any, expected: str) -> str:
    if hasattr(value, "dtype"):
        actual = f"dtype {value.dtype}"
    elif isinstance(value, str):
        actual = f"{type(value).__name__} {value[:80]!r}"
    else:
        actual = type(value).__name__
    return f"expected {expected}, got {actual}"


def _structured(value: Any) -> bool:
    return getattr(getattr(value, "dtype", None), "fields", None) is not None


def is_missing_mask(known: Any, torch: Any = None) -> bool:
    """A false scalar mask marks a missing sample without inspecting its payload."""
    if torch is not None and isinstance(known, torch.Tensor):
        return known.ndim == 0 and not bool(known)
    if _structured(known):
        return False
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


def _cast_scalar(value: Any, dtype: Any, allowed: str, expected: str,
                 np: Any) -> tuple[Any, str | None]:
    if type(value) is float and dtype == np.float64:
        return value, None if math.isfinite(value) else _NONFINITE
    if isinstance(value, np.generic):
        if _structured(value):
            return value, _STRUCTURED
        kind = value.dtype.kind
    elif isinstance(value, bool):
        kind = "b"
    elif isinstance(value, int):
        kind = "i"
    elif isinstance(value, float):
        kind = "f"
    else:
        return value, _type_error(value, expected)
    if kind not in allowed:
        return value, _type_error(value, expected)
    if dtype.kind == "b":
        return value, None
    if dtype.kind in "iu":
        integer = int(value)
        bounds = np.iinfo(dtype)
        return integer, None if bounds.min <= integer <= bounds.max else f"integer out of range for {dtype.name}"
    if kind in "iu":
        integer = int(value)
        reason = f"integer not exactly representable as {dtype.name}"
        limits = np.finfo(dtype)
        if integer.bit_length() >= limits.maxexp and abs(integer) > int(limits.max):
            return value, reason
        try:
            with np.errstate(over="ignore"):
                cast = dtype.type(integer)
        except (ValueError, OverflowError):
            return value, reason
        return cast, None if np.isfinite(cast) and int(cast) == integer else reason

    source = np.asarray(value)
    cast, reason = _cast_array(source, dtype, allowed, expected, np)
    return cast[()], reason


def _cast_array(data: Any, dtype: Any, allowed: str, expected: str, np: Any) -> tuple[Any, str | None]:
    kind = data.dtype.kind
    if kind not in allowed:
        return data, _type_error(data, expected)
    if kind == "f" and not np.isfinite(data).all():
        return data, _NONFINITE
    if data.dtype == dtype:
        return data, None
    if dtype.kind in "iu" and data.size:
        bounds = np.iinfo(dtype)
        if int(data.min()) < bounds.min or int(data.max()) > bounds.max:
            return data, f"integer out of range for {dtype.name}"

    with np.errstate(over="ignore", under="ignore"):
        cast = data.astype(dtype, copy=False)
    if dtype.kind == "f":
        if kind in "iu":
            # Comparing these arrays directly would round the integer operand.
            if any(not np.isfinite(y) or int(x) != int(y) for x, y in zip(data.flat, cast.flat)):
                return data, f"integer not exactly representable as {dtype.name}"
        elif not np.equal(data, cast).all():
            return data, f"float not exactly representable as {dtype.name}"
    return cast, None


def _unsupported_type(value: Any) -> str:
    return f"unsupported input type {type(value).__name__}; pass a built-in number, list, tuple or array"


@lru_cache(maxsize=1)
def _numpy_scalar_types(np: Any) -> tuple[type, ...]:
    return tuple(set(np.sctypeDict.values()))


def _is_scalar(value: Any, np: Any) -> bool:
    cls = type(value)
    return any(cls is scalar for scalar in (bool, int, float, *_numpy_scalar_types(np)))


def _is_sequence(value: Any) -> bool:
    cls = type(value)
    return cls is list or cls is tuple or cls is range


def _as_array(value: Any, np: Any) -> Any:
    cls = type(value)
    if issubclass(cls, np.ndarray):
        return np.asarray(value)
    if cls is np.bytes_ or any(cls is buffer for buffer in _BUFFER_TYPES) or issubclass(cls, _CTYPES):
        try:
            return np.asarray(memoryview(value))
        except (TypeError, ValueError, OverflowError, BufferError) as exc:
            raise ValueError(_NOT_RECTANGULAR) from exc
    return None


def _known_mask(known: Any, rank: int, torch: Any, np: Any) -> Any:
    def bool_list(value: Any, depth: int) -> Any:
        if type(value) is bool:
            return value
        if type(value) is list and depth:
            return [bool_list(part, depth - 1) for part in value]
        raise ValueError(_NESTED_MASK)

    if type(known) is bool:
        return np.asarray(known)
    cls = type(known)
    if issubclass(cls, (Masked, np.ma.MaskedArray)):
        raise ValueError(_NESTED_MASK)
    if issubclass(cls, np.ndarray):
        mask = np.asarray(known)
        if mask.dtype.kind == "b":
            return mask
    if torch is not None and issubclass(cls, torch.Tensor) and known.dtype == torch.bool:
        return known
    if cls is list:
        try:
            return np.asarray(bool_list(known, rank), dtype=bool)
        except ValueError as exc:
            raise ValueError(_NESTED_MASK) from exc
    raise ValueError(_NESTED_MASK)


def _normalize_sequence(value: Any, shape: tuple[int, ...] | None, batch_size: int | None,
                        rank: int, masked: bool, allowed: str, expected: str, np: Any
                        ) -> tuple[Any, list[tuple[slice, str]]]:
    """Pack without NumPy promotion so mixed scalars retain their original kinds and bits."""
    elements: list[Any] = []
    array_errors: list[tuple[slice, str]] = []
    target_shape = shape if batch_size is None or shape is None else (batch_size, *shape)

    def visit(part: Any, axes: tuple[int, ...]) -> tuple[int, ...]:
        if issubclass(type(part), (Masked, np.ma.MaskedArray)):
            raise ValueError(_NESTED_MASK)
        if not _is_sequence(part):
            array = _as_array(part, np)
            if array is None:
                if not masked and not _is_scalar(part, np):
                    raise ValueError(_unsupported_type(part))
                elements.append(part)
                return ()
            if _structured(array):
                raise ValueError(_STRUCTURED)
            if array.dtype.kind not in allowed and not (masked and array.dtype.kind == "O"):
                reason = _type_error(array, expected)
                if not masked:
                    raise ValueError(reason)
                array_errors.append((slice(len(elements), len(elements) + array.size), reason))
            elements.extend(array.flat)
            return array.shape

        size = len(part)
        path = (*axes, size)
        if len(path) > rank:
            raise ValueError(_shape_error(path, shape, batch_size) or _NOT_RECTANGULAR)
        if not size:
            tail = target_shape[len(axes):] if target_shape is not None else ()
            return tail if tail and tail[0] == 0 else (0,)
        children = iter(part)
        child_shape = visit(next(children), path)
        for child in children:
            if visit(child, path) != child_shape:
                raise ValueError(_NOT_RECTANGULAR)
        return (size, *child_shape)

    actual = visit(value, ())
    try:
        data = np.fromiter(elements, dtype=object, count=len(elements)).reshape(actual)
    except ValueError as exc:
        raise ValueError(_NOT_RECTANGULAR) from exc
    return data, array_errors


def _check_missing_payload(value: Any, rank: int, np: Any) -> None:
    if issubclass(type(value), (Masked, np.ma.MaskedArray)):
        raise ValueError(_NESTED_MASK)
    if type(value) is list or type(value) is tuple:
        if rank == 0:
            raise ValueError(_NOT_RECTANGULAR)
        for part in value:
            _check_missing_payload(part, rank - 1, np)


def _admit_tensor(data: Any, known: Any, dtype: Any, allowed: str, expected: str,
                  tensor: TorchKernels, device: Any, np: Any) -> tuple[Any, str | None]:
    torch = tensor.torch
    try:
        target = torch.from_numpy(np.empty(0, dtype=dtype.newbyteorder("="))).dtype
    except TypeError:
        return data, f"dtype {dtype.name} is not supported on Torch"

    if known is not None:
        try:
            known = tensor.as_tensor(known, data.device, torch.bool).broadcast_to(data.shape)
        except (TypeError, ValueError, RuntimeError, OverflowError):
            return data, f"expected a known mask broadcastable to shape {tuple(data.shape)}"
        if not bool(known.any()):
            device = data.device if device is None else device
            return Masked(torch.zeros_like(data, dtype=target, device=device), known.to(device=device)), None
    if data.dtype == target:
        if dtype.kind == "f":
            finite = torch.isfinite(data)
            if not bool((finite if known is None else finite | ~known).all()):
                return data, _NONFINITE
        if known is None:
            return data, None
        return Masked(tensor._fold_where(known, data, torch.zeros_like(data)), known), None

    if tensor.input_kind(data) not in allowed:
        return data, _type_error(data, expected)

    # Use the same exact checks for cross-dtype casts, including unsigned tensor
    # types whose indexing and reduction support varies across Torch versions.
    host = data.detach().to(device="cpu", copy=True)
    if data.dtype == torch.bfloat16:
        host = host.float()
    try:
        source = host.numpy()
    except TypeError:
        return data, _type_error(data, expected)
    mask = None if known is None else known.detach().cpu().numpy()
    _, reason = _cast_array(source if mask is None else source[mask], dtype, allowed, expected, np)
    if reason is not None:
        return data, reason
    result = data.to(target)
    if known is None:
        return result, None
    # Floating tensors can use where directly and keep the cast's autograd history.
    where = torch.where if result.is_floating_point() else tensor._fold_where
    return Masked(where(known, result, torch.zeros_like(result)), known), None


def admit_input(value: Any, dtype: Any, shape: tuple[int, ...] | None,
                batch_size: int | None, tensor: TorchKernels | None, *, device: Any = None) -> tuple[Any, str | None]:
    """Return a leaf-typed input and a reason if admission failed."""
    if value is None:
        return None, None
    np = np_module()
    torch = None if tensor is None else tensor.torch
    if not checks_dtype(dtype):
        if isinstance(value, Masked) and batch_size is None and is_missing_mask(value.known, torch):
            return None, None
        return value, None
    if type(value) is float and dtype == np.float64 and shape in (None, ()) and batch_size is None:
        data = np.asarray(value)
        return (data, None) if math.isfinite(data[()]) else (value, _NONFINITE)

    original = value
    data = None
    known = None
    # Unknown leaf shapes can still use any rank representable by an ndarray.
    rank = _MAX_ARRAY_RANK if shape is None else min(_MAX_ARRAY_RANK, len(shape) + (batch_size is not None))
    allowed, expected = _INPUT_KINDS[dtype.kind]
    array_errors = []
    scalar_elements = False
    try:
        if type(value) is Masked:
            value, mask = value
            known = _known_mask(mask, rank, torch, np)
            if batch_size is None and known.ndim == 0 and not bool(known):
                _check_missing_payload(value, rank, np)
                return None, None
            if issubclass(type(value), (Masked, np.ma.MaskedArray)):
                return original, _NESTED_MASK
        elif issubclass(type(value), np.ma.MaskedArray):
            data = np.asarray(value)
            if _structured(data):
                return original, _STRUCTURED
            mask = np.ma.getmask(value)
            # A missing mask has no shape. Broadcast from the base data below.
            known = np.asarray(True) if mask is np.ma.nomask else ~_known_mask(mask, rank, None, np)
        on_tensor = torch is not None and issubclass(type(value), torch.Tensor)
        if on_tensor:
            data = value
        elif _is_sequence(value):
            data, array_errors = _normalize_sequence(
                value, shape, batch_size, rank, known is not None, allowed, expected, np)
            scalar_elements = True
        elif data is None:
            data = _as_array(value, np)
            if data is None:
                if not _is_scalar(value, np) and (known is None or bool(known.any())):
                    return original, _unsupported_type(value)
                data = np.empty((), dtype=object)
                data[()] = value
                scalar_elements = True
        if not on_tensor and _structured(data):
            return original, _STRUCTURED
    except ValueError as exc:
        return original, str(exc)

    actual = tuple(data.shape)
    reason = _shape_error(actual, shape, batch_size)
    if reason is not None:
        return original, reason
    if on_tensor:
        return _admit_tensor(data, known, dtype, allowed, expected, tensor, device, np)

    if known is not None:
        try:
            if torch is not None and isinstance(known, torch.Tensor):
                known = known.detach().cpu().numpy()
            known = np.broadcast_to(known, actual)
        except (TypeError, ValueError, RuntimeError, OverflowError):
            return original, f"expected a known mask broadcastable to shape {actual}"

    if scalar_elements or (known is not None and data.dtype.kind == "O"):
        for positions, reason in array_errors:
            if known.flat[positions].any():
                return original, reason
        clean = np.zeros(actual, dtype=dtype)
        for index, element in enumerate(data.flat):
            if issubclass(type(element), (Masked, np.ma.MaskedArray)):
                return original, _NESTED_MASK
            if known is None or known.flat[index]:
                if not _is_scalar(element, np):
                    return original, _unsupported_type(element)
                cast, reason = _cast_scalar(element, dtype, allowed, expected, np)
                if reason is not None:
                    return original, reason
                clean.flat[index] = cast
    elif known is not None:
        clean = np.zeros(actual, dtype=dtype)
        if known.any():
            cast, reason = _cast_array(data[known], dtype, allowed, expected, np)
            if reason is not None:
                return original, reason
            clean[known] = cast
    else:
        clean, reason = _cast_array(data, dtype, allowed, expected, np)
        if reason is not None:
            return original, reason
    if tensor is not None and not clean.dtype.isnative:
        clean = clean.astype(dtype.newbyteorder("="))
    return (Masked(clean, known) if known is not None else clean), None
