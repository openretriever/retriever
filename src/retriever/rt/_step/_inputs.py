"""Admission checks on raw inputs, before either backend normalizes missing values."""

from __future__ import annotations

import math
from collections.abc import Iterable
from numbers import Number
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
_NONFINITE = "expected finite values, got NaN or infinity"
_NOT_RECTANGULAR = "expected a rectangular sample with a numeric dtype"
_STRUCTURED = "structured dtypes are not supported"
_NESTED_MASK = "nested masked arrays are not supported; pass one masked array or Masked"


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


def _sequence_shape(value: Any, expected: tuple[int, ...] | None, np: Any) -> tuple[int, ...]:
    """Read only container structure, including empty axes described by the leaf."""
    if isinstance(value, np.ma.MaskedArray):
        raise ValueError(_NESTED_MASK)
    if isinstance(value, np.ndarray):
        if _structured(value):
            raise ValueError(_STRUCTURED)
        return value.shape
    if not isinstance(value, _SEQUENCES):
        if _is_container(value, np):
            try:
                buffer = memoryview(value)
            except TypeError:
                raise ValueError(_unsupported_container(value)) from None
            return np.asarray(buffer).shape
        return ()
    if not len(value):
        return (0, *(expected[1:] if expected and expected[0] == 0 else ()))
    tail = expected[1:] if expected else None
    child = _sequence_shape(value[0], tail, np)
    if any(_sequence_shape(part, tail, np) != child for part in value[1:]):
        raise ValueError(_NOT_RECTANGULAR)
    return (len(value), *child)


def _unsupported_container(value: Any) -> str:
    return f"unsupported container {type(value).__name__}; pass a list, tuple or array"


def _is_container(value: Any, np: Any) -> bool:
    return not isinstance(value, (str, bytes, np.generic)) and (
        isinstance(value, Iterable) or hasattr(type(value), "__getitem__"))


def _sequence_elements(value: Any, np: Any, index: tuple[int, ...] = ()) -> Any:
    if isinstance(value, np.ndarray):
        for tail, element in np.ndenumerate(np.asarray(value)):
            yield index + tail, element
    elif isinstance(value, _SEQUENCES):
        for i, part in enumerate(value):
            yield from _sequence_elements(part, np, (*index, i))
    elif _is_container(value, np):
        yield from _sequence_elements(np.asarray(memoryview(value)), np, index)
    else:
        yield index, value


def _numpy_mask(known: Any, shape: tuple[int, ...], torch: Any, np: Any) -> Any:
    if torch is not None and isinstance(known, torch.Tensor):
        known = known.detach().to(device="cpu", dtype=torch.bool).numpy()
    return np.broadcast_to(np.asarray(known, dtype=bool), shape)


def _admit_tensor(data: Any, known: Any, dtype: Any, allowed: str, expected: str,
                  tensor: TorchKernels, np: Any) -> tuple[Any, str | None]:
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
    if data.dtype == target:
        if dtype.kind == "f":
            finite = torch.isfinite(data)
            if not bool((finite if known is None else finite | ~known).all()):
                return data, _NONFINITE
        if known is None:
            return data, None
        return Masked(tensor._fold_where(known, data, torch.zeros_like(data)), known), None

    kind = tensor.input_kind(data)
    all_unknown = known is not None and not bool(known.any())
    if kind not in allowed:
        if all_unknown:
            return Masked(torch.zeros_like(data, dtype=target), known), None
        return data, _type_error(data, expected)

    # Use the same exact checks for cross-dtype casts, including unsigned tensor
    # types whose indexing and reduction support varies across Torch versions.
    if not all_unknown:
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
                batch_size: int | None, tensor: TorchKernels | None) -> tuple[Any, str | None]:
    """Return a leaf-typed input and a reason if admission failed."""
    if value is None:
        return None, None
    np = np_module()
    torch = None if tensor is None else tensor.torch
    if type(value) is float and dtype == np.float64 and shape in (None, ()) and batch_size is None:
        if math.isfinite(value):
            return np.asarray(value, dtype=dtype), None
        return value, _NONFINITE
    original = value
    known = None
    masked = isinstance(value, (Masked, np.ma.MaskedArray))
    if isinstance(value, Masked):
        value, known = value
        if batch_size is None and is_missing_mask(known, torch):
            return None, None
    if not checks_dtype(dtype):
        return original, None
    if isinstance(original, np.ma.MaskedArray):
        value, mask = np.ma.getdata(value), np.ma.getmaskarray(value)
        if _structured(mask):
            return original, _STRUCTURED
        known = ~mask
    if _structured(value) or _structured(known):
        return original, _STRUCTURED

    allowed, expected = _INPUT_KINDS[dtype.kind]
    on_tensor = torch is not None and isinstance(value, torch.Tensor)
    elements = False
    try:
        if isinstance(value, _SEQUENCES):
            expected_shape = shape
            if batch_size is not None and shape is not None:
                expected_shape = (batch_size, *shape)
            try:
                actual = _sequence_shape(value, expected_shape, np)
            except ValueError as exc:
                return original, str(exc)
            data, elements = value, True
        elif on_tensor or type(value) is np.ndarray:
            data, actual = value, tuple(value.shape)
        elif isinstance(value, (Number, np.generic, str, bytes)):
            data, actual, elements = value, (), True
        elif isinstance(value, np.ndarray):
            data = np.asarray(value)
            actual = data.shape
        else:
            try:
                buffer = memoryview(value)
            except TypeError:
                return original, _unsupported_container(value)
            data = np.asarray(buffer)
            actual = data.shape
    except (TypeError, ValueError, OverflowError):
        return original, _NOT_RECTANGULAR

    reason = _shape_error(actual, shape, batch_size)
    if reason is not None:
        return original, reason
    if on_tensor:
        return _admit_tensor(data, known, dtype, allowed, expected, tensor, np)

    if masked:
        try:
            known = _numpy_mask(known, actual, torch, np)
        except (TypeError, ValueError, RuntimeError, OverflowError):
            return original, f"expected a known mask broadcastable to shape {actual}"

    if elements or (masked and data.dtype.kind == "O"):
        clean = np.zeros(actual, dtype=dtype)
        for index, element in _sequence_elements(data, np):
            if not masked or known[index]:
                cast, reason = _cast_scalar(element, dtype, allowed, expected, np)
                if reason is not None:
                    return original, reason
                clean[index] = cast
    elif masked:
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
    return (Masked(clean, known) if masked else clean), None
