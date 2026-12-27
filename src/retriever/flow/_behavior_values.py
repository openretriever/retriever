"""Value-level helpers for ``Behavior`` / ``Stream`` operators (private).

This module holds the parts of ``Behavior`` and ``EventStream`` that act on plain values:

- the missing-value convention (a missing scalar is ``None``; missing array
  elements are masked elements of a ``numpy.ma.MaskedArray``; NaN is missing
  everywhere: every operator reads a NaN scalar as ``None`` and a NaN array
  element as a masked element, see :func:`norm`),
- three-valued ``and`` / ``or`` / ``not`` and the reductions,
- sampling-schedule helpers (timestamp views, fixed schedules),
- ``TimeFold``, the incremental left fold over a time-sorted sequence that
  backs ``EventStream.fold``, ``EventStream.fold_timed`` and ``Behavior.scan``,
- static ``dtype`` / ``shape`` metadata rules (computed without sampling).

numpy is imported lazily, on first use, so importing ``retriever`` does not
require numpy.
"""

from __future__ import annotations

import bisect
import functools
import itertools
import math
import operator
import threading
from collections import deque
from collections.abc import Sequence
from typing import Any, Callable, Dict, Iterable, Mapping, NamedTuple, NoReturn, Optional, Tuple, Union

from retriever._internal.optional import np_module, np_or_none
from retriever.types import TriBool
from retriever._internal.sample_values import (
    NO_VALUE,
    _KIND_PY_TYPE,
    _NUMERIC_KINDS,
    _PY_REP,
    _WEAK_TYPES,
    holds,
    out,
    same_dtype,
    value_meta,
)


class StreamExpr(NamedTuple):
    """Read-only record of the built-in operation that made a ``Behavior``.

    ``op`` is the operation name, ``operands`` the input streams (plain
    values are lifted to ``Behavior.constant``), and ``params`` a read-only
    mapping of the non-stream parameters. ``dtype`` and ``shape`` are the
    result's static metadata (the same as ``Behavior.dtype`` and
    ``Behavior.shape``), ``None`` when unknown.
    """

    op: str
    operands: Tuple[Any, ...]
    params: Any
    dtype: Any = None
    shape: Optional[Tuple[int, ...]] = None


# ---------------------------------------------------------------------------
# Missing values
# ---------------------------------------------------------------------------


def masked_all(shape: Tuple[int, ...], dtype: Any = float) -> Any:
    """A wholly masked array of ``shape`` and ``dtype`` (default ``float64``).

    Unlike ``np.ma.masked_all``, the data under the mask is zero, not
    uninitialized memory, so arithmetic on it raises no overflow warnings.
    """
    np = np_module()
    return np.ma.array(np.zeros(shape, dtype=dtype), mask=np.ones(shape, dtype=bool))


def _mask_none(arr: Any) -> Any:
    """Turn ``None`` elements of an object array into masked elements."""
    np = np_module()
    if arr.ndim == 0:
        item = arr.item()
        return None if item is None else item
    mask = np.vectorize(lambda e: e is None or e is np.ma.masked, otypes=[bool])(arr)
    if not mask.any():
        return arr
    if mask.all():
        return masked_all(arr.shape)
    placeholder = next(e for e, m in zip(arr.ravel(), mask.ravel()) if not m)
    filled = [placeholder if m else e for e, m in zip(arr.ravel(), mask.ravel())]
    try:
        data = np.asarray(filled).reshape(arr.shape)
    except ValueError:
        data = np.asarray(filled, dtype=object).reshape(arr.shape)
    return np.ma.array(data, mask=mask)


def _mask_nan(arr: Any) -> Any:
    """Mask the NaN elements of an array (NaN is missing); other arrays are unchanged.

    A float or complex array (masked or not) with a NaN element becomes a
    masked array with that element masked. An object array has its NaN
    float elements masked. A 0-d array that is NaN becomes ``None``.
    """
    np = np_module()
    kind = arr.dtype.kind
    if kind in "fc":
        data = np.ma.getdata(arr)
        nan = np.isnan(data)
    elif kind == "O":
        data = np.ma.getdata(arr)
        nan = np.vectorize(_is_nan_scalar, otypes=[bool])(data) if data.size else np.zeros(data.shape, bool)
    else:
        return arr
    if not nan.any():
        return arr
    if arr.ndim == 0:
        return None
    return np.ma.array(data, mask=np.ma.getmaskarray(arr) | nan)


def norm(value: Any) -> Any:
    """Return the canonical form of a sampled value.

    ``None``, the numpy masked constant and a NaN scalar become ``None``.
    NaN elements of an array become masked elements (NaN is missing). Lists
    and tuples become numpy arrays (``None`` elements become masked
    elements). Other values are returned unchanged.
    """
    if value is None:
        return None
    np = np_module()
    if value is np.ma.masked:
        return None
    if isinstance(value, np.ndarray):
        if value.dtype == object and not isinstance(value, np.ma.MaskedArray):
            value = _mask_none(value)
            if not isinstance(value, np.ndarray):
                return norm(value)
        return _mask_nan(value)
    if isinstance(value, (list, tuple)):
        try:
            arr = np.asarray(value)
        except ValueError:
            arr = np.asarray(value, dtype=object)
        if arr.dtype == object:
            arr = _mask_none(arr)
            if not isinstance(arr, np.ndarray):
                return norm(arr)
        return _mask_nan(arr)
    if isinstance(value, TriBool):
        return value.to_optional()
    if _is_nan_scalar(value) or (
        isinstance(value, np.generic) and value.dtype.kind in "fc" and bool(np.isnan(value))
    ):
        return None
    return value


def nan_as_missing(value: Any) -> Any:
    """A value with the NaN rule applied, without other conversions.

    A NaN scalar (Python or numpy) becomes ``None``; an array with NaN
    elements becomes a masked array with them masked. Other values
    (lists included) are returned unchanged.
    """
    if value is None or isinstance(value, (list, tuple)):
        return value
    np = np_module()
    if isinstance(value, np.ndarray):
        return _mask_nan(value)
    if _is_nan_scalar(value) or (
        isinstance(value, np.generic) and value.dtype.kind in "fc" and bool(np.isnan(value))
    ):
        return None
    return value


def data_and_mask(value: Any) -> Optional[Tuple[Any, Any]]:
    """Return ``(data, mask)`` arrays for a value, or ``None`` if it is missing."""
    np = np_module()
    value = norm(value)
    if value is None:
        return None
    if isinstance(value, np.ma.MaskedArray):
        return np.asarray(np.ma.getdata(value)), np.ma.getmaskarray(value)
    data = np.asarray(value)
    return data, np.zeros(data.shape, dtype=bool)


def py_scalar(value: Any) -> Any:
    """Return a numeric numpy scalar or 0-d array as a Python number.

    A masked 0-d array becomes ``None``. Other values are returned unchanged.
    The operators apply this to their operands, so a scalar operand is always
    a Python number: scalar arithmetic follows Python, and a scalar combined
    with an array follows numpy's rule for Python scalars.
    """
    np = np_module()
    if isinstance(value, np.generic):
        return value.item() if value.dtype.kind in _NUMERIC_KINDS else value
    if isinstance(value, np.ndarray) and value.ndim == 0 and value.dtype.kind in _NUMERIC_KINDS:
        if isinstance(value, np.ma.MaskedArray) and bool(np.ma.getmaskarray(value)):
            return None
        return value.item()
    return value


def _unwrap_masked(value: Any, np: Any) -> Tuple[Any, Any, bool]:
    """Return ``(plain_or_scalar, mask_or_none, is_0d_masked)`` for a value.

    Masked arrays are unwrapped to plain ``np.ndarray`` data + boolean mask so
    operators run with NumPy's weak-scalar (NEP 50) promotion instead of
    ``numpy.ma`` coercing Python scalars to ``float64`` / ``int64``.
    """
    if not isinstance(value, np.ma.MaskedArray):
        return value, None, False
    if value.ndim == 0:
        if bool(np.ma.getmaskarray(value)):
            return None, None, True
        return value.item(), None, False
    mask = np.ma.getmaskarray(value) if np.ma.is_masked(value) else None
    return np.asarray(np.ma.getdata(value)), mask, False


def binop(op: Callable[[Any, Any], Any], a: Any, b: Any) -> Any:
    """Apply a binary operator; missing in, missing out (elementwise).

    Scalar operands are Python numbers when ``op`` runs (see :func:`py_scalar`).
    """
    a = py_scalar(norm(a))
    b = py_scalar(norm(b))
    if a is None or b is None:
        return None
    np = np_module()
    a, ma, a_missing = _unwrap_masked(a, np)
    b, mb, b_missing = _unwrap_masked(b, np)
    if a_missing or b_missing:
        return None
    a, b = _big_int_as(a, b), _big_int_as(b, a)
    if ma is None and mb is None:
        return out(op(a, b))
    mask = ma if mb is None else (mb if ma is None else (ma | mb))
    with np.errstate(all="ignore"):
        res = op(a, b)
    res_arr = np.asarray(res)
    if res_arr.ndim == 0 and mask.ndim > 0:
        return out(res)
    mask = np.broadcast_to(mask, res_arr.shape)
    if op is operator.truediv and res_arr.dtype.kind in "biufc":
        aa, bb = np.asarray(a), np.asarray(b)
        if aa.dtype.kind in "biufc" and bb.dtype.kind in "biufc":
            with np.errstate(all="ignore"):
                tiny = np.finfo(float).tiny
                bad = (np.absolute(aa) * tiny >= np.absolute(bb)) | ~np.isfinite(res_arr)
            mask = mask | np.broadcast_to(bad, res_arr.shape)
    return out(np.ma.array(res_arr, mask=mask))


def _big_int_as(x: Any, other: Any) -> Any:
    """A Python int outside the int64 and uint64 ranges, as ``other``'s float or complex dtype.

    Such an int can meet an array when its metadata is unknown (for example
    a constant ``2**70``). numpy would make an object array; a weak scalar
    (NEP 50) takes the float or complex array's dtype instead.
    Other values are returned unchanged.
    """
    if type(x) is not int or -(2**63) <= x < 2**64:
        return x
    np = np_module()
    if not isinstance(other, np.ndarray) or other.dtype.kind not in "fc":
        return x
    try:
        f = float(x)
    except OverflowError:
        f = math.copysign(math.inf, x)
    with np.errstate(over="ignore"):
        return other.dtype.type(f)


def unop(op: Callable[[Any], Any], a: Any) -> Any:
    """Apply a unary operator; missing in, missing out (elementwise)."""
    a = py_scalar(norm(a))
    if a is None:
        return None
    np = np_module()
    a, mask, a_missing = _unwrap_masked(a, np)
    if a_missing:
        return None
    if mask is None:
        return out(op(a))
    with np.errstate(all="ignore"):
        res = np.asarray(op(a))
    return out(np.ma.array(res, mask=np.broadcast_to(mask, res.shape)))


_INT_CHECKED_OPS = frozenset({"add", "sub", "mul", "neg", "abs", "maximum", "minimum", "clip"})


def check_int_result(
    op: str, fn: Callable[..., Any], dtype: Any, shape: Optional[Tuple[int, ...]]
) -> Callable[..., Any]:
    """``fn``, made to raise ``OverflowError`` for a Python int outside ``dtype``.

    Scalar-only int arithmetic is Python arithmetic, which does not wrap, so
    ``int64 + int64`` on scalars can give an int outside the int64 range that
    the metadata reports. Such a value is never returned. ``fn`` is returned
    unchanged unless ``op`` is an arithmetic, ``maximum``, ``minimum`` or
    ``clip`` operation whose result dtype is an int dtype and whose result
    can be a scalar (shape ``()`` or unknown).
    """
    bounds = int_result_bounds(op, dtype, shape)
    if bounds is None:
        return fn
    lo, hi = bounds

    def checked(*args: Any) -> Any:
        r = fn(*args)
        if type(r) is int and not lo <= r <= hi:
            int_overflow(op, r, dtype)
        return r

    return checked


def int_result_bounds(
    op: str, dtype: Any, shape: Optional[Tuple[int, ...]]
) -> Optional[Tuple[int, int]]:
    """``(min, max)`` of ``dtype`` when :func:`check_int_result` checks ``op``, else ``None``."""
    if op not in _INT_CHECKED_OPS or dtype is None or dtype.kind not in "iu":
        return None
    if shape is not None and shape != ():
        return None
    info = np_module().iinfo(dtype)
    return int(info.min), int(info.max)


def int_overflow(op: str, value: int, dtype: Any) -> NoReturn:
    """Raise the ``OverflowError`` of :func:`check_int_result`."""
    info = np_module().iinfo(dtype)
    raise OverflowError(
        f"{op!r}: the scalar int result {value} does not fit the reported dtype "
        f"{dtype} (range {int(info.min)} to {int(info.max)}); Python ints do not wrap. "
        "Convert an operand to float (for example x * 1.0) when results can leave this range."
    )


# ---------------------------------------------------------------------------
# Three-valued logic
# ---------------------------------------------------------------------------


def _logic_data_and_mask(value: Any) -> Optional[Tuple[Any, Any]]:
    """:func:`data_and_mask` for logic: NaN elements count as missing too.

    NaN is a missing value everywhere (see :func:`is_missing`), so a NaN
    truth value is unknown rather than True.
    """
    dm = data_and_mask(value)
    if dm is None:
        return None
    data, mask = dm
    np = np_module()
    if data.dtype.kind in "fc":
        mask = mask | np.isnan(data)
    elif data.dtype == object:
        if data.ndim == 0:
            nan = np.asarray(_is_nan_scalar(data.item()))
        else:
            nan = np.vectorize(_is_nan_scalar, otypes=[bool])(data)
        mask = mask | nan
    return data, mask


def truth(value: Any) -> Tuple[Any, Any]:
    """Return ``(value, known)`` boolean arrays (0-d for a scalar).

    Missing values (``None``, masked elements and NaN) are unknown.
    """
    np = np_module()
    dm = _logic_data_and_mask(value)
    if dm is None:
        return np.asarray(False), np.asarray(False)
    data, mask = dm
    known = ~mask
    return np.where(known, data, False).astype(bool) & known, known


def pack(value: Any, known: Any) -> Any:
    """Build a boolean result from value and known arrays."""
    np = np_module()
    value = np.asarray(value, dtype=bool)
    known = np.asarray(known, dtype=bool)
    value, known = np.broadcast_arrays(value, known)
    if value.ndim == 0:
        return bool(value) if bool(known) else None
    if known.all():
        return value.copy()
    return np.ma.array(value.copy(), mask=~known)


def and3(a: Any, b: Any) -> Any:
    """False if either side is definitely False; True if both are True; else missing."""
    va, ka = truth(a)
    vb, kb = truth(b)
    false_def = (ka & ~va) | (kb & ~vb)
    true_def = va & vb
    return pack(true_def, true_def | false_def)


def or3(a: Any, b: Any) -> Any:
    """True if either side is definitely True; False if both are False; else missing."""
    va, ka = truth(a)
    vb, kb = truth(b)
    true_def = va | vb
    false_def = ka & ~va & kb & ~vb
    return pack(true_def, true_def | false_def)


def not3(a: Any) -> Any:
    """Logical not; missing stays missing."""
    va, ka = truth(a)
    return pack(~va & ka, ka)


def select_value(control: Any, a: Any, b: Any) -> Any:
    """Select branch values wherever the control is known."""
    choose_a, known = truth(control)
    if choose_a.ndim == 0:
        return norm(a if choose_a else b) if known else None

    np = np_module()
    a, b = norm(a), norm(b)
    # A wholly missing branch contributes a mask without changing the other dtype.
    ad = np.ma.getdata(a if a is not None else b)
    bd = np.ma.getdata(b if b is not None else a)
    am = True if a is None else np.ma.getmaskarray(a)
    bm = True if b is None else np.ma.getmaskarray(b)
    data = np.where(choose_a, ad, bd)
    mask = ~known | np.where(choose_a, am, bm)
    return np.ma.array(data, mask=mask) if mask.any() else data


def known_true(a: Any) -> Any:
    """True where the value is known, missing where it is missing."""
    np = np_module()
    _, ka = truth(a)
    return pack(np.ones(ka.shape, dtype=bool), ka)


# ---------------------------------------------------------------------------
# Reductions
# ---------------------------------------------------------------------------


def _axis(data: Any, axis: Optional[int]) -> Optional[int]:
    return None if data.ndim == 0 else axis


def reduce_all(value: Any, axis: Optional[int]) -> Any:
    """False if any element is False, else missing if any is missing (NaN included), else True."""
    np = np_module()
    dm = _logic_data_and_mask(value)
    if dm is None:
        return None
    data, mask = dm
    ax = _axis(data, axis)
    val = np.where(mask, False, data).astype(bool)
    false_any = np.any(~mask & ~val, axis=ax)
    miss_any = np.any(mask, axis=ax)
    return pack(~false_any, false_any | ~miss_any)


def reduce_any(value: Any, axis: Optional[int]) -> Any:
    """True if any element is True, else missing if any is missing (NaN included), else False."""
    np = np_module()
    dm = _logic_data_and_mask(value)
    if dm is None:
        return None
    data, mask = dm
    ax = _axis(data, axis)
    val = np.where(mask, False, data).astype(bool)
    true_any = np.any(~mask & val, axis=ax)
    miss_any = np.any(mask, axis=ax)
    return pack(true_any, true_any | ~miss_any)


def reduce_num(kind: str, value: Any, axis: Optional[int]) -> Any:
    """sum, max, min, mean or norm; missing if any reduced element is missing.

    Empty input: sum is 0, norm is 0.0, and max, min and mean are NaN.
    """
    np = np_module()
    dm = data_and_mask(value)
    if dm is None:
        return None
    data, mask = dm
    ax = _axis(data, axis)
    miss_any = np.any(mask, axis=ax)
    size = data.size if ax is None else data.shape[ax]
    if kind == "sum":
        res = np.sum(data, axis=ax)
    elif kind == "norm":
        res = np.linalg.norm(data, axis=ax)
    elif size == 0:
        if ax is None:
            res = np.asarray(np.nan)
        else:
            keep = ax % data.ndim
            shape = tuple(s for i, s in enumerate(data.shape) if i != keep)
            res = np.full(shape, np.nan)
    else:
        fn = {"max": np.max, "min": np.min, "mean": np.mean}[kind]
        res = fn(data, axis=ax)
    if np.ndim(res) == 0:
        return None if bool(miss_any) else out(res)
    return out(np.ma.array(res, mask=miss_any))


# ---------------------------------------------------------------------------
# is_set, default, stack, indexing
# ---------------------------------------------------------------------------


def _is_nan_scalar(e: Any) -> bool:
    try:
        return isinstance(e, (float, complex)) and math.isnan(abs(e) if isinstance(e, complex) else e)
    except TypeError:
        return False


def is_set(value: Any) -> Any:
    """Elementwise: not missing (``None`` or masked) and not NaN."""
    np = np_module()
    value = norm(value)
    if value is None:
        return False
    if isinstance(value, np.ma.MaskedArray) or isinstance(value, np.ndarray):
        data, mask = data_and_mask(value)  # type: ignore[misc]
        ok = ~mask
        if data.dtype.kind in "fc":
            ok = ok & ~np.isnan(data)
        elif data.dtype == object:
            ok = ok & np.vectorize(lambda e: not _is_nan_scalar(e), otypes=[bool])(data)
        return out(ok)
    if isinstance(value, np.generic):
        value = value.item()
    return not _is_nan_scalar(value)


def is_missing(value: Any) -> Any:
    """Complement of :func:`is_set`."""
    np = np_module()
    res = is_set(value)
    if isinstance(res, np.ndarray):
        return ~res
    return not res


def default(value: Any, fill: Any, dtype: Any = None, shape: Optional[Tuple[int, ...]] = None) -> Any:
    """Replace missing elements (where :func:`is_missing` is True) with ``fill``.

    ``dtype`` and ``shape`` are the result's static metadata (see
    :func:`default_meta`). With a known ``dtype`` the fill is cast to it (the
    cast never changes the fill's value) and so is the result. With a known
    shape that has axes, a wholly missing value gives the fill broadcast to
    that shape. Without them, the value or the fill is returned as it is.
    """
    np = np_module()
    value = norm(value)
    ok = is_set(value)
    shaped = shape is not None and len(shape) > 0
    if dtype is None and not shaped:
        if not isinstance(ok, np.ndarray):
            return value if ok else fill
        data, _ = data_and_mask(value)  # type: ignore[misc]
        return out(np.where(ok, data, fill))
    raw = np.ma.getdata(fill) if isinstance(fill, np.ma.MaskedArray) else fill
    fill_arr = np.asarray(raw, dtype=dtype)
    if shaped:
        fill_arr = np.broadcast_to(fill_arr, shape)
    if not isinstance(ok, np.ndarray):
        if ok:
            return value
        return out(np.array(fill_arr))  # a copy; a 0-d result becomes a Python number
    data, _ = data_and_mask(value)  # type: ignore[misc]
    if dtype is None:
        return out(np.where(ok, data, fill))
    return out(np.where(ok, data, fill_arr).astype(dtype, copy=False))


def fill_shape(value: Any, shape: Tuple[int, ...]) -> Any:
    """``value`` broadcast to ``shape`` (a copy); ``None`` and values of that shape are unchanged.

    A scalar is repeated, and an array of a smaller shape that broadcasts
    (for example a reset of shape ``(1,)`` for a gate of shape ``(2,)``) is
    broadcast. A value that does not broadcast is returned unchanged.
    """
    np = np_module()
    if value is None or tuple(np.shape(value)) == tuple(shape):
        return value
    if np.ndim(value) == 0:
        return np.full(shape, value)
    try:
        if isinstance(value, np.ma.MaskedArray):
            data = np.broadcast_to(np.ma.getdata(value), shape)
            mask = np.broadcast_to(np.ma.getmaskarray(value), shape)
            return np.ma.array(data.copy(), mask=mask.copy())
        return np.array(np.broadcast_to(value, shape))
    except ValueError:
        return value


def _int_pair(a: Any, b: Any) -> bool:
    """True for two Python ints (bools count as ints) that are not both bools."""
    ta, tb = type(a), type(b)
    return ta in (bool, int) and tb in (bool, int) and not (ta is bool and tb is bool)


def maximum(a: Any, b: Any) -> Any:
    """Elementwise maximum (``np.maximum``); two Python ints compare as Python ints.

    numpy turns a Python int above the int64 range into uint64, and the
    maximum of uint64 and int64 is float64. A Python int result keeps the
    value exact. Using ``np.maximum`` instead of ``np.ma.maximum`` preserves
    weak-scalar (NEP 50) dtype promotion on scalar bounds.
    """
    if _int_pair(a, b):
        return int(max(a, b))
    return np_module().maximum(a, b)


def minimum(a: Any, b: Any) -> Any:
    """Elementwise minimum (``np.minimum``); two Python ints compare as Python ints."""
    if _int_pair(a, b):
        return int(min(a, b))
    return np_module().minimum(a, b)


def clip_value(x: Any, *bounds: Any, has_lo: bool, has_hi: bool) -> Any:
    """``min(max(x, lo), hi)`` with the arithmetic missing rule (``Behavior.clip``)."""
    i = 0
    if has_lo:
        x = binop(maximum, x, bounds[i])
        i += 1
    if has_hi:
        x = binop(minimum, x, bounds[i])
    return out(norm(x)) if x is not None else None


def stack_shape(shape: Any) -> Optional[Tuple[int, ...]]:
    """Normalize the ``shape=`` argument of ``Behavior.stack`` to a tuple of ints.

    Accepts ``None``, an int, or a sequence of ints; numpy integers count as
    ints. A bool (or a bool element) raises ``TypeError``.
    """
    return as_shape(shape, "Behavior.stack")


def as_shape(shape: Any, what: str) -> Optional[Tuple[int, ...]]:
    """Normalize a ``shape=`` argument to a tuple of non-negative ints (or ``None``).

    Accepts ``None``, an int, or a sequence of ints (``()`` for a scalar);
    numpy integers count as ints. A bool (or a bool element) raises
    ``TypeError``; a negative dimension raises ``ValueError``.
    """
    if shape is None:
        return None
    np = np_module()

    def dim(d: Any) -> int:
        if isinstance(d, (bool, np.bool_)):
            raise TypeError(f"{what}: shape must be ints, not bool (got {shape!r})")
        try:
            n = operator.index(d)
        except TypeError:
            raise TypeError(
                f"{what}: shape must be an int or a sequence of ints (got {shape!r})"
            ) from None
        if n < 0:
            raise ValueError(f"{what}: shape dimensions must be >= 0 (got {shape!r})")
        return n

    if isinstance(shape, (bool, np.bool_)) or not isinstance(shape, (Sequence, np.ndarray)) or (
        isinstance(shape, np.ndarray) and shape.ndim == 0
    ):
        return (dim(shape),)
    return tuple(dim(d) for d in shape)


def stack(
    values: Iterable[Any],
    *,
    shape: Optional[Union[int, Tuple[int, ...]]] = None,
    missing: str = "none",
    dtype: Any = None,
    item_shape: Optional[Tuple[int, ...]] = None,
) -> Any:
    """Stack sampled values on a new first axis.

    The values must all be scalars or all be arrays of one shape. A missing
    value becomes a masked row (every element of that row is masked); masked
    elements inside an array value stay masked. When ``shape`` is given and
    every item is missing, returns a fully masked array of shape
    ``(len(values),) + tuple(shape)``. With ``missing="any"``, if any item is
    missing or has any masked or NaN element, returns ``None``. Raises
    ``ValueError`` when the shapes differ. With ``dtype``, the result is cast
    to it, and ``item_shape`` (used only without ``shape``) is the shape of
    the rows when every item is missing; ``Behavior.stack`` passes the
    items' static dtype and shape.
    """
    if shape is None and item_shape:
        vals = list(values)
        if vals and all(norm(v) is None for v in vals):
            shape = item_shape
        values = vals
    res = _stack(values, shape=shape, missing=missing)
    if dtype is not None and res is not None:
        res = res.astype(dtype, copy=False)
    return res


def _stack(
    values: Iterable[Any],
    *,
    shape: Optional[Union[int, Tuple[int, ...]]],
    missing: str,
) -> Any:
    if missing not in ("none", "any"):
        raise ValueError(f'Behavior.stack: missing must be "none" or "any" (got {missing!r})')
    target_shape = stack_shape(shape)

    np = np_module()
    vals = [norm(v) for v in values]
    if missing == "any":
        for v in vals:
            if has_missing(v):
                return None

    if not vals:
        if target_shape is not None:
            return masked_all((0,) + target_shape)
        return np.asarray([], dtype=float)

    missing_flags = [v is None for v in vals]
    present = [v for v in vals if v is not None]
    shapes = sorted({tuple(np.shape(v)) for v in present})
    if len(shapes) > 1:
        raise ValueError(
            "Behavior.stack: items must all be scalars or all be arrays of one shape; "
            f"got shapes {shapes}"
        )
    if target_shape is not None and shapes and shapes[0] != target_shape:
        raise ValueError(
            f"Behavior.stack: items must have shape {target_shape}; got {shapes[0]}"
        )

    if not present:
        if target_shape is not None:
            return masked_all((len(vals),) + target_shape)
        return masked_all((len(vals),))

    inner_masked = any(isinstance(v, np.ma.MaskedArray) for v in present)
    if not any(missing_flags) and not inner_masked:
        return out(np.asarray(vals))
    if not inner_masked:
        placeholder = present[0]
        data = np.asarray([placeholder if m else v for v, m in zip(vals, missing_flags)])
        mask = np.asarray(missing_flags, dtype=bool).reshape((-1,) + (1,) * (data.ndim - 1))
        return np.ma.array(data, mask=np.broadcast_to(mask, data.shape))
    item_shape = shapes[0]
    placeholder = np.ma.getdata(present[0])
    data = np.asarray([placeholder if m else np.ma.getdata(v) for v, m in zip(vals, missing_flags)])
    mask = np.asarray(
        [np.ones(item_shape, dtype=bool) if m else np.ma.getmaskarray(v) for v, m in zip(vals, missing_flags)]
    )
    return out(np.ma.array(data, mask=mask))


def is_basic_index(key: Any) -> bool:
    """True for a tuple of independent NumPy indices."""
    np = np_module()
    if not isinstance(key, tuple):
        return False
    for k in key:
        if k is None or k is Ellipsis or isinstance(k, slice):
            continue
        if isinstance(k, (int, np.integer)) and not isinstance(k, (bool, np.bool_)):
            continue
        if isinstance(k, (list, tuple, np.ndarray)) and not np.ma.is_masked(k):
            try:
                array = np.asarray(k)
            except (TypeError, ValueError):
                return False
            if array.dtype.kind in "iu" or (not array.size and isinstance(k, (list, tuple))):
                continue
        return False
    return True


def index(value: Any, key: Any, key_is_dynamic: bool) -> Any:
    """``value[key]``; a boolean array key selects elements (a mask).

    NumPy handles the empty tuple and tuple keys containing integers, slices,
    ``Ellipsis``, ``None`` (a new axis), or integer arrays or sequences.
    A missing value, a missing key, or a mask with any missing element
    gives a missing result.
    """
    np = np_module()
    if isinstance(value, (list, tuple)) and isinstance(key, (int, slice)) and not isinstance(key, bool):
        # Plain sequence with an int or slice key: keep the element types.
        return value[key]
    value = norm(value)
    if value is None:
        return None
    if is_basic_index(key):
        return out(value[key])
    if key_is_dynamic or isinstance(key, (list, tuple, np.ndarray)):
        key = norm(key)
        if key is None:
            return None
        if isinstance(key, np.ma.MaskedArray):
            if np.ma.is_masked(key):
                return None
            key = np.asarray(np.ma.getdata(key))
    return out(value[key])


def single(value: Any) -> Any:
    """The one element (or row) of an array whose first axis has length 1, else missing."""
    np = np_module()
    value = norm(value)
    if value is None or np.ndim(value) == 0 or np.shape(value)[0] != 1:
        return None
    return out(value[0])


def has_missing(value: Any) -> bool:
    """True if the value is missing or has any masked or NaN element."""
    np = np_module()
    res = is_missing(value)
    if isinstance(res, np.ndarray):
        return bool(res.any())
    return bool(res)


def is_wholly_missing(value: Any) -> bool:
    """True when ``value`` is missing as a whole.

    Uses the library's missing rule (:func:`is_missing`: ``None``, masked, or
    NaN): ``None``, ``ma.masked``, a NaN scalar, or a non-empty array whose
    every element is masked or NaN. An empty array is not missing.
    """
    if value is None:
        return True
    np = np_module()
    if value is np.ma.masked:
        return True
    v = norm(value)
    if v is None:
        return True
    if isinstance(v, np.ndarray) and v.size == 0:
        return False
    return bool(np.all(is_missing(v)))


# ---------------------------------------------------------------------------
# Memory steps (one scheduled sample each)
# ---------------------------------------------------------------------------


def scalar_extreme(kind: str, a: Any, b: Any) -> Any:
    """Exact max or min of two Python numbers, or ``None`` when numpy must combine them.

    Two ints compare as Python ints: a value outside the int64 range would
    turn into uint64 or object in numpy, and ``np.minimum`` of uint64 and
    int64 is float64. An int and a float also compare in Python, because
    numpy rounds the int to float64 and loses it above 2**53. The result is
    then a float, as in numpy, unless a float cannot hold the int. An int that
    fits no 64-bit type is an object in numpy, which already compares exactly.
    """
    pick = max if kind == "max" else min
    if _int_pair(a, b):
        return int(pick(a, b))
    if {type(a), type(b)} != {int, float} or a != a or b != b:
        return None
    if not -(2**63) <= (a if type(a) is int else b) < 2**64:
        return None
    result = pick(a, b)
    return float(result) if holds(result, np_module().dtype(float)) else result


def running_extreme(kind: str, acc: Any, value: Any) -> Any:
    """Elementwise running max or min; missing samples (and elements) are ignored."""
    np = np_module()
    fn = np.maximum if kind == "max" else np.minimum
    v = py_scalar(norm(value))
    if v is None:
        return acc
    if acc is None:
        return out(v) if not isinstance(v, np.ma.MaskedArray) else v
    acc = py_scalar(acc)
    # Scalar samples are Python numbers (numpy scalars become Python numbers above).
    exact = scalar_extreme(kind, acc, v)
    if exact is not None:
        return exact
    dv, mv = data_and_mask(v)  # type: ignore[misc]
    da, ma = data_and_mask(acc)  # type: ignore[misc]
    # A scalar combined with an array is weak (as in the operators): when it
    # holds in the array's dtype it takes that dtype, so a float32 array and
    # a Python float give float32 on every numpy version.
    dv = _weak_as(v, dv, da)
    da = _weak_as(acc, da, dv)
    kv, ka = ~mv, ~ma
    new = np.where(kv & ka, fn(dv, da), np.where(kv, dv, da))
    return out(np.ma.array(new, mask=~(kv | ka)))


def _weak_as(scalar: Any, data: Any, other: Any) -> Any:
    """``data`` (the array form of ``scalar``) cast to ``other``'s dtype when ``scalar`` is weak.

    Applies when ``scalar`` is a Python number, ``other`` is an array with
    axes of a numeric dtype whose kind is not below the scalar's kind, and
    the scalar holds in that dtype. Otherwise ``data`` is returned unchanged.
    """
    np = np_module()
    if not is_weak_scalar(scalar) or other.ndim == 0 or other.dtype.kind not in _NUMERIC_KINDS:
        return data
    d = other.dtype
    if _PY_ORDER[type(scalar)] > _KIND_ORDER[d.kind] or not holds(scalar, d):
        return data
    return np.asarray(scalar, dtype=d)


def latch_step(prev: Any, value: Any, reset: Any, has_reset: bool) -> Any:
    """Set wins: ``value | (prev & ~reset)``; missing neither sets nor resets."""
    np = np_module()
    vv, _ = truth(value)
    prev_arr = np.asarray(prev, dtype=bool)
    if has_reset:
        rv, _ = truth(reset)
        return out(vv | (prev_arr & ~rv))
    return out(vv | prev_arr)


def accumulate_step(prev: Any, dt: float, value: Any, reset: Any, has_reset: bool) -> Any:
    """Reset to 0 first, then add ``dt`` where the gate is True at this sample."""
    np = np_module()
    vv, _ = truth(value)
    base = np.asarray(prev, dtype=float)
    if has_reset:
        rv, _ = truth(reset)
        base = np.where(rv, 0.0, base)
    return out(base + np.where(vv, float(dt), 0.0))


def held_time_step(since: Any, t: float, value: Any) -> Tuple[Any, Any, Any]:
    """Track the start of the current True run; return ``(since, held, true)``.

    ``held`` is ``t - since`` where the value is True and 0.0 elsewhere; the
    first True sample of a run gives 0.0. A False or missing sample ends the
    run (``since`` becomes NaN). ``true`` is the boolean "value is True".
    """
    np = np_module()
    vv, _ = truth(value)
    since = np.where(vv, np.where(np.isnan(since), t, since), np.nan)
    with np.errstate(invalid="ignore"):
        held = np.where(vv, t - since, 0.0)
    return since, held, vv


def held_step(since: Any, t: float, value: Any, d: float, eps: float) -> Tuple[Any, Any]:
    """Track the start of the current True run; True once ``held >= d - eps``.

    ``held`` is the held time of :func:`held_time_step`. A False or missing
    sample gives False (also when ``d - eps <= 0``).
    """
    since, held, vv = held_time_step(since, t, value)
    with np_module().errstate(invalid="ignore"):
        result = vv & (held >= (d - eps))
    return since, out(result)


def truth_scalar(value: Any, what: str) -> bool:
    """True only for a definitely-True scalar; raise for an array value."""
    vv, _ = truth(value)
    if vv.ndim != 0:
        raise TypeError(f"{what} needs a scalar boolean value (got an array value)")
    return bool(vv)


# ---------------------------------------------------------------------------
# Sampling schedules
# ---------------------------------------------------------------------------


class TimestampView(Sequence):
    """Read-only view of the timestamps of a ``(timestamp, value)`` buffer.

    The length is fixed when the view is made, so later appends to the
    buffer do not change it.
    """

    __slots__ = ("_buf", "_n")

    def __init__(self, buf: Any):
        self._buf = buf
        self._n = len(buf)

    def __len__(self) -> int:
        return self._n

    def __getitem__(self, i: Any) -> Any:
        if isinstance(i, slice):
            return [self._buf[j][0] for j in range(*i.indices(self._n))]
        if i < 0:
            i += self._n
        if not 0 <= i < self._n:
            raise IndexError("timestamp index out of range")
        return self._buf[i][0]

    def __repr__(self) -> str:
        return f"TimestampView({list(self)!r})"


class EventTimes:
    """Schedule made of the event timestamps of one stream.

    Two ``EventTimes`` built on the same stream object are the same schedule.
    """

    __slots__ = ("stream",)

    def __init__(self, stream: Any):
        self.stream = stream

    def __call__(self) -> TimestampView:
        return TimestampView(self.stream.events())

    def __eq__(self, other: object) -> bool:
        return isinstance(other, EventTimes) and other.stream is self.stream

    def __hash__(self) -> int:
        return id(self.stream)

    def __repr__(self) -> str:
        return f"EventTimes({self.stream!r})"


FOLD_REDUCER_NAMES = "operator.add, max, min, numpy.add, numpy.maximum, numpy.minimum"


def fold_reducer(fn: Any) -> Optional[str]:
    """Find a Torch lowering for a binary fold callback by identity."""
    for reducer, name in ((operator.add, "add"), (max, "max"), (min, "min")):
        if fn is reducer:
            return name
    if type(fn).__name__ != "ufunc":
        return None
    np = np_module()
    for name in ("add", "maximum", "minimum"):
        if fn is getattr(np, name):
            return "numpy_" + name
    return None


class FixedTimes:
    """Schedule made of a fixed, sorted tuple of times."""

    __slots__ = ("times",)

    def __init__(self, times: Iterable[float]):
        self.times = tuple(sorted(float(t) for t in times))

    def __call__(self) -> Tuple[float, ...]:
        return self.times

    def __eq__(self, other: object) -> bool:
        return isinstance(other, FixedTimes) and other.times == self.times

    def __hash__(self) -> int:
        return hash(self.times)

    def __repr__(self) -> str:
        return f"FixedTimes({list(self.times)!r})"


class SampleTimes:
    """Schedule made of the sample times of ``Behavior.sampled``.

    ``source`` is the ``times`` object the caller passed; ``times`` is its
    float array. Two ``SampleTimes`` built on the same source object are the
    same schedule.
    """

    __slots__ = ("source", "times")

    def __init__(self, source: Any, times: Any):
        self.source = source
        self.times = times

    def __call__(self) -> Any:
        return self.times

    def __eq__(self, other: object) -> bool:
        return isinstance(other, SampleTimes) and other.source is self.source

    def __hash__(self) -> int:
        return id(self.source)

    def __repr__(self) -> str:
        return f"SampleTimes({len(self.times)} times)"


def _event_time(item: Any) -> Any:
    return item[0]


def count_at_or_before(events: Sequence, t: float) -> int:
    """Number of leading ``(timestamp, value)`` events with timestamp ``<= t``.

    ``events`` must be sorted by timestamp. Binary search: O(log n) reads.
    """
    return bisect.bisect_right(events, t, key=_event_time)


def same_schedule(a: Any, b: Any) -> bool:
    """True when two schedules are the same object (or the same stream or times)."""
    if a is b:
        return True
    kinds = (EventTimes, FixedTimes, SampleTimes)
    if isinstance(a, kinds) and isinstance(b, kinds):
        return a == b
    return False


def shared_schedule(schedules: Iterable[Any]) -> Any:
    """The schedule shared by every operand that has one, else ``None``."""
    found: Any = None
    for s in schedules:
        if s is None:
            continue
        if found is None:
            found = s
        elif not same_schedule(found, s):
            return None
    return found


# ---------------------------------------------------------------------------
# Incremental fold over time
# ---------------------------------------------------------------------------


class TimeFold:
    """Left fold over a time-sorted sequence, with an incremental cache.

    ``items()`` returns the sequence (or ``None`` when unknown), ``key(item)``
    its time, ``start()`` a fresh accumulator and ``step(acc, item, prev)``
    the next accumulator, where ``prev`` is the time of the previous item
    (``None`` for the first). ``acc_at(t)`` returns the accumulator after all
    items with time ``<= t``.

    The cache keeps the number of items consumed, the first and last consumed
    times and the accumulator. A query at a time at or after the last consumed
    time continues from the cache, so in-order sampling costs amortized O(1)
    fold steps per item. A query earlier than the last consumed time, or a
    sequence whose consumed prefix changed (shrank, or its first or last
    consumed time differs), restarts the fold from the first item.
    """

    def __init__(
        self,
        items: Callable[[], Optional[Sequence]],
        key: Callable[[Any], float],
        start: Callable[[], Any],
        step: Callable[[Any, Any, Optional[float]], Any],
        *,
        dedupe: bool,
        what: str,
    ):
        self._items = items
        self._key = key
        self._start = start
        self._step = step
        self._dedupe = dedupe
        self._what = what
        self._lock = threading.RLock()
        self._reset()
        self.steps = 0  # number of step calls made (for tests and diagnostics)

    def _reset(self) -> None:
        self._k = 0
        self._first: Optional[float] = None
        self._last: Optional[float] = None
        self._acc = self._start()

    def acc_at(self, t: float) -> Any:
        seq = self._items()
        if seq is None:
            raise ValueError(f"{self._what}: the sampling schedule returned None (unknown)")
        key = self._key
        with self._lock:
            n = len(seq)
            k = self._k
            if k and (
                k > n
                or key(seq[0]) != self._first
                or key(seq[k - 1]) != self._last
                or t < self._last  # type: ignore[operator]
            ):
                self._reset()
                k = 0
            while k < n:
                item = seq[k]
                ts = key(item)
                if ts > t:
                    break
                last = self._last
                if last is not None and ts < last:
                    raise ValueError(
                        f"{self._what}: times must be non-decreasing; got {ts!r} after {last!r}"
                    )
                if not (self._dedupe and last is not None and ts == last):
                    self._acc = self._step(self._acc, item, last)
                    self.steps += 1
                if k == 0:
                    self._first = ts
                self._last = ts
                k += 1
                self._k = k
            return self._acc


# ---------------------------------------------------------------------------
# Static metadata: dtype and shape
# ---------------------------------------------------------------------------
#
# ``dtype`` is a numpy dtype of kind bool, int, uint, float or complex, or
# ``None`` (unknown, or a value that is not numeric). ``shape`` is the shape
# of one sample (``()`` for a scalar), or ``None`` (unknown). Metadata is
# computed from the operands' metadata only; a stream is never sampled to
# find it.
#
# The rule: metadata describes what ``.at(t)`` returns (see
# :func:`value_agrees`).
#
# - An array value (a shape with one or more axes) is a numpy array whose
#   ``np.asarray(v).dtype`` is ``dtype`` and whose shape is ``shape``.
# - A scalar value (shape ``()``) is a Python number of the dtype's kind
#   (``bool``; ``int`` for int and uint; ``float``; ``complex``) that holds a
#   value of that dtype (``np.asarray(v, dtype).item() == v``), or a numpy
#   scalar of exactly ``dtype``. So a float32 series has float32 scalar
#   samples although each sample is a Python float.
# - The operators turn scalar operands into Python numbers (``py_scalar``).
#   A scalar is therefore "weak", as in numpy's NEP 50 and close to torch's
#   rule for 0-d tensors: scalar-only arithmetic is Python arithmetic
#   (``int8 + int8`` gives a Python int, reported as int64), and a scalar
#   combined with an array follows numpy's rule for a Python scalar of that
#   kind (``float64 scalar * float32 array`` is float32 under NEP 50).
#   numpy < 2 uses value-based casting there, so the result dtype can depend
#   on the scalar's value; the probes below then try the extreme values the
#   scalar's dtype allows and report ``None`` when the results differ.
# - An int result of scalar-only arithmetic is reported as int64. Python
#   ints do not wrap, so a result can leave the int64 range (only from
#   int64 or uint64 inputs); sampling it raises OverflowError instead of
#   returning it (see :func:`check_int_result`).

_KIND_ORDER = {"b": 0, "i": 1, "u": 1, "f": 2, "c": 3}
_PY_ORDER = {bool: 0, int: 1, float: 2, complex: 3}


class Meta(NamedTuple):
    """Static metadata of one operand.

    ``value`` is the value of a scalar constant as a Python number
    (``Behavior.constant(2.0)``, or a plain number lifted to one), else
    :data:`NO_VALUE`.
    """

    dtype: Any
    shape: Optional[Tuple[int, ...]]
    value: Any = NO_VALUE


def as_dtype(dtype: Any, what: str) -> Any:
    """Normalize a ``dtype=`` argument to a numpy dtype (``None`` stays ``None``)."""
    if dtype is None:
        return None
    np = np_module()
    try:
        return np.dtype(dtype)
    except TypeError as exc:
        raise TypeError(f"{what}: dtype {dtype!r} is not a numpy dtype") from exc


def named_dtype(name: str) -> Any:
    """``np.dtype(name)``, or ``None`` when numpy is not installed."""
    np = np_or_none()
    return None if np is None else np.dtype(name)


def is_weak_scalar(value: Any) -> bool:
    """True for a Python bool, int, float or complex (not a numpy scalar)."""
    return type(value) in _WEAK_TYPES


def broadcast_shape(*shapes: Optional[Tuple[int, ...]]) -> Optional[Tuple[int, ...]]:
    """``np.broadcast_shapes`` of the shapes; ``None`` if any is unknown or they do not broadcast."""
    np = np_or_none()
    if np is None or any(s is None for s in shapes):
        return None
    try:
        return tuple(np.broadcast_shapes(*shapes))
    except ValueError:
        return None


def _numeric_or_none(dtype: Any) -> Any:
    return dtype if dtype is not None and dtype.kind in _NUMERIC_KINDS else None


def scalar_candidates(m: Meta) -> Optional[list]:
    """Python numbers that cover what a scalar operand can be, for the probes.

    A constant gives its value. Otherwise: both bools, or the dtype's
    extreme values and small values (numpy < 2 casts by value, so these
    bound every result dtype). ``None`` for a dtype wider than 64-bit floats.
    """
    if m.value is not NO_VALUE:
        return [m.value]
    np = np_module()
    d = m.dtype
    kind = d.kind
    if kind == "b":
        return [False, True]
    if kind in "iu":
        info = np.iinfo(d)
        vals = [0, 1, int(info.max)]
        if info.min < 0:
            vals += [-1, int(info.min)]
        return vals
    if d.itemsize > (8 if kind == "f" else 16):
        return None
    fmax = float(np.finfo(d).max)
    if kind == "f":
        return [0.0, 1.0, fmax, -fmax]
    return [0j, complex(fmax, 0.0), complex(0.0, fmax)]


_MAX_PROBES = 4096


def _probe(fn: Callable[..., Any], metas: Sequence[Meta]) -> Any:
    """The dtype of ``fn``'s result on operands with these metas, or ``None``.

    ``fn`` is the operation as it runs at sample time (through
    :func:`binop` / :func:`unop`, so scalar operands are Python numbers).
    When every operand is a scalar, ``fn`` runs on one Python number of each
    operand's kind: the result type of Python arithmetic depends only on the
    operand types. Otherwise an array operand is an empty array of its
    dtype, a scalar operand takes each of its :func:`scalar_candidates`,
    and an operand of unknown shape takes both forms; the result dtype is
    known only when every combination that does not raise agrees.
    """
    np = np_or_none()
    if np is None or not metas:
        return None
    if any(m.dtype is None or m.dtype.kind not in _NUMERIC_KINDS for m in metas):
        return None
    if all(m.shape == () for m in metas):
        combos: Iterable[Tuple[Any, ...]] = [tuple(_PY_REP[_KIND_PY_TYPE[m.dtype.kind]] for m in metas)]
    else:
        options = []
        total = 1
        for m in metas:
            arr = [np.empty((0,), dtype=m.dtype)]
            if m.shape is not None and m.shape != ():
                opts = arr
            else:
                cands = scalar_candidates(m)
                if cands is None:
                    return None
                opts = cands if m.shape == () else cands + arr
            options.append(opts)
            total *= len(opts)
        if total > _MAX_PROBES:
            return None
        combos = itertools.product(*options)
    found: Any = NO_VALUE
    for args in combos:
        try:
            with np.errstate(all="ignore"):
                res = fn(*args)
        except Exception:
            continue  # the operation raises for these values: no sample to describe
        if res is None:
            continue
        d = _numeric_or_none(value_meta(res)[0])
        if d is None:
            return None
        if found is NO_VALUE:
            found = d
        elif not same_dtype(found, d):
            return None
    return None if found is NO_VALUE else found


_ARITH: Dict[str, Callable[..., Any]] = {
    "add": operator.add,
    "sub": operator.sub,
    "mul": operator.mul,
    "truediv": operator.truediv,
    "neg": operator.neg,
    "abs": operator.abs,
}
_COMPARE = frozenset({"lt", "le", "gt", "ge", "eq", "ne"})
_BOOL_RESULT = frozenset({"and", "or", "not", "between"})
_REDUCTIONS = frozenset({"sum", "max", "min", "mean", "norm", "all", "any"})


def reduce_meta(kind: str, m: Meta, axis: Any) -> Tuple[Any, Optional[Tuple[int, ...]]]:
    """Metadata of ``sum``, ``max``, ``min``, ``mean``, ``norm``, ``all`` or ``any``."""
    np = np_module()
    dtype, shape = m.dtype, m.shape
    out_shape: Optional[Tuple[int, ...]] = None
    size: Optional[int] = None
    if shape is not None:
        if len(shape) == 0 or axis is None:
            out_shape = ()
            size = int(math.prod(shape))
        else:
            try:
                ax = operator.index(axis)
            except TypeError:
                ax = None
            nd = len(shape)
            if ax is not None and -nd <= ax < nd:
                ax %= nd
                out_shape = tuple(shape[:ax]) + tuple(shape[ax + 1:])
                size = shape[ax]
    if kind in ("all", "any"):
        return np.dtype(bool), out_shape
    if dtype is None:
        return None, out_shape
    one = np.zeros((1,), dtype=dtype)
    try:
        with np.errstate(all="ignore"):
            if kind == "sum":
                dt = np.asarray(np.sum(one)).dtype
            elif kind == "norm":
                dt = np.asarray(np.linalg.norm(one)).dtype
            elif size == 0:  # max, min and mean of nothing are NaN
                dt = np.dtype(np.float64)
            elif kind in ("max", "min"):
                dt = dtype
            else:
                dt = np.asarray(np.mean(one)).dtype
    except Exception:
        dt = None
    if shape is None and kind in ("max", "min", "mean") and dt is not None:
        # The sample may be empty, and max, min and mean of nothing are NaN:
        # a Python float without an axis (it agrees with any float dtype),
        # else possibly a float64 array.
        if axis is None:
            dt = dt if dt.kind == "f" else None
        elif not same_dtype(dt, np.dtype(np.float64)):
            dt = None
    if kind == "norm" and dt is not None and dtype.kind == "c" and (shape is None or len(shape) == 0):
        # A scalar sample is a Python complex (complex128 in numpy), so its
        # norm is computed in float64: the norm of a complex64 scalar is not a
        # float32 value. With an unknown shape the sample may be either form.
        f64 = np.dtype(np.float64)
        if shape is not None:
            dt = f64
        elif not same_dtype(dt, f64):
            dt = None
    return _numeric_or_none(dt), out_shape


def stack_meta(metas: Sequence[Meta], shape: Optional[Tuple[int, ...]]) -> Tuple[Any, Optional[Tuple[int, ...]]]:
    """Metadata of ``Behavior.stack``: shape ``(len(items),) + item shape``."""
    np = np_module()
    n = len(metas)
    shapes = [m.shape for m in metas]
    out_shape: Optional[Tuple[int, ...]]
    if shape is not None:
        known = [s for s in shapes if s is not None]
        out_shape = None if any(s != shape for s in known) else (n,) + tuple(shape)
    elif n == 0:
        out_shape = (0,)
    elif any(s is None for s in shapes) or len(set(shapes)) != 1:
        out_shape = None
    else:
        first = shapes[0]
        assert first is not None  # the branch above takes any None shape
        out_shape = (n,) + tuple(first)
    if n == 0:
        dtype = np.dtype(np.float64)
    elif any(m.dtype is None for m in metas):
        dtype = None
    else:
        dtype = _numeric_or_none(np.result_type(*(m.dtype for m in metas)))
    return dtype, out_shape


def getitem_meta(m: Meta, key: Any) -> Tuple[Any, Optional[Tuple[int, ...]]]:
    """Metadata of ``value[key]`` for a static ``key`` (see :func:`index`).

    The result shape is numpy's, read by indexing a zero-stride view of the
    value's shape; a static boolean mask gives its exact selected count.
    """
    np = np_module()
    if m.shape is None:
        return m.dtype, None
    k = key
    if not is_basic_index(k) and isinstance(k, (list, tuple, np.ndarray)):
        try:
            k = norm(k)
        except (ValueError, TypeError):
            return None, None
        if k is None:
            return m.dtype, None
        if isinstance(k, np.ma.MaskedArray):
            if np.ma.is_masked(k):
                return m.dtype, None
            k = np.asarray(np.ma.getdata(k))
    try:
        view = np.broadcast_to(np.empty((), dtype=np.int8), m.shape)
        res = view[k]
    except Exception:
        return None, None
    res_shape = tuple(np.shape(res))
    if m.shape == () and res_shape != ():
        # A scalar sample is a Python number, which cannot be indexed, or a
        # numpy scalar of ``m.dtype``, which numpy indexes. A key that adds
        # axes (``s[None]``) therefore gives an unknown shape.
        return m.dtype, None
    return m.dtype, res_shape


def getitem_dynamic_meta(m: Meta, km: Meta) -> Tuple[Any, Optional[Tuple[int, ...]]]:
    """Metadata of ``value[key]`` for a Behavior ``key`` (its value is unknown).

    A bool key is a mask whose selected count changes over time: shape
    ``None``. An integer key of known shape picks along axis 0: shape
    ``key.shape + value.shape[1:]``.
    """
    kd = km.dtype
    if (
        kd is not None
        and kd.kind in "iu"
        and km.shape is not None
        and m.shape is not None
        and len(m.shape) >= 1
    ):
        return m.dtype, tuple(km.shape) + tuple(m.shape[1:])
    return m.dtype, None


def logic_shape(op: str, shapes: Sequence[Optional[Tuple[int, ...]]]) -> Optional[Tuple[int, ...]]:
    """Shape of ``&``, ``|``, ``~`` and ``between``.

    A wholly missing operand counts as a missing scalar, and ``missing | True``
    is the scalar True. So ``&`` and ``|`` have a known shape only when every
    operand has the same shape, and ``between`` only when the bounds broadcast
    to the value's shape (a missing value gives a missing result).
    """
    if any(s is None for s in shapes):
        return None
    if op == "not":
        return shapes[0]
    if op == "between":
        s = shapes[0]
        return s if all(broadcast_shape(s, b) == s for b in shapes[1:]) else None
    return shapes[0] if all(s == shapes[0] for s in shapes) else None


def default_meta(x: Meta, fill: Meta) -> Tuple[Any, Optional[Tuple[int, ...]]]:
    """Metadata of ``x.default(fill)``; :func:`default` applies it at sample time.

    Shape: the value's shape when it is known and the fill broadcasts to
    it (a scalar value needs a scalar fill); a wholly missing value then
    gives the fill broadcast to that shape. Dtype:

    - a scalar fill whose kind is not above the value's kind (bool, int,
      float, complex) and that :func:`holds` in the value's dtype (a constant),
      or a non-constant scalar fill of the same kind that casts safely: the
      value's dtype, and the fill is cast to it (``0`` becomes ``0.0`` for a
      float stream);
    - an array fill: numpy's promotion of the two dtypes, and the result is
      cast to it;
    - otherwise ``None`` (the fill is returned as it is).
    """
    np = np_module()
    s, fs = x.shape, fill.shape
    if s is None or fs is None:
        return None, None
    if s == ():
        if fs != ():
            return None, None  # the value or an array fill
        shape: Optional[Tuple[int, ...]] = ()
    elif broadcast_shape(s, fs) == s:
        shape = s
    else:
        return None, None
    d, f = x.dtype, fill.dtype
    if _numeric_or_none(d) is None or _numeric_or_none(f) is None:
        return None, shape
    if fs != ():
        return _numeric_or_none(np.result_type(d, f)), shape
    if fill.value is not NO_VALUE:
        v = fill.value
        ok = _PY_ORDER[type(v)] <= _KIND_ORDER[d.kind] and holds(v, d)
    else:
        ok = _KIND_ORDER[f.kind] == _KIND_ORDER[d.kind] and bool(np.can_cast(f, d, "safe"))
    return (d if ok else None), shape


def pointwise_meta(op: str, metas: Sequence[Meta], params: Mapping[str, Any]) -> Tuple[Any, Optional[Tuple[int, ...]]]:
    """Static ``(dtype, shape)`` of a pointwise operation on operands with ``metas``."""
    np = np_or_none()
    if np is None:
        return None, None
    if op in _ARITH:
        base = _ARITH[op]
        if len(metas) == 1:
            fn: Callable[..., Any] = functools.partial(unop, base)
        else:
            fn = functools.partial(binop, base)
        return _probe(fn, metas), broadcast_shape(*(m.shape for m in metas))
    if op in ("maximum", "minimum"):
        base = maximum if op == "maximum" else minimum
        return _probe(functools.partial(binop, base), metas), broadcast_shape(*(m.shape for m in metas))
    if op in _COMPARE:
        dtype = np.dtype(bool) if all(m.dtype is not None for m in metas) else None
        return dtype, broadcast_shape(*(m.shape for m in metas))
    if op in _BOOL_RESULT:
        return np.dtype(bool), logic_shape(op, [m.shape for m in metas])
    if op == "select":
        control, a, b = metas
        dtype = a.dtype if a.dtype == b.dtype else None
        if control.shape == ():
            return dtype, a.shape if a.shape == b.shape else None
        return dtype, broadcast_shape(control.shape, a.shape, b.shape)
    if op in ("is_set", "is_missing"):
        # A wholly missing value gives a scalar (False / True) whatever its shape.
        return np.dtype(bool), (() if metas[0].shape == () else None)
    if op in _REDUCTIONS:
        return reduce_meta(op, metas[0], params.get("axis"))
    if op == "clip":
        fn = functools.partial(
            clip_value, has_lo=bool(params.get("has_lo")), has_hi=bool(params.get("has_hi"))
        )
        return _probe(fn, metas), broadcast_shape(*(m.shape for m in metas))
    if op == "default":
        return default_meta(metas[0], metas[1])
    if op == "single":
        s = metas[0].shape
        return metas[0].dtype, (tuple(s[1:]) if s is not None and len(s) >= 1 else None)
    if op == "stack":
        return stack_meta(metas, params.get("shape"))
    if op == "getitem":
        if len(metas) == 2:
            return getitem_dynamic_meta(metas[0], metas[1])
        return getitem_meta(metas[0], params.get("key"))
    if op in ("margin_above", "margin_below"):
        return _probe(margin_above_value, metas), broadcast_shape(*(m.shape for m in metas))
    return None, None


# ---------------------------------------------------------------------------
# Signed margins and causal bounded window folds
# ---------------------------------------------------------------------------


def is_flag(value: Any) -> bool:
    """True if ``value`` is a boolean scalar or boolean array."""
    np = np_module()
    return isinstance(value, (bool, np.bool_)) or (
        isinstance(value, np.ndarray) and value.dtype.kind == "b"
    )


def _margin(x: Any, limit: Any, upper: bool) -> Any:
    """``limit - x`` if ``upper``, else ``x - limit``. The sign is exact for integers.

    A NumPy integer can wrap around, and a float can round it. A flag is the number 1 or 0.
    """
    np = np_module()
    values = [py_scalar(norm(v)) for v in (x, limit)]
    if any(v is None for v in values):
        return None
    kinds = [np.asarray(v).dtype.kind for v in values]
    if any(k in "biu" for k in kinds) and all(k in "biuf" for k in kinds):
        arrays = [v.dtype for v in values if isinstance(v, np.ndarray)]
        dtype = np.result_type(*arrays) if arrays else np.dtype(np.float64)
        dtype = dtype if dtype.kind == "f" else np.dtype(np.float64)
        whole = [np.ma.getdata(v) for v, k in zip(values, kinds) if k in "iu"]
        if any((np.abs(np.asarray(v, np.float64)) > 2.0 ** np.finfo(dtype).nmant).any() for v in whole):
            return _exact_margin(values, upper)
        values = [
            v if k == "f" else v.astype(dtype) if isinstance(v, np.ndarray) else float(v)
            for v, k in zip(values, kinds)
        ]
    x, limit = values
    return binop(operator.sub, limit, x) if upper else binop(operator.sub, x, limit)


def _exact_margin(values: Sequence[Any], upper: bool) -> Any:
    from fractions import Fraction

    np = np_module()

    def margin(x: Any, limit: Any) -> float:
        try:
            x, limit = Fraction(x), Fraction(limit)
        except (OverflowError, ValueError):
            x, limit = float(x), float(limit)
        return float(limit - x if upper else x - limit)

    data = [np.asarray(np.ma.getdata(v)).astype(object) for v in values]
    result = np.asarray(np.frompyfunc(margin, 2, 1)(*data)).astype(np.float64)
    mask = functools.reduce(operator.or_, (np.ma.getmaskarray(v) for v in values))
    return out(np.ma.array(result, mask=np.broadcast_to(mask, result.shape)))


def margin_above_value(x: Any, bound: Any) -> Any:
    """Signed margin ``x - bound``; missing/NaN stays missing/masked."""
    return _margin(x, bound, False)


def margin_below_value(x: Any, bound: Any) -> Any:
    """Signed margin ``bound - x``; missing/NaN stays missing/masked."""
    return _margin(x, bound, True)


# Allow for rounding each stamp and subtracting the duration. Keep the
# allowance on the scale of float64 precision, including for epoch stamps.
TIME_ROUNDING_FACTOR = 8 * math.ulp(1.0)


def time_rounding_tolerance(t: float, duration: float, width: float) -> float:
    """The allowance at one edge of a window of ``width``, at most half of it.

    A larger one could move the edge past the current sample.
    """
    allowance = TIME_ROUNDING_FACTOR * max(abs(t), abs(duration))
    return min(allowance, max(width, 0.0) / 2)


def validate_window(duration: float, eps: float) -> None:
    if not math.isfinite(duration) or duration < 0:
        raise ValueError(f"duration must be finite and >= 0 (got {duration!r})")
    if not math.isfinite(eps) or eps < 0:
        raise ValueError(f"eps must be finite and >= 0 (got {eps!r})")


class _ScalarWindowExtreme:
    """O(1)-amortized causal monotonic deque for trailing window ``[t - width, t]``."""

    __slots__ = ("kind", "dq", "last_missing_t", "flags")

    def __init__(self, kind: str):
        self.kind = kind  # "min" or "max"
        self.dq: deque[Tuple[float, float]] = deque()
        self.last_missing_t: Optional[float] = None
        self.flags: Optional[bool] = None  # not known before the first reading

    def push_and_query(self, t: float, value: Any, cutoff: float) -> Any:
        if cutoff >= t:
            self.dq.clear()
            self.last_missing_t = None
        v = py_scalar(norm(value))
        if v is None:
            self.last_missing_t = t
        else:
            if self.flags is None:
                self.flags = isinstance(v, bool)
            elif self.flags != isinstance(v, bool):
                raise TypeError("a window needs only flags or only numbers. Write m >= 0 for a margin")
            fv = float(v)
            dq = self.dq
            if self.kind == "min":
                while dq and dq[-1][1] >= fv:
                    dq.pop()
            else:
                while dq and dq[-1][1] <= fv:
                    dq.pop()
            dq.append((t, fv))

        dq = self.dq
        while dq and dq[0][0] < cutoff:
            dq.popleft()

        has_missing = self.last_missing_t is not None and self.last_missing_t >= cutoff
        if not dq:
            return None
        ext = dq[0][1]
        if not self.flags:
            return None if has_missing else ext
        truth = ext == 1.0
        decisive = not truth if self.kind == "min" else truth
        return truth if decisive or not has_missing else None


class WindowExtremeState:
    """Causal trailing-window min/max state supporting scalars and elementwise arrays."""

    __slots__ = ("kind", "scalar", "shape", "elements")

    def __init__(self, kind: str):
        self.kind = kind
        self.scalar: Optional[_ScalarWindowExtreme] = None
        self.shape: Optional[Tuple[int, ...]] = None
        self.elements: Optional[list[_ScalarWindowExtreme]] = None

    @property
    def flags(self) -> bool:
        """Whether a flag came before, which gives a missing sample its type."""
        parts = self.elements or [self.scalar]
        return any(part is not None and part.flags for part in parts)

    def step(self, t: float, value: Any, duration: float, eps: float) -> Any:
        width = duration - eps
        if width <= 0.0:
            cutoff = t
        else:
            tol = time_rounding_tolerance(t, duration, width)
            cutoff = t - width - tol
            if eps > 0.0:
                # A deliberate shortening excludes the nominal edge even
                # when eps is smaller than the clock's precision.
                cutoff = min(t, max(cutoff, t - duration + tol))
        return self.step_since(t, value, cutoff)

    def step_since(self, t: float, value: Any, cutoff: float) -> Any:
        """Reduce the closed interval from the supplied left boundary to this sample."""
        np = np_module()
        v = py_scalar(norm(value))
        if self.elements is None:
            if not isinstance(v, np.ndarray) or v.ndim == 0:
                if self.scalar is None:
                    self.scalar = _ScalarWindowExtreme(self.kind)
                return self.scalar.push_and_query(t, v, cutoff)

            self.shape = tuple(v.shape)
            self.elements = [_ScalarWindowExtreme(self.kind) for _ in range(v.size)]
            if self.scalar is not None:
                # A whole-sample gap can precede the first known array shape.
                for el in self.elements:
                    el.last_missing_t = self.scalar.last_missing_t
                    el.dq = self.scalar.dq.copy()
                    el.flags = self.scalar.flags
                self.scalar = None

        assert self.shape is not None
        dm = data_and_mask(v)
        if dm is None:
            res = [el.push_and_query(t, None, cutoff) for el in self.elements]
        else:
            data, mask = (np.broadcast_to(x, self.shape).ravel() for x in dm)
            res = [
                el.push_and_query(t, None if missing else item, cutoff)
                for el, item, missing in zip(self.elements, data, mask, strict=True)
            ]
        return _pack_window_array(res, self.shape, np)


def _pack_window_array(res: list[Any], shape: Tuple[int, ...], np: Any) -> Any:
    """Pack per-element scalar window outputs back into an ndarray / MaskedArray."""
    mask = np.asarray([r is None for r in res], dtype=bool).reshape(shape)
    if mask.all():
        return masked_all(shape, dtype=float)
    present = [r for r in res if r is not None]
    all_bool = all(isinstance(r, bool) for r in present)
    if all_bool:
        data = np.asarray([False if r is None else r for r in res], dtype=bool).reshape(shape)
    else:
        data = np.asarray([0.0 if r is None else float(r) for r in res], dtype=np.float64).reshape(shape)
    if not mask.any():
        return out(data)
    return out(np.ma.array(data, mask=mask))
