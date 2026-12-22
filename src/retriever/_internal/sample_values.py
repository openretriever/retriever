"""Sample values and their dtype and shape, shared by storage and streams."""

from __future__ import annotations

from typing import Any, Iterable, Optional, Tuple

from retriever._internal.optional import np_module, np_or_none


_NUMERIC_KINDS = "biufc"
_WEAK_TYPES = (bool, int, float, complex)
_KIND_PY_TYPE = {"b": bool, "i": int, "u": int, "f": float, "c": complex}
_PY_REP = {bool: True, int: 1, float: 1.0, complex: 1j}

CONVERT_ERRORS = (ArithmeticError, AttributeError, LookupError, OSError, RuntimeError, TypeError, ValueError)
"""What a value can raise when numpy, Arrow or JSON reads it. Not ``MemoryError``, which is no fault of the value."""

NO_VALUE = object()
"""Marker: the operand is not a scalar constant."""


def out(result: Any) -> Any:
    """Return the public form of a result value.

    numpy scalars and 0-d arrays become Python scalars, a masked scalar
    becomes ``None``, and a masked array with no masked element becomes a
    plain ``numpy.ndarray``.
    """
    np = np_module()
    if result is np.ma.masked:
        return None
    if isinstance(result, np.ma.MaskedArray):
        if result.ndim == 0:
            return None if bool(np.ma.getmaskarray(result)) else result.item()
        if not np.ma.is_masked(result):
            return np.asarray(np.ma.getdata(result))
        return result
    if isinstance(result, np.ndarray) and result.ndim == 0:
        return result.item()
    if isinstance(result, np.generic):
        return result.item()
    return result


def same_dtype(a: Any, b: Any) -> bool:
    """dtype equality in which ``None`` equals only ``None``.

    Needed because numpy reads ``None`` as float64: ``np.dtype("f8") == None``
    is True.
    """
    if a is None or b is None:
        return a is None and b is None
    return bool(a == b)


def value_meta(value: Any) -> Tuple[Any, Optional[Tuple[int, ...]]]:
    """``(dtype, shape)`` of a plain value; each part is ``None`` when unknown.

    - Python ``bool``, ``int``, ``float``, ``complex``: bool, int64, float64,
      complex128, shape ``()`` (an int outside the int64 range: ``None``).
    - numpy scalars and arrays (masked arrays included): their own dtype and
      shape.
    - lists and tuples: ``np.asarray(value)``. When that gives an object
      array (for example ``[1.0, None]``), the dtype is ``None`` and the
      shape is the array's shape. Indexing a list with an int or a slice
      returns its elements as they are (see :func:`index`), so the dtype is
      also ``None`` when the elements have more than one type (``[1, 2.0]``,
      ``[True, 2]``): element ``0`` of ``[1, 2.0]`` is the int ``1``, not a
      float64 value.
    - anything that is not numeric (``None``, strings, dicts, other objects,
      ragged lists, string arrays): ``(None, None)``.
    """
    np = np_or_none()
    if np is None or value is None or value is getattr(np.ma, "masked", None):
        return None, None
    t = type(value)
    if t is bool:
        return np.dtype(bool), ()
    if t is int:
        if -(2**63) <= value < 2**63:
            return np.dtype(np.int64), ()
        return None, None
    if t is float:
        return np.dtype(np.float64), ()
    if t is complex:
        return np.dtype(np.complex128), ()
    if isinstance(value, np.generic):
        return (value.dtype, ()) if value.dtype.kind in _NUMERIC_KINDS else (None, None)
    if isinstance(value, np.ndarray) and value.dtype.kind != "O":
        if value.dtype.kind in _NUMERIC_KINDS:
            return value.dtype, tuple(value.shape)
        return None, None
    if isinstance(value, (list, tuple, np.ndarray)):
        try:
            arr = np.asarray(value)
        except CONVERT_ERRORS:
            return None, None
        if arr.dtype.kind in _NUMERIC_KINDS:
            if isinstance(value, (list, tuple)):
                return _list_leaf_dtype(value, arr), tuple(arr.shape)
            return arr.dtype, tuple(arr.shape)
        if arr.dtype.kind == "O":
            return None, tuple(arr.shape)
    return None, None


def _list_leaf_dtype(value: Any, arr: Any) -> Any:
    """dtype of a numeric list or tuple whose elements may be returned as they are.

    ``arr`` is ``np.asarray(value)``. The dtype is kept only when every
    element has one type, so an element taken out of the list (an int or a
    slice key keeps element types) has the same dtype as the whole list.
    An empty list keeps ``arr.dtype``.
    """
    np = np_module()
    leaves: set = set()
    _leaf_types(value, leaves)
    if not leaves:
        return arr.dtype
    if len(leaves) != 1:
        return None
    (leaf,) = leaves
    if isinstance(leaf, np.dtype):
        return leaf if same_dtype(leaf, arr.dtype) else None
    if leaf in _PY_REP:
        rep = np.asarray(_PY_REP[leaf]).dtype
        return arr.dtype if same_dtype(arr.dtype, rep) else None
    return None


def _leaf_types(obj: Any, acc: set) -> None:
    """Collect the element types of nested lists and tuples (numpy values give their dtype)."""
    np = np_module()
    if isinstance(obj, (list, tuple)):
        for x in obj:
            _leaf_types(x, acc)
    elif isinstance(obj, (np.ndarray, np.generic)):
        acc.add(obj.dtype)
    else:
        acc.add(type(obj))


def sampled_meta(values: Any) -> Tuple[Any, Optional[Tuple[int, ...]]]:
    """Metadata of one sample of ``values`` (one row per time).

    A numeric array gives its dtype and ``shape[1:]``. The rows of a list
    are returned as they are, so a list's rows must agree: every element of
    every row has one type (``[1, 2.0]`` gives dtype ``None``), and rows
    that are ``None`` are missing samples.
    """
    np = np_or_none()
    if np is None:
        return None, None
    if isinstance(values, np.ndarray):
        if values.ndim == 0:
            return None, None
        kind = values.dtype.kind
        if kind in _NUMERIC_KINDS:
            return values.dtype, tuple(values.shape[1:])
        if kind != "O":
            return None, None
        if values.ndim >= 2:
            return None, tuple(values.shape[1:])  # rows are object arrays
        return uniform_meta(out(v) for v in values)
    if not isinstance(values, (list, tuple)):
        return None, None
    try:
        arr = np.asarray(values)
    except CONVERT_ERRORS:
        arr = None
    if arr is not None and arr.ndim >= 1 and arr.dtype.kind in _NUMERIC_KINDS:
        leaves: set = set()
        _leaf_types(values, leaves)
        row_shape = tuple(arr.shape[1:])
        if len(leaves) != 1:
            return None, row_shape
        (leaf,) = leaves
        if isinstance(leaf, np.dtype):
            return leaf, row_shape
        if leaf in _PY_REP:
            if leaf is int and arr.dtype != np.dtype(np.int64):
                return None, row_shape  # ints outside the int64 range
            return np.asarray(_PY_REP[leaf]).dtype, row_shape
        return None, row_shape
    return uniform_meta(values)


def uniform_meta(values: Iterable[Any]) -> Tuple[Any, Optional[Tuple[int, ...]]]:
    """Metadata shared by every non-missing value; a part that differs is ``None``."""
    unset = NO_VALUE
    dtype: Any = unset
    shape: Any = unset
    for v in values:
        if v is None:
            continue
        d, s = value_meta(v)
        dtype = d if dtype is unset else (dtype if same_dtype(dtype, d) else None)
        shape = s if shape is unset else (shape if shape == s else None)
    return (None if dtype is unset else dtype), (None if shape is unset else shape)


def merge_initial(
    dtype: Any, shape: Optional[Tuple[int, ...]], initial: Any
) -> Tuple[Any, Optional[Tuple[int, ...]]]:
    """Metadata of a stream whose value is ``initial`` before its first sample.

    ``initial`` is returned as it is, so each part is kept only when
    ``initial`` agrees with it (see :func:`value_agrees`): the same shape,
    and the dtype (``0.0`` agrees with float32; ``0`` does not, since it is
    a Python int). A missing ``initial`` (``None``) changes nothing.
    """
    np = np_or_none()
    if np is None or initial is None or initial is np.ma.masked:
        return dtype, shape
    if shape is not None and value_meta(initial)[1] != shape:
        shape = None
    if dtype is not None and not value_agrees(initial, dtype):
        dtype = None
    return dtype, shape


def holds(value: Any, dtype: Any) -> bool:
    """True when the Python number ``value`` converts to ``dtype`` without change."""
    np = np_module()
    if dtype.kind in "iu" and type(value) in (bool, int):
        info = np.iinfo(dtype)
        return info.min <= value <= info.max
    try:
        with np.errstate(all="ignore"):
            back = np.asarray(value, dtype=dtype).item()
    except (OverflowError, ValueError, TypeError):
        return False
    if back == value:
        return True
    def nan(v: Any) -> Any:  # NaN (or a complex with a NaN part)
        return v != v

    return isinstance(value, (float, complex)) and nan(value) and nan(back)


def value_agrees(value: Any, dtype: Any) -> bool:
    """True when a returned ``value`` agrees with ``dtype`` (the metadata rule).

    A missing value (``None`` or masked) agrees with every dtype. A Python
    number agrees when its type is the dtype's kind (``bool``; ``int`` for
    int and uint; ``float``; ``complex``) and it :func:`holds` in ``dtype``.
    Any other value agrees when ``np.asarray(value).dtype`` is ``dtype``.
    """
    np = np_module()
    if dtype is None or value is None or value is np.ma.masked:
        return True
    t = type(value)
    if t in _WEAK_TYPES:
        return _KIND_PY_TYPE.get(dtype.kind) is t and holds(value, dtype)
    return same_dtype(value_meta(value)[0], dtype)
