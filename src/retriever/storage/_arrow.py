"""Arrow <-> numpy conversion for :mod:`retriever.storage` (private).

numpy and pyarrow are imported on first use, through ``np_module()`` and
``arrow_module()``; importing this module imports neither.

Reader rules (``column_to_numpy``):

- Integer and floating columns: the numpy array is a view of the Arrow data
  buffer (zero-copy), with or without nulls. Nulls become a mask, which is a
  new array.
- ``arrow.bool8`` columns: a zero-copy view of the int8 storage as ``bool``.
  Plain Arrow ``bool`` columns are bit-packed, so they always copy.
- ``arrow.fixed_shape_tensor`` columns: a zero-copy ``(rows, *shape)`` view.
  ``to_numpy_ndarray()`` ignores validity, so the reader applies both the row
  validity and the element validity itself.
- Variable-length ``list<T>`` columns: an object array with one entry per
  row. Numeric entries are views of the child values. Strings are Python
  lists with ``None`` for null items. A null row is ``None``.
- Columns of Arrow ``null`` type (null in every row) lose their dtype in
  Arrow. The ``retriever.dtype`` and ``retriever.shape`` field metadata give
  it back: the reader returns a fully masked array of that dtype and shape.
  Without a numeric dtype and a fixed shape in the metadata, the reader
  returns an object array of ``None``, as for strings and lists.
- Fixed-shape string samples: a fixed-size list of strings with the sample shape
  in field metadata; zero-width samples use the empty encoding.
- Scalar strings and other types: an object array (``None`` for null).
- Columns with field metadata ``retriever.encoding = "json"`` hold one JSON
  text per row and decode to an object array of Python values.

The writer (``numpy_to_column``) is the inverse and records the field
metadata the reader needs.
"""

from __future__ import annotations

import json
import math
from typing import Any, Dict, Optional, Tuple

from retriever._internal.optional import arrow_module, np_module, np_or_none

META_DTYPE = "retriever.dtype"
META_SHAPE = "retriever.shape"
META_ENCODING = "retriever.encoding"

ENCODING_JSON = "json"
ENCODING_STRING_LIST = "string_list"
ENCODING_STRING_TENSOR = "string_tensor"
ENCODING_EMPTY = "empty"  # samples with a zero-size shape; Arrow has no zero-width list


# ---------------------------------------------------------------------------
# Field metadata
# ---------------------------------------------------------------------------


def _text(value: Any) -> str:
    return value.decode() if isinstance(value, bytes) else str(value)


def field_metadata(field: Any) -> Dict[str, str]:
    """The ``retriever.*`` metadata of an Arrow field, as text."""
    raw = field.metadata or {}
    return {_text(k): _text(v) for k, v in raw.items()}


def encode_shape(shape: Optional[Tuple[int, ...]]) -> str:
    return "null" if shape is None else json.dumps(list(shape))


def decode_shape(text: Optional[str]) -> Optional[Tuple[int, ...]]:
    value = None if text is None else json.loads(text)
    return None if value is None else tuple(int(n) for n in value)


def write_table(path: Any, table: Any, compression: Optional[str]) -> None:
    """Write an Arrow IPC file with one record batch, or with several when a column has several chunks."""
    pa = arrow_module()
    comp = None if compression in (None, "none", "uncompressed") else compression
    opts = pa.ipc.IpcWriteOptions(compression=comp)
    with pa.ipc.new_file(str(path), table.schema, options=opts) as writer:
        writer.write_table(table, max_chunksize=max(1, table.num_rows))


def make_metadata(dtype: Any, shape: Optional[Tuple[int, ...]], encoding: Optional[str] = None) -> Dict[str, str]:
    meta = {META_SHAPE: encode_shape(shape)}
    if dtype is not None:
        meta[META_DTYPE] = np_module().dtype(dtype).name
    if encoding is not None:
        meta[META_ENCODING] = encoding
    return meta


def arrow_meta(field: Any) -> Tuple[Any, Optional[Tuple[int, ...]], Optional[str]]:
    """``(dtype, shape, encoding)`` of one sample of an Arrow field.

    Field metadata wins; a part that it does not give comes from the Arrow type.
    """
    np = np_module()
    pa = arrow_module()
    meta = field_metadata(field)
    encoding = meta.get(META_ENCODING)
    shape = decode_shape(meta.get(META_SHAPE))
    if encoding == ENCODING_STRING_TENSOR and shape is None:
        raise ValueError(f"column {field.name!r}: string_tensor requires a sample shape")
    dtype = np.dtype(meta[META_DTYPE]) if META_DTYPE in meta else None
    typ = field.type
    if encoding is None and (pa.types.is_list(typ) or pa.types.is_large_list(typ)):
        if pa.types.is_string(typ.value_type) or pa.types.is_large_string(typ.value_type):
            encoding = ENCODING_STRING_LIST
    if dtype is None:
        dtype = _type_dtype(typ)
    if shape is None:
        if isinstance(typ, pa.FixedShapeTensorType):
            shape = tuple(int(n) for n in typ.shape)
        elif _is_scalar_type(typ) and dtype is not None:
            shape = ()
    return dtype, shape, encoding


def _type_dtype(typ: Any) -> Any:
    np = np_module()
    pa = arrow_module()
    if isinstance(typ, pa.FixedShapeTensorType):
        return _type_dtype(typ.value_type)
    if typ == pa.bool8() or pa.types.is_boolean(typ):
        return np.dtype(bool)
    if pa.types.is_integer(typ):
        kind = "u" if pa.types.is_unsigned_integer(typ) else "i"
        return np.dtype(f"{kind}{typ.bit_width // 8}")
    if pa.types.is_floating(typ):
        return np.dtype(f"f{typ.bit_width // 8}")
    if pa.types.is_list(typ) or pa.types.is_large_list(typ):
        return _type_dtype(typ.value_type)
    return None


def _is_scalar_type(typ: Any) -> bool:
    pa = arrow_module()
    return bool(
        typ == pa.bool8()
        or pa.types.is_boolean(typ)
        or pa.types.is_integer(typ)
        or pa.types.is_floating(typ)
    )


# ---------------------------------------------------------------------------
# Reader
# ---------------------------------------------------------------------------


def _primitive_view(arr: Any, dtype: Any) -> Any:
    """Zero-copy numpy view of a primitive array's data buffer (nulls ignored)."""
    np = np_module()
    buf = arr.buffers()[1]
    n = arr.offset + len(arr)
    if buf is None or n == 0:
        return np.zeros(0, dtype=dtype)
    return np.frombuffer(buf, dtype=dtype, count=n)[arr.offset:]


def _readonly(data: Any) -> Any:
    data.flags.writeable = False
    return data


def _null_mask(arr: Any) -> Any:
    """Bool mask of the null slots of an array (a new array), or ``None`` if none."""
    if not arr.null_count:
        return None
    return arr.is_null().to_numpy(zero_copy_only=False)


def row_mask(arr: Any) -> Any:
    """Bool mask over rows, True where the whole row is null (a new array)."""
    np = np_module()
    pa = arrow_module()
    if isinstance(arr.type, pa.BaseExtensionType):
        arr = arr.storage
    if pa.types.is_null(arr.type):
        return np.ones(len(arr), dtype=bool)
    mask = _null_mask(arr)
    return np.zeros(len(arr), dtype=bool) if mask is None else mask


def has_nulls(arr: Any) -> bool:
    """True when an array holds any null: a null row, or a null element of a tensor or list."""
    pa = arrow_module()
    if pa.types.is_null(arr.type):
        return len(arr) > 0
    if arr.null_count:
        return True
    if isinstance(arr.type, pa.BaseExtensionType):
        return has_nulls(arr.storage)
    if pa.types.is_fixed_size_list(arr.type):
        size = arr.type.list_size
        return has_nulls(arr.values.slice(arr.offset * size, len(arr) * size))
    if pa.types.is_list(arr.type) or pa.types.is_large_list(arr.type):
        return has_nulls(arr.flatten())
    return False


def _masked(data: Any, mask: Any) -> Any:
    np = np_module()
    return data if mask is None else np.ma.array(data, mask=mask)


def column_to_numpy(
    arr: Any,
    dtype: Any = None,
    shape: Optional[Tuple[int, ...]] = None,
    encoding: Optional[str] = None,
) -> Any:
    """Arrow array -> ``ndarray``, or ``MaskedArray`` when any value is null.

    ``dtype``, ``shape`` and ``encoding`` are the column's metadata (see
    :func:`arrow_meta`); they matter for null-typed, bool-tensor, empty and
    JSON columns. Data is zero-copy for integer, floating, ``bool8`` and
    tensor columns; masks are new arrays. Zero-copy results are read-only.
    """
    np = np_module()
    pa = arrow_module()
    n = len(arr)
    typ = arr.type

    if pa.types.is_null(typ):  # null in every row: dtype comes from metadata
        if dtype is None or shape is None or np.dtype(dtype).kind not in "biuf":
            return np.full(n, None, dtype=object)
        full = (n,) + tuple(shape)
        return np.ma.array(np.zeros(full, dtype=dtype), mask=np.ones(full, dtype=bool))

    if encoding == ENCODING_STRING_TENSOR:
        size = typ.list_size
        child = arr.values.slice(arr.offset * size, n * size)
        data = child.to_numpy(zero_copy_only=False).reshape((n,) + tuple(shape))
        rows = _null_mask(arr)
        if rows is not None:
            data = data.copy()
            data[rows] = None
        return data

    if encoding == ENCODING_EMPTY:
        full = (n,) + tuple(shape or ())
        return _masked(np.zeros(full, dtype=dtype), _broadcast_rows(_null_mask(arr), full))

    if encoding == ENCODING_JSON:
        out = np.empty(n, dtype=object)
        for i, text in enumerate(arr.to_pylist()):
            out[i] = None if text is None else json.loads(text)
        return out

    if isinstance(typ, pa.FixedShapeTensorType):
        return _tensor_to_numpy(arr, dtype)

    if typ == pa.bool8():
        storage = arr.storage
        data = _readonly(_primitive_view(storage, np.int8).view(bool))
        return _masked(data, _null_mask(storage))

    if pa.types.is_boolean(typ):  # bit-packed: always a copy
        data = arr.fill_null(False).to_numpy(zero_copy_only=False)
        return _masked(data, _null_mask(arr))

    if pa.types.is_integer(typ) or pa.types.is_floating(typ):
        data = _readonly(_primitive_view(arr, _type_dtype(typ)))
        return _masked(data, _null_mask(arr))

    if pa.types.is_list(typ) or pa.types.is_large_list(typ):
        return _list_to_numpy(arr)

    return arr.to_numpy(zero_copy_only=False)


def _broadcast_rows(rows: Any, full: Tuple[int, ...]) -> Any:
    np = np_module()
    if rows is None:
        return None
    rows = rows.reshape((-1,) + (1,) * (len(full) - 1))
    return np.broadcast_to(rows, full)


def _tensor_to_numpy(arr: Any, dtype: Any) -> Any:
    np = np_module()
    storage = arr.storage                         # FixedSizeListArray
    size = storage.type.list_size
    shape = tuple(int(n) for n in arr.type.shape)
    child = storage.values.slice(storage.offset * size, len(arr) * size)  # .values ignores the slice
    value_dtype = _type_dtype(child.type)
    if value_dtype is None:
        raise TypeError(f"unsupported tensor value type {child.type}")
    data = _primitive_view(child, value_dtype).reshape((len(arr),) + shape)
    if dtype is not None and np.dtype(dtype) == np.dtype(bool) and data.dtype == np.int8:
        data = data.view(bool)                    # bool samples are stored as int8
    data = _readonly(data)
    mask = None
    elem = _null_mask(child)
    if elem is not None:
        mask = elem.reshape(data.shape)
    rows = _broadcast_rows(_null_mask(storage), data.shape)
    if rows is not None:
        mask = rows.copy() if mask is None else (mask | rows)
    return _masked(data, mask)


def _list_to_numpy(arr: Any) -> Any:
    """Variable-length lists -> object array of per-row values."""
    np = np_module()
    pa = arrow_module()
    out = np.empty(len(arr), dtype=object)
    item_type = arr.type.value_type
    if pa.types.is_string(item_type) or pa.types.is_large_string(item_type):
        out[:] = arr.to_pylist()
        return out
    values = column_to_numpy(arr.values)          # the whole child; offsets are absolute
    offsets = arr.offsets.to_numpy(zero_copy_only=False)
    nulls = _null_mask(arr)
    masked = np.ma.isMaskedArray(values)
    for i in range(len(arr)):
        if nulls is not None and nulls[i]:
            out[i] = None
            continue
        item = values[offsets[i]:offsets[i + 1]]
        if masked and not np.ma.is_masked(item):
            item = np.ma.getdata(item)
        out[i] = item
    return out


# ---------------------------------------------------------------------------
# Writer
# ---------------------------------------------------------------------------


def _json_default(value: Any) -> Any:
    np = np_module()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"{type(value).__name__} is not JSON serializable")


def _any(mask: Any) -> Any:
    return mask if mask is not None and mask.any() else None


def is_string_tensor(values: Any, rows_null: Any = None) -> bool:
    """Whether a multidimensional object array contains only strings and missing cells."""
    if values.dtype != object or values.ndim < 2:
        return False
    np = np_module()
    data = np.ma.getdata(values)
    if rows_null is not None:
        data = data[~rows_null]
        values = values[~rows_null]
    if np.ma.isMaskedArray(values):
        data = data[~np.ma.getmaskarray(values)]
    return all(value is None or isinstance(value, str) for value in data.flat)


def numpy_to_column(
    values: Any,
    *,
    rows_null: Any = None,
    encoding: Optional[str] = None,
    allow_string_tensor: bool = True,
) -> Tuple[Any, Dict[str, str]]:
    """numpy array (or ``MaskedArray``) -> ``(pyarrow.Array, field metadata)``.

    The leading axis is rows. A 1-D numeric or bool array becomes a primitive
    or ``bool8`` column; an N-D array becomes ``arrow.fixed_shape_tensor``
    (bool samples are stored as int8 and read back as bool). Masked elements
    become nulls. ``rows_null`` (optional bool per row) marks whole rows as
    null; without it, a row whose elements are all masked is a null row.

    Multidimensional object-string arrays keep their sample shape in field metadata.
    For one-dimensional object arrays, all ``str`` (or ``None``) gives a string column.
    Numbers of different types give a primitive column of their common dtype when it holds every value exactly.
    Numeric sequences and lists of strings give variable-length ``list<T>`` columns.
    The ``"string_list"`` encoding preserves the list type when no string items are present.
    ``encoding="json"`` stores one JSON text per row for any other values.
    Contiguous primitive input is not copied.
    """
    np = np_module()
    pa = arrow_module()
    is_masked = np.ma.isMaskedArray(values)
    values = np.ma.asarray(values) if is_masked else np.asarray(values)
    data = np.ma.getdata(values)
    mask = np.ma.getmaskarray(values) if is_masked else None
    if data.ndim == 0:
        raise ValueError("a column needs a leading row axis")
    n = len(data)
    if rows_null is not None:
        rows_null = np.asarray(rows_null, dtype=bool)
        if rows_null.shape != (n,):
            raise ValueError(f"rows_null has shape {rows_null.shape}, expected ({n},)")

    fixed_strings = allow_string_tensor and encoding not in (ENCODING_JSON, ENCODING_STRING_LIST)
    if fixed_strings and is_string_tensor(values, rows_null):
        shape = data.shape[1:]
        width = math.prod(shape)
        if not width:
            return pa.array(np.zeros(n, dtype=np.int8), mask=_any(rows_null)), make_metadata(data.dtype, shape, ENCODING_EMPTY)
        items = data.ravel().tolist()
        flat_mask = None if mask is None else mask.ravel()
        for i in range(len(items)):
            if (flat_mask is not None and flat_mask[i]) or (rows_null is not None and rows_null[i // width]):
                items[i] = None
        child = pa.array(items, type=pa.string())
        if rows_null is None and child.null_count:
            rows_null = _null_mask(child).reshape(n, width).all(axis=1)
        arr = pa.FixedSizeListArray.from_arrays(
            child, width, mask=None if _any(rows_null) is None else pa.array(rows_null)
        )
        return arr, make_metadata(data.dtype, shape, ENCODING_STRING_TENSOR)

    if encoding in (ENCODING_JSON, ENCODING_STRING_LIST) or data.dtype.kind in "OUS":
        return _object_to_column(data, mask, rows_null, encoding)
    if data.dtype.kind not in "biuf":
        raise TypeError(f"unsupported column dtype {data.dtype}")

    shape = tuple(int(k) for k in data.shape[1:])
    if data.ndim == 1:
        nulls = mask if rows_null is None else (rows_null if mask is None else (mask | rows_null))
        nulls = _any(nulls)
        if data.dtype == bool:
            storage = pa.array(data.view(np.int8), mask=nulls)
            arr = pa.ExtensionArray.from_storage(pa.bool8(), storage)
        else:
            arr = pa.array(data, mask=nulls)
        return arr, make_metadata(data.dtype, ())

    size = int(np.prod(shape))
    flat_mask = None if mask is None else mask.reshape(n, size)
    if rows_null is None and flat_mask is not None and size:
        rows_null = flat_mask.all(axis=1)
    if size == 0:
        storage = pa.array(np.zeros(n, dtype=np.int8), mask=_any(rows_null))
        return storage, make_metadata(data.dtype, shape, ENCODING_EMPTY)
    data = np.ascontiguousarray(data)             # copies only if strided
    flat = data.reshape(-1)
    if data.dtype == bool:
        flat = flat.view(np.int8)
    child = pa.array(flat, mask=None if flat_mask is None else _any(flat_mask.reshape(-1)))
    fsl = pa.FixedSizeListArray.from_arrays(
        child, size, mask=None if _any(rows_null) is None else pa.array(rows_null)
    )
    arr = pa.ExtensionArray.from_storage(pa.fixed_shape_tensor(child.type, list(shape)), fsl)
    return arr, make_metadata(data.dtype, shape)


def _is_string_list_rows(present: list, np: Any) -> Tuple[bool, set]:
    string_rows = all(
        isinstance(v, (list, tuple))
        or (np is not None and isinstance(v, np.ndarray) and v.ndim == 1 and (v.dtype.kind in "OU" or not v.size))
        for v in present
    )
    if not string_rows:
        return False, set()
    norm_present = [v.tolist() if np is not None and isinstance(v, np.ndarray) else v for v in present]
    string_items = {isinstance(item, str) for row in norm_present for item in row if item is not None}
    return True, string_items


def infer_object_encoding(values: Any) -> Optional[str]:
    """Infer ``ENCODING_STRING_LIST`` for a full 1-D object/list column when it has string items."""
    np = np_or_none()
    if np is not None and isinstance(values, np.ndarray):
        if values.ndim != 1:
            return None
        if np.ma.isMaskedArray(values):
            mask = np.ma.getmaskarray(values)
            data = np.ma.getdata(values)
            present = [data[i] for i in range(len(data)) if not mask[i] and data[i] is not None]
        else:
            present = [v for v in values if v is not None]
    else:
        present = [v for v in values if v is not None]
    string_rows, string_items = _is_string_list_rows(present, np)
    return ENCODING_STRING_LIST if string_rows and string_items == {True} else None


def _object_to_column(data: Any, mask: Any, rows_null: Any, encoding: Optional[str]) -> Tuple[Any, Dict[str, str]]:
    np = np_module()
    pa = arrow_module()
    if data.ndim != 1:
        raise TypeError("object columns must be 1-D (one Python value per row)")
    items = list(data)
    for i in range(len(items)):
        if (mask is not None and mask[i]) or (rows_null is not None and rows_null[i]):
            items[i] = None
    if encoding == ENCODING_JSON:
        texts = [None if v is None else json.dumps(v, default=_json_default) for v in items]
        return pa.array(texts, type=pa.string()), make_metadata(None, None, ENCODING_JSON)
    present = [v for v in items if v is not None]
    string_rows, string_items = _is_string_list_rows(present, np)
    if string_rows and (string_items == {True} or (encoding == ENCODING_STRING_LIST and not string_items)):
        rows = [v.tolist() if isinstance(v, np.ndarray) else v for v in items]
        return pa.array(rows, type=pa.list_(pa.string())), make_metadata(None, None, ENCODING_STRING_LIST)
    if encoding == ENCODING_STRING_LIST:
        raise TypeError("string_list column values must be 1-D sequences of strings or None")
    if all(isinstance(v, str) for v in present):
        return pa.array(items, type=pa.string()), make_metadata(None, None)
    if all(isinstance(v, (list, tuple, np.ndarray)) for v in present):
        rows = [None if v is None else masked_row(v) for v in items]
        kinds = {r.dtype.kind for r in rows if r is not None}
        if kinds and kinds <= set("biuf") and all(r.ndim == 1 for r in rows if r is not None):
            item_dtype = np.result_type(*[r.dtype for r in rows if r is not None])
            return _list_column(rows, item_dtype), make_metadata(item_dtype, None)
    if present and all(isinstance(v, (int, float, np.number, np.bool_)) for v in present):
        # Numbers whose type changed between rows: use the common dtype if it holds every value exactly.
        common = np.asarray(present)
        exact = [v.item() if isinstance(v, np.generic) else v for v in present]
        if common.dtype.kind in "biuf" and all(a == b or b != b for a, b in zip(common.tolist(), exact, strict=True)):
            missing = np.array([v is None for v in items])
            column = np.zeros(len(items), dtype=common.dtype)
            column[~missing] = common
            return numpy_to_column(np.ma.array(column, mask=missing))
    raise TypeError(
        "object column values must all be strings, numbers with an exact common dtype, "
        "1-D numeric sequences, or lists of strings; "
        "pass encoding='json' to store other Python values as JSON text"
    )


def masked_row(value: Any) -> Any:
    """One list sample -> ndarray, or MaskedArray when it has missing items.

    ``None`` items of a Python list (and masked items of a MaskedArray) are
    missing; the data under them is 0.
    """
    np = np_module()
    if np.ma.isMaskedArray(value):
        return value if np.ma.is_masked(value) else np.ma.getdata(value)
    if isinstance(value, np.ndarray):
        return value
    items = list(value)
    if not any(v is None for v in items):
        return np.asarray(items)
    present = [v for v in items if v is not None]
    dtype = np.asarray(present).dtype if present else np.dtype(float)
    data = np.asarray([0 if v is None else v for v in items], dtype=dtype)
    return np.ma.array(data, mask=[v is None for v in items])


def _list_column(rows: Any, item_dtype: Any) -> Any:
    """``list<T>`` array from per-row 1-D arrays (``None`` = null row); masked items become nulls."""
    np = np_module()
    pa = arrow_module()
    lengths = [0 if r is None else len(r) for r in rows]
    offsets = np.zeros(len(rows) + 1, dtype=np.int32)
    np.cumsum(lengths, out=offsets[1:])
    present = [r for r in rows if r is not None]
    if present:
        data = np.concatenate([np.ma.getdata(r).astype(item_dtype, copy=False) for r in present])
        item_mask = np.concatenate([np.ma.getmaskarray(r) for r in present])
    else:
        data, item_mask = np.zeros(0, dtype=item_dtype), np.zeros(0, dtype=bool)
    if item_dtype == np.dtype(bool):
        child = pa.array(data, type=pa.bool_(), mask=_any(item_mask))
    else:
        child = pa.array(data, mask=_any(item_mask))
    row_null = np.asarray([r is None for r in rows], dtype=bool)
    return pa.ListArray.from_arrays(pa.array(offsets), child,
                                    mask=pa.array(row_null) if row_null.any() else None)


def null_column(n: int, dtype: Any = None, shape: Optional[Tuple[int, ...]] = ()) -> Tuple[Any, Dict[str, str]]:
    """An Arrow ``null`` column of ``n`` rows that keeps ``dtype`` and ``shape`` in metadata."""
    pa = arrow_module()
    return pa.nulls(n), make_metadata(dtype, shape)
