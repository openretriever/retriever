"""``Storage``, ``Column`` and ``EventTable`` (private; see :mod:`retriever.storage`)."""

from __future__ import annotations

import bisect
import copy
import json
import math
import os
import sys
import tempfile
import uuid
import warnings
import weakref
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import MappingProxyType
from typing import Any, Dict, Iterable, Iterator, Literal, Mapping, NamedTuple, Optional, Sequence, Tuple, cast

from retriever._internal.optional import arrow_module, np_module, np_or_none
from retriever._internal.sample_values import merge_initial, out, sampled_meta, uniform_meta
from retriever.flow._stream_walk import walk_streams
from retriever.flow.types import Behavior, EventStream, StreamExpr, TimedBuffer

from retriever.storage import _arrow
from retriever.storage._format import META_TIME

BACKENDS = ("arrow", "numpy", "python")
BACKEND_ENV = "RETRIEVER_STORAGE_BACKEND"
ARROW_SUFFIXES = (".arrow", ".arrows", ".ipc", ".feather")
ROWS_FILE = "rows.arrow"

BackendName = Literal["arrow", "numpy", "python"]


class ColumnMeta(NamedTuple):
    """Static metadata of one sample of a column, as for ``Stream.dtype`` / ``shape``.

    ``dtype`` is a numpy dtype, or ``None`` when unknown or not numeric
    (strings, JSON values). ``shape`` is ``()`` for a scalar, a tuple for a
    fixed-shape sample, or ``None`` for variable-length or unknown samples.
    ``nullable`` is True when the column may hold nulls.
    """

    dtype: Any
    shape: Optional[Tuple[int, ...]]
    nullable: bool


def resolve_backend(backend: Optional[str], default: str) -> str:
    """Backend choice: explicit ``backend=``, then ``RETRIEVER_STORAGE_BACKEND``, then ``default``."""
    source = "backend="
    if backend is None:
        env = os.environ.get(BACKEND_ENV, "").strip()
        if env:
            backend, source = env, BACKEND_ENV
    if backend is None:
        backend = default
    if backend not in BACKENDS:
        raise ValueError(f"{source} must be one of {BACKENDS} (got {backend!r})")
    return backend


EVENTS_OP = "events"
"""``StreamExpr.op`` of an :class:`EventTable`: a leaf event stream read from a column."""


def _as_steps(key: Tuple[Any, ...]) -> Tuple[Tuple[Any, ...], ...]:
    """Normalize a single indexing tuple or tuple-of-steps into per-step index tuples."""
    if not key:
        return ()
    if isinstance(key[0], tuple):
        return cast(Tuple[Tuple[Any, ...], ...], key)
    return (key,)


def _source_params(name: str, key: Tuple[Any, ...]) -> Dict[str, Any]:
    steps = _as_steps(key)
    if not steps:
        return {"source": name}
    if len(steps) == 1:
        return {"source": name, "index": steps[0]}
    return {"source": name, "index": steps}


def sources(stream: Any) -> Tuple[str, ...]:
    """The storage sources a stream reads, in first-seen order and without repeats.

    It walks the recorded expression (``expr``) of ``stream``: its operands
    and the streams held in its parameters (``hold`` keeps its event stream
    there). Every node whose ``expr.params["source"]`` is a string adds that
    string: the column of a :meth:`Storage.behavior` or
    :meth:`Storage.events` leaf, or any other leaf that records a source the
    same way. A stream built from an opaque function (``Behavior(fn)``,
    ``map``, ``lift2``) hides its inputs; build with operators and ``apply``
    so the walk can see them.
    """
    found: Dict[str, None] = {}
    for s in walk_streams((stream,)):
        expr = getattr(s, "expr", None)
        if expr is None:
            continue
        params = expr.params if hasattr(expr.params, "get") else {}
        src = params.get("source")
        if isinstance(src, str):
            found.setdefault(src, None)
    return tuple(found)


def _has_none(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, (list, tuple)):
        return any(_has_none(v) for v in value)
    return False


def _python_to_numpy(values: Sequence[Any], meta: ColumnMeta) -> Any:
    """A list column of Python values (``None`` = missing) -> ndarray or MaskedArray.

    Fixed-shape samples are nested lists; a ``None`` row or element is
    masked (data 0 under it). Variable-length samples (``shape`` None) give
    an object array with one ndarray (MaskedArray for ``None`` items) per row.
    """
    np = np_module()
    n = len(values)
    if meta.dtype is None or meta.shape is None:
        out = np.empty(n, dtype=object)
        numeric = meta.dtype is not None
        for i, v in enumerate(values):
            out[i] = _arrow.masked_row(v) if numeric and isinstance(v, (list, tuple)) else v
        return out
    shape = tuple(meta.shape)
    if not any(_has_none(v) for v in values):
        return np.asarray(values, dtype=meta.dtype).reshape((n,) + shape)
    cells = np.empty((n,) + shape, dtype=object)
    for i, v in enumerate(values):
        if v is None:
            cells[i] = None
        elif shape:
            cells[i] = np.asarray(v, dtype=object).reshape(shape)
        else:
            cells[i] = v
    if meta.dtype == np.dtype(object):
        return cells
    mask = np.equal(cells, None)
    data = np.where(mask, 0, cells).astype(meta.dtype)
    return np.ma.array(data, mask=mask)


def _object_mask(values: Any) -> Any:
    """Combine explicit masks with missing object elements, using identity."""
    np = np_module()
    data = np.ma.getdata(values)
    missing = np.fromiter((v is None for v in data.flat), dtype=bool, count=data.size)
    return np.ma.getmaskarray(values) | missing.reshape(data.shape)


def _numpy_to_python(values: Any) -> list:
    """ndarray or MaskedArray -> Python values: nested lists, ``None`` for masked rows and elements."""
    np = np_module()
    if _arrow.is_string_tensor(values):
        values = np.ma.array(values, mask=_object_mask(values), copy=False)
    elif values.dtype == object:
        items = values.tolist()
        return [v.tolist() if isinstance(v, np.ndarray) else v for v in items]
    if np.ma.isMaskedArray(values):
        rows = values.tolist()
        mask = np.ma.getmaskarray(values)
        if mask.ndim > 1 and int(np.prod(mask.shape[1:])):  # all elements missing: a missing row
            whole = mask.all(axis=tuple(range(1, mask.ndim)))
            rows = [None if w else r for r, w in zip(rows, whole)]
        return rows
    return values.tolist()


def _readonly(values: Any) -> Any:
    """A read-only view of an ndarray or MaskedArray (data and mask); no copy."""
    np = np_module()
    if np.ma.isMaskedArray(values):
        data = np.ma.getdata(values).view()
        mask = np.ma.getmaskarray(values).view()
        data.flags.writeable = False
        mask.flags.writeable = False
        return np.ma.array(data, mask=mask, copy=False)
    if values.flags.writeable:
        values = values.view()
        values.flags.writeable = False
    return values


def _missing_as_masked(values: Any) -> Any:
    """NaN is missing (known=False): mask NaN elements of a float column (a new mask, data shared)."""
    np = np_module()
    if values.dtype.kind not in "fc":
        return values
    nan = np.isnan(np.ma.getdata(values))
    if not nan.any():
        return values
    mask = nan if not np.ma.isMaskedArray(values) else (np.ma.getmaskarray(values) | nan)
    return np.ma.array(np.ma.getdata(values), mask=mask, copy=False)


def _numpy_meta(values: Any) -> ColumnMeta:
    np = np_module()
    if _arrow.is_string_tensor(values):
        return ColumnMeta(values.dtype, values.shape[1:], bool(_object_mask(values).any()))
    if np.ma.isMaskedArray(values):
        nullable = bool(np.ma.getmaskarray(values).any())
    elif values.dtype == object:
        nullable = any(v is None for v in values)
    else:
        nullable = False
    if values.dtype.kind in "biuf":
        return ColumnMeta(values.dtype, tuple(int(n) for n in values.shape[1:]), nullable)
    return ColumnMeta(None, None, nullable)


def _python_meta(values: Sequence[Any]) -> ColumnMeta:
    nullable = any(v is None for v in values)
    np = np_or_none()
    if np is None:
        return ColumnMeta(None, None, nullable)
    dtype, shape = sampled_meta(list(values))
    if shape:
        nullable = any(_has_none(v) for v in values)
    if dtype is None and shape and nullable:
        # Fixed-shape lists with element masks can still have one numeric leaf type.
        leaves = (item for row in values if row is not None
                  for item in np.asarray(row, dtype=object).flat)
        dtype, _ = uniform_meta(leaves)
    return ColumnMeta(dtype, shape, nullable)


def _check_times(times: Any, what: str) -> None:
    """Times must be 1-D, finite and sorted (checked once, when a Storage is made)."""
    if isinstance(times, (list, tuple)):
        prev = -math.inf
        for t in times:
            if t is None or not math.isfinite(t):
                raise ValueError(f"{what}: times must be finite numbers (got {t!r})")
            if t < prev:
                raise ValueError(f"{what}: times must be sorted in non-decreasing order")
            prev = t
        return
    np = np_module()
    if np.ma.isMaskedArray(times) and np.ma.is_masked(times):
        raise ValueError(f"{what}: the time column has nulls")
    arr = np.asarray(times)
    if arr.ndim != 1:
        raise ValueError(f"{what}: times must be 1-D (got shape {arr.shape})")
    if arr.size and not bool(np.all(np.isfinite(arr))):
        raise ValueError(f"{what}: times must be finite (NaN or inf found)")
    if arr.size > 1 and not bool(np.all(arr[1:] >= arr[:-1])):
        raise ValueError(f"{what}: times must be sorted in non-decreasing order")


class _TimeTuple(Sequence):
    """The python backend's times: a read-only sequence that a weak reference can point to."""

    __slots__ = ("_items", "__weakref__")

    def __init__(self, items: Iterable[float]):
        self._items = tuple(items)

    def __len__(self) -> int:
        return len(self._items)

    def __getitem__(self, i: Any) -> Any:
        return self._items[i]

    def __iter__(self) -> Any:
        return iter(self._items)

    def __eq__(self, other: object) -> bool:
        if isinstance(other, _TimeTuple):
            return self._items == other._items
        return isinstance(other, (tuple, list)) and self._items == tuple(other)

    __hash__ = None  # type: ignore[assignment]

    def __repr__(self) -> str:
        return repr(self._items)


class Column:
    """One column of a :class:`Storage` view: a sample per row, with :class:`ColumnMeta`.

    ``numpy()`` gives an ``ndarray``, or a ``MaskedArray`` when any value is
    null. ``col[...]`` indexes the sample dims only (basic indexing): the row
    axis is implied, so ``col[..., :3]`` or ``col[:3]`` takes the first three
    entries of each sample. It is a numpy strided view; Arrow has no strides,
    so ``arrow()`` of an indexed column copies.

    A JSON-encoded column (``encoding == "json"``) holds decoded Python
    values on every backend: ``numpy()`` gives an object array of them and
    ``tolist()`` a list of them.
    """

    def __init__(self, storage: "Storage", name: str, key: Tuple[Any, ...] = ()):
        self._storage = storage
        self.name = name
        steps = _as_steps(key)
        self._key: Tuple[Tuple[Any, ...], ...] = steps
        meta = storage._meta[name]
        if steps:
            if meta.shape is None:
                raise TypeError(f"column {name!r} has no fixed sample shape to index")
            np = np_module()
            probe = np.empty((0,) + meta.shape)
            for step in steps:
                probe = probe[(slice(None),) + step]
            meta = meta._replace(shape=tuple(int(n) for n in probe.shape[1:]))
        self.meta: ColumnMeta = meta

    @property
    def dtype(self) -> Any:
        return self.meta.dtype

    @property
    def shape(self) -> Optional[Tuple[int, ...]]:
        return self.meta.shape

    @property
    def nullable(self) -> bool:
        return self.meta.nullable

    @property
    def encoding(self) -> Optional[str]:
        """``"json"`` for JSON texts, ``"string_list"`` for lists of strings, else ``None``."""
        return None if self._key else self._storage._encoding(self.name)

    def __len__(self) -> int:
        return self._storage.num_rows

    def __repr__(self) -> str:
        return (f"Column({self.name!r}, rows={len(self)}, dtype={self.dtype}, "
                f"shape={self.shape}, backend={self._storage.backend!r})")

    def __getitem__(self, key: Any) -> "Column":
        key = key if isinstance(key, tuple) else (key,)
        if not key:
            return self
        for k in key:
            if isinstance(k, bool) or not (k is Ellipsis or k is None or isinstance(k, (int, slice))):
                raise TypeError("Column[...] takes basic indices (int, slice, ..., None) over sample dims")
        return Column(self._storage, self.name, self._key + (key,))

    def numpy(self) -> Any:
        """ndarray, or MaskedArray when any value is null. Zero-copy where the backend allows."""
        values = self._storage._numpy(self.name)
        for step in self._key:
            values = values[(slice(None),) + step]
        return values

    def row_mask(self) -> Any:
        """bool ndarray over rows: True where the whole row is null."""
        return self._storage._row_mask(self.name)

    def arrow(self) -> Any:
        """This column as one ``pyarrow.Array`` (needs pyarrow)."""
        if not self._key and self._storage.backend == "arrow":
            return self._storage._arrow_slice(self.name)
        return self._encode_arrow()[0]

    def _encode_arrow(self) -> Any:
        # Row views retain fixed object shapes and encodings from their parent.
        fixed_object = self.shape is not None and self.dtype == np_module().dtype(object)
        return _arrow.numpy_to_column(self.numpy(), encoding=self.encoding, allow_string_tensor=fixed_object)

    def tolist(self) -> list:
        """Python values (a copy): scalars, nested lists for array samples, ``None`` for nulls.

        The same values on every backend; JSON-encoded columns are decoded.
        """
        st = self._storage
        if not self._key and st.backend == "python" and not (self.shape and self.dtype == object):
            return list(st._base[self.name][st._start:st._stop])
        return _numpy_to_python(self.numpy())

    def __dlpack__(self, *, stream: Any = None, max_version: Any = None, dl_device: Any = None,
                   copy: Optional[bool] = None) -> Any:
        """DLPack export; only for primitive data with no nulls (Arrow refuses nulls too).

        ``copy=True`` always exports a new array; ``copy=False`` and ``None``
        share the buffer (the data is host memory, so no copy is ever needed).
        Only the CPU device is supported. Storage arrays are read-only, and
        numpy before 2.0 refuses to export a read-only array; pass
        ``copy=True`` there.
        """
        if dl_device is not None and tuple(dl_device) != self.__dlpack_device__():
            raise BufferError(f"column {self.name!r}: storage buffers are host memory (got dl_device={dl_device})")
        target: Any = None
        if not copy and not self._key and self._storage.backend == "arrow":
            arr = self._storage._arrow_slice(self.name)
            pa = arrow_module()
            if (arr.null_count == 0 and hasattr(arr, "__dlpack__") and arr.type != pa.bool8()
                    and _arrow._is_scalar_type(arr.type)):
                target = arr
        if target is None:
            np = np_module()
            values = self.numpy()
            if np.ma.isMaskedArray(values) or values.dtype.kind not in "biuf":
                raise BufferError(f"column {self.name!r}: DLPack needs primitive data with no nulls")
            target = np.array(values, copy=True) if copy else values
        if max_version is None:
            return target.__dlpack__(stream=stream)
        try:
            return target.__dlpack__(stream=stream, max_version=max_version)
        except TypeError:
            # A producer without versioned capsules gives a legacy capsule; the
            # DLPack protocol allows that answer to a max_version request.
            return target.__dlpack__(stream=stream)

    def __dlpack_device__(self) -> Tuple[int, int]:
        return (1, 0)  # kDLCPU: storage buffers are host memory

    def behavior(self, *, initial: Any = None) -> Behavior[Any]:
        """A sampled :class:`Behavior` over this column (see :meth:`Storage.behavior`)."""
        return self._storage._behavior(self, initial)

    def events(self) -> "EventTable":
        """An :class:`EventTable` with one event per row (see :meth:`Storage.events`)."""
        return EventTable.of(self._storage, self.name, self._key)


class Storage:
    """Immutable columns that share one sorted time axis. Methods return views.

    The model follows a tensor library's storage plus views: one set of
    buffers per recording, and ``rows()``, ``between()``, ``select()`` and
    ``Column[...]`` are views into it. ``copy()`` gives owned memory.

    Backends:

    - ``"arrow"`` (needs pyarrow): Arrow arrays; IPC files, ``mmap`` and
      zero-copy sharing across processes.
    - ``"numpy"``: in-memory numpy arrays (``MaskedArray`` for nulls); ``.npz`` files.
    - ``"python"``: Python lists (``None`` for nulls); needs neither numpy nor pyarrow.

    Backend choice: explicit ``backend=``, then the ``RETRIEVER_STORAGE_BACKEND``
    environment variable, then automatic from the input type (``.arrow`` file
    or Arrow table -> arrow, ``.npz`` or numpy arrays -> numpy, lists ->
    python). Opening an Arrow file without pyarrow raises ``ImportError``
    naming the ``retriever-core[arrow]`` extra.

    The time column is named by ``time`` (schema metadata ``retriever.time``
    in a file). Times must be finite and sorted; that is checked once, when
    the root storage is made. A storage made with ``time=None`` has no time
    axis (``rows()`` and ``select()`` still work).
    """

    device: str = "cpu"  # Arrow and numpy buffers are host memory

    def __init__(self, *, backend: str, base: Dict[str, Any], meta: Dict[str, ColumnMeta],
                 time: Optional[str], length: int, metadata: Optional[Mapping[str, str]] = None,
                 start: int = 0, stop: Optional[int] = None, names: Optional[Tuple[str, ...]] = None,
                 keepalive: Any = None, check: bool = True):
        self.backend: str = backend
        self._base = base
        self._meta = meta
        self._time = time
        self._length = length
        self._start = start
        self._stop = length if stop is None else stop
        self._names = tuple(base) if names is None else names
        self.metadata: Dict[str, str] = dict(metadata or {})
        self._keepalive = keepalive
        self._cache: Dict[str, Any] = {}
        # One times object per row range, shared by the root and all its views
        # (weak values: an entry lives while a view or a Behavior holds it).
        self._times_cache: Any = weakref.WeakValueDictionary()
        self._encodings: Dict[str, Optional[str]] = {}
        self._inferred_encodings: Dict[str, Optional[str]] = {}
        self._fieldmeta: Dict[str, Dict[str, str]] = {}
        self._buffer: Any = None
        self._writeable = False  # only a numpy-backend copy() owns writeable arrays
        if time is not None and time not in base:
            raise KeyError(f"time column {time!r} is not a column")
        if check and time is not None:
            _check_times(self._time_values(time), "Storage")

    # -- construction --------------------------------------------------------

    @classmethod
    def from_numpy(cls, times: Any, columns: Mapping[str, Any], *, masks: Optional[Mapping[str, Any]] = None,
                   time: str = "time_s", metadata: Optional[Mapping[str, str]] = None,
                   backend: Optional[str] = None) -> "Storage":
        """Storage from a 1-D time array and per-column arrays with the same leading length.

        ``masks[name]`` (bool, same shape as the column) marks missing elements;
        a ``MaskedArray`` column keeps its own mask (combined by union if
        ``masks[name]`` is also given). Column arrays are not
        copied, so do not change them afterwards (``numpy()`` gives read-only
        views of them). The times are copied once (unless already a read-only
        float64 array), so a later change to the input cannot unsort them.
        The default backend is ``"numpy"``.
        """
        np = np_module()
        chosen = resolve_backend(backend, "numpy")
        if np.ma.isMaskedArray(times) and np.ma.is_masked(times):
            raise ValueError("Storage: the time column has nulls")
        t = np.asarray(times, dtype=float)
        if t.flags.writeable and isinstance(times, np.ndarray):
            t = t.copy()
        base: Dict[str, Any] = {time: t}
        n = len(t)
        for name, values in columns.items():
            if name == time:
                raise ValueError(f"column {name!r} has the time column's name")
            arr = values if np.ma.isMaskedArray(values) else np.asarray(values)
            if arr.ndim == 0 or len(arr) != n:
                raise ValueError(f"column {name!r} has {0 if arr.ndim == 0 else len(arr)} rows, times has {n}")
            if masks is not None and name in masks:
                extra = np.asarray(masks[name], dtype=bool)
                if extra.shape != arr.shape:
                    raise ValueError(
                        f"mask for column {name!r} has shape {extra.shape}, expected {arr.shape}"
                    )
                mask = (np.ma.getmaskarray(arr) | extra) if np.ma.isMaskedArray(arr) else extra
                arr = np.ma.array(np.ma.getdata(arr), mask=mask)
            base[name] = arr
        meta = {name: _numpy_meta(arr) for name, arr in base.items()}
        store = cls(backend="numpy", base=base, meta=meta, time=time, length=n, metadata=metadata)
        return store if chosen == "numpy" else store._convert(chosen)

    @classmethod
    def from_pylists(cls, times: Sequence[float], columns: Mapping[str, Sequence[Any]], *,
                     time: str = "time_s", metadata: Optional[Mapping[str, str]] = None,
                     backend: Optional[str] = None) -> "Storage":
        """Storage from Python lists (``None`` = missing). The default backend is ``"python"``."""
        chosen = resolve_backend(backend, "python")
        t = [float(x) for x in times]
        base: Dict[str, Any] = {time: t}
        for name, values in columns.items():
            if name == time:
                raise ValueError(f"column {name!r} has the time column's name")
            values = list(values)
            if len(values) != len(t):
                raise ValueError(f"column {name!r} has {len(values)} rows, times has {len(t)}")
            base[name] = values
        meta = {name: _python_meta(vals) for name, vals in base.items()}
        np = np_or_none()
        meta[time] = ColumnMeta(np.dtype(float) if np is not None else None, (), False)
        store = cls(backend="python", base=base, meta=meta, time=time, length=len(t), metadata=metadata)
        return store if chosen == "python" else store._convert(chosen)

    @classmethod
    def from_records(cls, records: Iterable[Mapping[str, Any]], *, time: str = "time_s", sep: str = ".",
                     metadata: Optional[Mapping[str, str]] = None, backend: Optional[str] = None) -> "Storage":
        """Build columns from row mappings and delegate conversion to :meth:`from_pylists`.

        Each row must be a mapping with string keys and a non-None value
        for the top-level ``time`` key. Nested mappings flatten with ``sep``.
        Lists stay as values. An empty mapping adds no column, and its
        row is masked in any columns under that key. Data columns follow
        first appearance, and missing keys contribute ``None``. Distinct paths
        that produce the same column name raise ``ValueError``.
        """
        def leaves(row: Mapping[str, Any], index: int,
                   prefix: tuple[str, ...] = ()) -> Iterator[tuple[tuple[str, ...], Any]]:
            for key, value in row.items():
                if not isinstance(key, str):
                    raise ValueError(f"Storage.from_records: record {index} must have string keys")
                if not prefix and key == time:
                    continue
                path = (*prefix, key)
                if isinstance(value, Mapping):
                    yield from leaves(value, index, path)
                else:
                    yield path, value

        times = []
        columns: dict[str, list[Any]] = {}
        paths = {time: (time,)}
        for i, row in enumerate(records):
            if not isinstance(row, Mapping):
                raise ValueError(f"Storage.from_records: record {i} must be a mapping")
            timestamp = row[time] if time in row else None
            if timestamp is None:
                raise ValueError(f"Storage.from_records: record {i} requires a non-None value for time key {time!r}")
            times.append(timestamp)
            for column in columns.values():
                column.append(None)
            for path, value in leaves(row, i):
                name = sep.join(path)
                if paths.setdefault(name, path) != path:
                    raise ValueError(f"Storage.from_records: column name collision for {name!r}")
                if name in columns:
                    columns[name][-1] = value
                else:
                    columns[name] = [None] * i + [value]
        if not times:
            raise ValueError("Storage.from_records: expected at least one record")
        return cls.from_pylists(times, columns, time=time, metadata=metadata, backend=backend)

    @classmethod
    def from_arrow(cls, table: Any, *, time: Optional[str] = None, backend: Optional[str] = None,
                   keepalive: Any = None) -> "Storage":
        """Storage from a ``pyarrow.Table`` or ``RecordBatch`` (zero-copy for single-chunk columns).

        A column made of several chunks (a table read from a file with
        several record batches) is combined into one array, which is a copy.
        ``time`` defaults to the schema metadata ``retriever.time``, then a
        column named ``time_s``, else no time axis.
        """
        pa = arrow_module()
        chosen = resolve_backend(backend, "arrow")
        if isinstance(table, pa.RecordBatch):
            table = pa.Table.from_batches([table])
        schema = table.schema
        metadata = {_arrow._text(k): _arrow._text(v) for k, v in (schema.metadata or {}).items()}
        if time is None:
            time = metadata.get(META_TIME) or ("time_s" if "time_s" in schema.names else None)
        base: Dict[str, Any] = {}
        meta: Dict[str, ColumnMeta] = {}
        encodings: Dict[str, Optional[str]] = {}
        fieldmeta: Dict[str, Dict[str, str]] = {}
        for i, f in enumerate(schema):
            col = table.column(i)
            if col.num_chunks == 1:
                arr = col.chunk(0)
            elif col.num_chunks == 0:
                arr = pa.array([], type=f.type)
            else:
                arr = col.combine_chunks()            # several record batches: one copy
            dtype, shape, encoding = _arrow.arrow_meta(f)
            base[f.name] = arr
            meta[f.name] = ColumnMeta(dtype, shape, _arrow.has_nulls(arr))
            encodings[f.name] = encoding
            fieldmeta[f.name] = _arrow.field_metadata(f)
        if time is not None:
            meta[time] = meta[time]._replace(dtype=np_module().dtype(float), shape=())
        store = cls(backend="arrow", base=base, meta=meta, time=time, length=table.num_rows,
                    metadata=metadata, keepalive=keepalive)
        store._encodings = encodings
        store._fieldmeta = fieldmeta
        return store if chosen == "arrow" else store._convert(chosen)

    @classmethod
    def open(cls, path: Any, *, mmap: bool = True, columns: Optional[Iterable[str]] = None,
             backend: Optional[str] = None, time: Optional[str] = None) -> "Storage":
        """Open an Arrow IPC file (or a recording directory's ``rows.arrow``), or a ``.npz`` file.

        With ``mmap=True`` an uncompressed Arrow file is memory-mapped and
        columns are zero-copy views of the mapping, shared with every other
        process that maps the same file. A compressed file is decompressed
        once into this process's memory. ``columns`` reads only those columns
        (plus the time column).

        Zero-copy needs a file with one record batch, which :meth:`save`
        writes. A file with several record batches is read with one copy per
        column, and a ``mmap=True`` open warns about it.
        """
        p = Path(path)
        if p.is_dir():
            p = p / ROWS_FILE
        if p.suffix == ".npz":
            return cls._open_npz(p, columns=columns, backend=backend, time=time)
        if p.suffix not in ARROW_SUFFIXES:
            raise ValueError(f"Storage.open: unknown file type {p.name!r} (expected .arrow or .npz)")
        pa = arrow_module()                           # ImportError names retriever-core[arrow]
        if mmap:
            source = pa.memory_map(str(p), "r")
            buffer = source.read_buffer()             # the whole mapping, zero-copy
        else:
            with pa.OSFile(str(p), "rb") as f:
                buffer = f.read_buffer()
        reader = pa.ipc.open_file(buffer)
        schema = reader.schema
        wanted = None
        if columns is not None:
            meta = {_arrow._text(k): _arrow._text(v) for k, v in (schema.metadata or {}).items()}
            t_name = time or meta.get(META_TIME) or ("time_s" if "time_s" in schema.names else None)
            names = list(columns)
            missing = [c for c in names if c not in schema.names]
            if missing:
                raise KeyError(f"no columns {missing} in {p.name}")
            keep = set(names) | ({t_name} if t_name else set())
            wanted = [i for i, n in enumerate(schema.names) if n in keep]
            # IPC interprets [] as "all fields". One field suffices to count the
            # rows of each batch when an untimed projection requests none.
            fields = [0] if not wanted and len(schema) else wanted
            reader = pa.ipc.open_file(buffer, options=pa.ipc.IpcReadOptions(included_fields=fields))
        if mmap and reader.num_record_batches > 1:
            warnings.warn(
                f"{p.name} has {reader.num_record_batches} record batches; each column is combined "
                "into one array, which copies it out of the mapping (save() writes one batch)",
                RuntimeWarning, stacklevel=2)
        table = reader.read_all()
        if wanted == []:
            table = table.select([])
        store = cls.from_arrow(table, time=time, backend="arrow", keepalive=buffer)
        store._buffer = buffer
        chosen = resolve_backend(backend, "arrow")
        return store if chosen == "arrow" else store._convert(chosen)

    @classmethod
    def _open_npz(cls, path: Path, *, columns: Optional[Iterable[str]], backend: Optional[str],
                  time: Optional[str]) -> "Storage":
        np = np_module()
        with np.load(path, allow_pickle=False) as stored:
            # NpzFile lookup also accepts ZIP filenames, so a logical "x.npy"
            # can resolve to the physical member for "x". Read the exact member.
            members = dict(zip(stored.files, stored.zip.namelist()))
            if len(members) != len(stored.files):
                raise ValueError("duplicate logical column name in NPZ archive")

            def read(name: str) -> Any:
                with stored.zip.open(members[name]) as stream:
                    return np.lib.format.read_array(stream, allow_pickle=False)

            info = json.loads(str(read("__retriever__"))) if "__retriever__" in stored.files else {}
            if "columns" in info:
                names = info["columns"]
                for name in names:
                    if name == "__retriever__" or name.startswith("__mask__/"):
                        raise ValueError(f"reserved NPZ column name: {name!r}")
            else:
                names = [n for n in stored.files if n != "__retriever__" and not n.startswith("__mask__/")]
            if time is None:
                time = info.get("time", "time_s" if "time_s" in names else None)
            if time is not None and time not in names:
                raise KeyError(time)

            def member_shape(name: str) -> Tuple[int, ...]:
                if name not in members:
                    raise KeyError(f"missing NPZ member for column {name!r}")
                member = stored.zip.getinfo(members[name])
                with stored.zip.open(member) as stream:
                    version = np.lib.format.read_magic(stream)
                    if version == (1, 0):
                        header = np.lib.format.read_array_header_1_0(stream)
                    elif version == (2, 0):
                        header = np.lib.format.read_array_header_2_0(stream)
                    else:
                        # NumPy has no public version-3 (UTF-8) header reader.
                        try:
                            from numpy.lib._format_impl import _read_array_header
                        except ImportError:  # NumPy before the format module split
                            from numpy.lib.format import _read_array_header
                        header = _read_array_header(stream, version)
                    shape, _, dtype = header
                    if any(dim < 0 for dim in shape):
                        raise ValueError(f"column {name!r} has a negative dimension in shape {shape}")
                    if any(dim > sys.maxsize for dim in shape):
                        raise ValueError(f"column {name!r} has a dimension exceeding sys.maxsize")
                    # Object arrays have variable-length pickle payloads. Unselected
                    # ones remain skippable; read() rejects them with allow_pickle=False.
                    if not dtype.hasobject:
                        expected = stream.tell() + math.prod(shape) * dtype.itemsize
                        if member.file_size != expected:
                            raise ValueError(f"NPZ size mismatch for {name!r}: "
                                             f"member has {member.file_size} bytes, expected {expected}")
                    return shape

            length = info.get("num_rows")
            if "num_rows" in info and (type(length) is not int or not 0 <= length <= sys.maxsize):
                raise ValueError("NPZ num_rows must be a non-negative integer at most sys.maxsize")
            for name in names:
                shape = member_shape(name)
                if not shape:
                    raise ValueError(f"column {name!r} must have a row dimension")
                if length is None:
                    length = shape[0]
                elif shape[0] != length:
                    raise ValueError(f"column {name!r} has {shape[0]} rows, expected {length}")
                mask = f"__mask__/{name}"
                if mask in members and member_shape(mask) != shape:
                    raise ValueError(f"mask for column {name!r} must have shape {shape}")
            if columns is not None:
                requested = list(columns)
                missing = [name for name in requested if name not in names]
                if missing:
                    raise KeyError(f"no columns {missing} in {path.name}")
                keep = set(requested) | {time}
                names = [n for n in names if n in keep]
            arrays = {}
            for n in names:
                arr = read(n)
                if f"__mask__/{n}" in stored.files:
                    arr = np.ma.array(arr, mask=read(f"__mask__/{n}"))
                arrays[n] = arr
            if time is None:
                meta = {name: _numpy_meta(arr) for name, arr in arrays.items()}
                store = cls(backend="numpy", base=arrays, meta=meta, time=None,
                            length=0 if length is None else length, metadata=info.get("metadata"))
                return store._convert(resolve_backend(backend, "numpy"))
        times = arrays.pop(time)
        return cls.from_numpy(times, arrays, time=time, metadata=info.get("metadata"),
                              backend=resolve_backend(backend, "numpy"))

    # -- views ---------------------------------------------------------------

    def _view(self, *, start: Optional[int] = None, stop: Optional[int] = None,
              names: Optional[Tuple[str, ...]] = None) -> "Storage":
        view = Storage.__new__(Storage)
        view.__dict__.update(self.__dict__)
        view._start = self._start if start is None else start
        view._stop = self._stop if stop is None else stop
        view._names = self._names if names is None else names
        view._cache = {}  # _times_cache stays shared with the parent
        if start is not None or stop is not None:
            view._inferred_encodings = {}
        return view

    @property
    def num_rows(self) -> int:
        return self._stop - self._start

    def __len__(self) -> int:
        return self.num_rows

    @property
    def time_name(self) -> Optional[str]:
        return self._time

    @property
    def names(self) -> Tuple[str, ...]:
        """Column names in this view (the time column included)."""
        return self._names

    @property
    def schema(self) -> Dict[str, ColumnMeta]:
        """dtype, shape and nullable of every column in this view."""
        return {name: self._meta[name] for name in self._names}

    def __contains__(self, name: object) -> bool:
        return name in self._names

    def __repr__(self) -> str:
        return f"Storage(backend={self.backend!r}, rows={self.num_rows}, columns={len(self._names)})"

    @property
    def times(self) -> Any:
        """The time column as read-only float64; the same object on every call.

        numpy and arrow backends give an ndarray (zero-copy for float64 data);
        the python backend gives a tuple. Every view over the same rows of
        one storage (``select()``, ``rows()``, ``between()``) gives the same
        object, so Behaviors made from them share one sampling schedule.
        """
        if self._time is None:
            raise ValueError("this storage has no time column")
        t = self._cache.get("__times__")
        if t is None:
            key = (self._start, self._stop)
            t = self._times_cache.get(key)
            if t is None:
                if self.backend == "python":
                    t = _TimeTuple(self._base[self._time][self._start:self._stop])
                else:
                    np = np_module()
                    t = self._numpy(self._time)
                    if np.ma.isMaskedArray(t):
                        t = np.ma.getdata(t)
                    if t.dtype != np.float64:
                        t = t.astype(np.float64)
                    t = t.view()
                    t.flags.writeable = False
                self._times_cache[key] = t
            self._cache["__times__"] = t
        return t

    def column(self, name: str) -> Column:
        if name not in self._names:
            raise KeyError(f"no column {name!r}")
        return Column(self, name)

    def __getitem__(self, name: str) -> Column:
        return self.column(name)

    def select(self, *names: str) -> "Storage":
        """A view with only these columns (and the time column). Zero-copy.

        A name given twice is kept once, at its first place.
        """
        missing = [n for n in names if n not in self._names]
        if missing:
            raise KeyError(f"no columns {missing}")
        names = tuple(dict.fromkeys(names))
        keep = ((self._time,) if self._time is not None and self._time not in names else ()) + tuple(names)
        return self._view(names=keep)

    def rows(self, start: Optional[int], stop: Optional[int]) -> "Storage":
        """A view of rows ``start:stop`` (slice rules). Zero-copy: an offset and a length."""
        i, j, _ = slice(start, stop).indices(self.num_rows)
        j = max(i, j)
        return self._view(start=self._start + i, stop=self._start + j)

    def between(self, t0: float, t1: float) -> "Storage":
        """A view of the rows with ``t0 <= time < t1``. Zero-copy."""
        times = self.times
        if self.backend == "python":
            i, j = bisect.bisect_left(times, t0), bisect.bisect_left(times, t1)
        else:
            i, j = (int(k) for k in times.searchsorted([t0, t1], side="left"))
        return self.rows(i, max(i, j))

    def copy(self, *, backend: Optional[str] = None) -> "Storage":
        """A storage that owns its memory: new buffers, independent of this one and of any file.

        On the numpy backend the copy's ``numpy()`` arrays are writeable
        (``tensor.clone()``). Arrow arrays are immutable, so an arrow-backend
        copy owns new buffers but its numpy views stay read-only; use
        ``copy(backend="numpy")`` for writeable arrays.
        """
        if backend is not None and resolve_backend(backend, backend) != self.backend:
            return self._convert(backend).copy()
        np = np_module() if self.backend != "python" else None
        base: Dict[str, Any] = {}
        for name in self._names:
            if self.backend == "arrow":
                pa = arrow_module()
                arr = self._arrow_slice(name)
                base[name] = pa.concat_arrays([arr]) if len(arr) else arr
            elif self.backend == "numpy":
                values = self._numpy(name)
                assert np is not None  # set above for every backend but "python"
                if values.dtype == object:
                    if np.ma.isMaskedArray(values):
                        base[name] = np.ma.array(
                            copy.deepcopy(np.ma.getdata(values)),
                            mask=np.array(np.ma.getmaskarray(values), copy=True),
                        )
                    else:
                        base[name] = copy.deepcopy(values)
                else:
                    base[name] = np.ma.copy(values) if np.ma.isMaskedArray(values) else np.array(values, copy=True)
            else:
                base[name] = copy.deepcopy(self._base[name][self._start:self._stop])
        out = Storage(backend=self.backend, base=base, meta=self._view_meta(), time=self._time,
                      length=self.num_rows, metadata=self.metadata, check=False)
        out._encodings = {n: self._encodings[n] for n in self._names if n in self._encodings}
        out._inferred_encodings = {}
        out._fieldmeta = {n: self._fieldmeta[n] for n in self._names if n in self._fieldmeta}
        out._writeable = self.backend == "numpy"
        return out

    def contiguous(self) -> "Storage":
        """This storage when it covers all rows of its buffers, else a :meth:`copy` of the view."""
        if self._start == 0 and self._stop == self._length:
            return self
        return self.copy()

    # -- conversion ------------------------------------------------------------

    def _view_meta(self) -> Dict[str, ColumnMeta]:
        return {n: self._meta[n] for n in self._names}

    def _convert(self, backend: str) -> "Storage":
        """This view on another backend; column metadata, encodings and field metadata carry over."""
        if backend == self.backend:
            return self
        encodings = {n: self._encodings[n] for n in self._names if n in self._encodings}
        if backend == "python":
            base = {n: self.column(n).tolist() for n in self._names}
        elif backend == "numpy":
            base = {n: self._numpy(n) for n in self._names}
        else:
            base = {}
            for name in self._names:
                base[name], field = self.column(name)._encode_arrow()
                encodings[name] = field.get(_arrow.META_ENCODING)
        out = Storage(backend=backend, base=base, meta=self._view_meta(), time=self._time,
                      length=self.num_rows, metadata=self.metadata, keepalive=self._keepalive, check=False)
        out._encodings = encodings
        out._inferred_encodings = {}
        out._fieldmeta = {n: self._fieldmeta[n] for n in self._names if n in self._fieldmeta}
        return out

    def _encoding(self, name: str) -> Optional[str]:
        if name in self._encodings:
            return self._encodings[name]
        if self.backend != "arrow":
            meta = self._meta[name]
            if (meta.dtype is None or meta.dtype == object) and not (meta.shape and meta.dtype == object):
                if not self._writeable and name in self._inferred_encodings:
                    return self._inferred_encodings[name]
                inferred = _arrow.infer_object_encoding(self._base[name][self._start:self._stop])
                if not self._writeable:
                    self._inferred_encodings[name] = inferred
                return inferred
        return None

    def _arrow_slice(self, name: str) -> Any:
        arr = self._base[name]
        if self._start == 0 and self._stop == self._length:
            return arr
        return arr.slice(self._start, self.num_rows)

    def _time_values(self, time: str) -> Any:
        if self.backend == "python":
            return self._base[time][self._start:self._stop]
        return self._numpy(time)

    def _numpy(self, name: str) -> Any:
        key = "col:" + name
        if key not in self._cache:
            meta = self._meta[name]
            if self.backend == "arrow":
                values = _arrow.column_to_numpy(self._arrow_slice(name), meta.dtype, meta.shape,
                                                self._encoding(name))
            elif self.backend == "numpy":
                values = self._base[name][self._start:self._stop]
                if not self._writeable:
                    values = _readonly(values)
            else:
                values = _python_to_numpy(self._base[name][self._start:self._stop], meta)
            self._cache[key] = values
        return self._cache[key]

    def _row_mask(self, name: str) -> Any:
        np = np_module()
        if self.backend == "arrow":
            return _arrow.row_mask(self._arrow_slice(name))
        values = self._numpy(name)
        if values.dtype == object:
            mask = _object_mask(values)
        elif np.ma.isMaskedArray(values):
            mask = np.ma.getmaskarray(values)
        else:
            return np.zeros(len(values), dtype=bool)
        if not mask.size:
            return np.zeros(len(values), dtype=bool)
        return mask.all(axis=tuple(range(1, mask.ndim))) if mask.ndim > 1 else mask.copy()

    # -- streams ----------------------------------------------------------------

    def behavior(self, name: str, *, initial: Any = None) -> Behavior[Any]:
        """A sampled :class:`Behavior` over one column: a view, not a copy.

        Its schedule is :attr:`times` (shared by every Behavior of this
        storage) and its ``dtype`` / ``shape`` come from the column metadata,
        so a column that is null in every row keeps its dtype. Nulls are
        missing values (``None`` for a scalar, masked elements for arrays).
        NaN in a float column is missing too: it is masked here, at ingest.

        Its expression records the column: ``expr.params["source"]`` is
        ``name`` (and ``expr.params["index"]`` the sample index of an
        indexed column, ``store.column(name)[..., :3].behavior()``).
        :func:`sources` lists the columns an expression built from it reads.
        """
        return self._behavior(self.column(name), initial)

    def _behavior(self, col: Column, initial: Any) -> Behavior[Any]:
        values = _missing_as_masked(col.numpy())     # NaN is missing (known=False)
        b = Behavior.sampled(self.times, values, initial=initial)
        meta = col.meta
        # Object samples carry storage dimensions for round trips, but do not
        # declare a numeric element type or sample shape on a Behavior.
        dtype, shape = (None, None) if meta.dtype == object else (meta.dtype, meta.shape)
        dtype, shape = merge_initial(dtype, shape, initial)
        expr = b.expr
        assert expr is not None  # Behavior.sampled records its StreamExpr
        params = dict(expr.params)
        params.update(_source_params(col.name, col._key))
        return replace(b, expr=expr._replace(params=MappingProxyType(params)), dtype=dtype, shape=shape)

    def events(self, name: str) -> "EventTable":
        """An :class:`EventTable` with one event ``(time, value)`` per row of one column."""
        return EventTable.of(self, name)

    # -- saving and sharing -------------------------------------------------------

    def to_arrow(self) -> Any:
        """This view as a ``pyarrow.Table`` with ``retriever.*`` field and schema metadata."""
        pa = arrow_module()
        fields, arrays = [], []
        for name in self._names:
            meta = self._meta[name]
            if self.backend == "arrow":
                arr = self._arrow_slice(name)
                fmeta = dict(self._fieldmeta.get(name, {}))
                fmeta.update(_arrow.make_metadata(meta.dtype, meta.shape, self._encoding(name)))
            else:
                arr, fmeta = self.column(name)._encode_arrow()
                fmeta = {**self._fieldmeta.get(name, {}), **fmeta}
                fmeta.update(_arrow.make_metadata(meta.dtype, meta.shape, fmeta.get(_arrow.META_ENCODING)))
            nullable = name != self._time
            fields.append(pa.field(name, arr.type, nullable=nullable, metadata=fmeta))
            arrays.append(arr)
        smeta = dict(self.metadata)
        if self._time is not None:
            smeta[META_TIME] = self._time
        if not arrays:
            # Arrow infers length from columns. A null column needs no value buffer;
            # projecting it away retains both the row count and the schema metadata.
            return pa.table({"_": pa.nulls(self.num_rows)}, metadata=smeta).select([])
        return pa.Table.from_arrays(arrays, schema=pa.schema(fields, metadata=smeta))

    def save(self, path: Any, *, compression: Optional[str] = "zstd") -> None:
        """Write an Arrow IPC file (``.arrow``; zstd by default) or a ``.npz`` file.

        Use ``compression=None`` for a file other processes memory-map with
        zero copy; compressed files are decompressed by each reader.
        """
        p = Path(path)
        if p.suffix == ".npz":
            self._save_npz(p, compressed=compression is not None)
            return
        pa = arrow_module()
        table = self.to_arrow()
        comp = None if compression in (None, "none", "uncompressed") else compression
        opts = pa.ipc.IpcWriteOptions(compression=comp)
        with pa.ipc.new_file(str(p), table.schema, options=opts) as writer:
            writer.write_table(table, max_chunksize=max(1, table.num_rows))

    def _save_npz(self, path: Path, *, compressed: bool) -> None:
        np = np_module()
        out: Dict[str, Any] = {}
        for name in self._names:
            if name in {"__retriever__", "file", "allow_pickle"} or name.startswith("__mask__/"):
                raise ValueError(f"reserved NPZ column name: {name!r}")
            values = self._numpy(name)
            if values.dtype == object:
                raise TypeError(f"column {name!r}: .npz holds numeric columns only; use .arrow")
            out[name] = np.ma.getdata(values)
            if np.ma.isMaskedArray(values):
                out[f"__mask__/{name}"] = np.ma.getmaskarray(values)
        out["__retriever__"] = np.array(json.dumps(
            dict(time=self._time, columns=list(self._names), num_rows=self.num_rows, metadata=self.metadata)))
        (np.savez_compressed if compressed else np.savez)(path, **out)

    def share(self, directory: Any = None) -> Path:
        """Write this view as an uncompressed IPC file for zero-copy sharing; return its path.

        Other processes call ``Storage.open(path)`` and map the same pages.
        The default directory is ``/dev/shm`` when it exists (RAM-backed on
        Linux), else the system temporary directory. The caller removes the
        file when every reader is done.
        """
        if directory is None:
            directory = "/dev/shm" if os.path.isdir("/dev/shm") else tempfile.gettempdir()
        path = Path(directory) / f"retriever-storage-{uuid.uuid4().hex}.arrow"
        self.save(path, compression=None)
        return path


@dataclass(frozen=True, eq=False)
class EventTable(EventStream[Any]):
    """A lazy, columnar :class:`EventStream`: one event ``(time, value)`` per row of a storage column.

    ``between(t0, t1)`` is a zero-copy view; ``events()`` builds the
    ``(t, v)`` tuples, which is a copy. ``times`` and ``values`` are the
    columns themselves.

    Every row is an event, also a row whose value is missing. Event values
    follow the same missing rule as :meth:`Storage.behavior`: a null or NaN
    scalar is ``None``, and null or NaN elements of an array are masked.

    Its ``expr`` is a leaf ``StreamExpr("events", (), {"source": column})``
    (plus ``"index"`` for an indexed column): it names the column the events
    come from and has no operands, so evaluators treat it as a data source.
    """

    storage: Any = field(default=None, compare=False, repr=False)
    column_name: str = field(default="", compare=False)
    key: Tuple[Any, ...] = field(default=(), compare=False, repr=False)

    @staticmethod
    def of(storage: Storage, name: str, key: Tuple[Any, ...] = ()) -> "EventTable":
        col = Column(storage, name, key)

        def build() -> TimedBuffer[Any]:
            times = storage.times
            if storage.backend == "python" and not key and (col.dtype is None or np_or_none() is None):
                vals = [None if isinstance(v, float) and math.isnan(v) else v for v in col.tolist()]
                return TimedBuffer(list(zip(times, vals)))
            values = _missing_as_masked(col.numpy())
            np = np_module()
            if values.dtype == object:
                vals = [out(v) if isinstance(v, np.ndarray) else v for v in values]
            else:
                vals = [out(v) for v in values]
            return TimedBuffer(list(zip(np.asarray(times).tolist(), vals)))

        expr = StreamExpr(EVENTS_OP, (), MappingProxyType(_source_params(name, key)),
                          dtype=col.dtype, shape=col.shape)
        return EventTable(build, dtype=col.dtype, shape=col.shape, expr=expr, storage=storage,
                          column_name=name, key=key)

    @property
    def times(self) -> Any:
        return self.storage.times

    @property
    def values(self) -> Any:
        return Column(self.storage, self.column_name, self.key).numpy()

    def between(self, t0: float, t1: float) -> "EventTable":
        """Events with ``t0 <= time < t1``, as a view."""
        return EventTable.of(self.storage.between(t0, t1), self.column_name, self.key)
