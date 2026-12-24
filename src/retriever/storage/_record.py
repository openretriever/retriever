"""Buffer rows and publish a recorded-run Arrow directory on close."""

from __future__ import annotations

import json
import math
import warnings
from collections import deque
from collections.abc import Iterator, Mapping
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, NamedTuple

from retriever._internal.optional import arrow_module, np_module
from retriever.config import _validate_recorded_run_target
from retriever.storage._arrow import ENCODING_JSON, make_metadata, write_table
from retriever.storage._core import ROWS_FILE, Storage
from retriever.storage._format import RECORDED_EVENTS_FORMAT, recorded_run_metadata


class RecordReceipt(NamedTuple):
    """The recording directory and counts of persisted rows and events."""

    path: Path
    rows: int
    events: int


def _snapshot(value: Any) -> Any:
    """Copy mutable values and express masks as None for the row converter."""
    if isinstance(value, Mapping):
        return {key: _snapshot(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_snapshot(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_snapshot(item) for item in value)
    if np_module().ma.isMaskedArray(value):
        return _snapshot(value.tolist())
    return deepcopy(value)


def _repr(value: Any) -> str:
    """``repr`` text, or the type name when ``repr`` fails."""
    try:
        return repr(value)
    except MemoryError:
        raise
    except Exception:  # for example an int above the digit limit
        return f"<{type(value).__name__}>"


def _flat_rows(rows: list[dict], time: str, notes: list[str]) -> Iterator[dict[str, Any]]:
    """Yield each row with one column name per key path.

    Note each path whose name is not its keys joined, and each empty mapping, which adds no column.
    """
    names, used, empty = {(time,): time}, {time}, set()

    def leaves(row: dict, prefix: tuple = ()) -> Iterator[tuple[tuple, Any]]:
        for key, value in row.items():
            path = (*prefix, key)
            if not isinstance(value, dict):
                yield path, value
            elif value:
                yield from leaves(value, path)
            elif path not in empty:
                empty.add(path)
                name = ".".join(key if isinstance(key, str) else _repr(key) for key in path)
                notes.append(f"the empty mapping {name!r} is not stored and reads back as missing")

    for row in rows:
        flat = {}
        for path, value in leaves(row):
            if path not in names:
                parts = [key if isinstance(key, str) else _repr(key) for key in path]
                name = ".".join(parts).encode("utf-8", "backslashreplace").decode()
                while name in used:
                    name += "_"
                if name != ".".join(parts) or not all(isinstance(key, str) for key in path):
                    notes.append(f"keys ({', '.join(map(_repr, path))}) are stored as column {name!r}")
                names[path] = name
                used.add(name)
            flat[names[path]] = value
        yield flat


def _json_column(values: list) -> tuple[Any, dict[str, str], bool]:
    """One JSON text per value, its field metadata, and whether any part became ``repr`` text."""
    has_repr = False

    def text_of(item: Any) -> str:
        nonlocal has_repr
        has_repr = True
        return _repr(item)

    def default(item: Any) -> Any:
        try:
            plain = item.tolist()
            if type(plain) is not type(item):  # a np.longdouble gives itself
                return plain
        except MemoryError:
            raise
        except Exception:  # its own ``tolist`` can raise anything
            pass
        return text_of(item)

    def key_text(key: Any) -> str:
        try:
            return json.dumps({key: 0})[1:-4]
        except (TypeError, ValueError):  # for example a tuple
            return json.dumps(text_of(key))

    def dump(value: Any) -> str:
        """JSON text of ``value``, split into its parts only where JSON refuses the whole."""
        try:
            return json.dumps(value, default=default)
        except (TypeError, ValueError):  # a dict key, or an int above the digit limit
            pass
        if isinstance(value, dict):
            return "{" + ", ".join([f"{key_text(key)}: {dump(item)}" for key, item in value.items()]) + "}"
        if isinstance(value, (list, tuple)):
            return "[" + ", ".join([dump(item) for item in value]) + "]"
        return dump(default(value))

    texts = []
    for value in values:
        try:
            text = dump(value)
        except MemoryError:
            raise
        except Exception:  # for example nested too deep
            text = json.dumps(text_of(value))
        texts.append(None if value is None else text)
    pa = arrow_module()
    return pa.array(texts, type=pa.string()), make_metadata(None, None, ENCODING_JSON), has_repr


def _is_rounded(value: Any, dtype: Any) -> bool:
    """Whether an int in ``value`` changes when it is stored as the float ``dtype``."""
    np = np_module()
    if isinstance(value, (list, tuple)):
        return any(type(item) is not float and _is_rounded(item, dtype) for item in value)
    if hasattr(value, "__array__") and not isinstance(value, np.generic):
        value = np.asarray(value)
        if value.dtype.kind == "O":
            return _is_rounded(value.tolist(), dtype)
        if value.dtype.kind not in "iu":
            return False
        exact = 2 ** (np.finfo(dtype).nmant + 1)  # every int up to here is exact
        return any(_is_rounded(item, dtype) for item in value[(value > exact) | (value < -exact)].tolist())
    if isinstance(value, (int, np.integer)):
        return int(dtype.type(value)) != int(value)
    return False


def _rounded_columns(table: Storage, schema: Any) -> Iterator[tuple[str, Any]]:
    """Each column of ``table`` with an int that ``schema`` rounds, and the float dtype there."""
    pa = arrow_module()
    for name in table.names[1:]:
        kind = schema.field(name).type
        kind = getattr(kind, "storage_type", kind)
        while hasattr(kind, "value_type"):
            kind = kind.value_type
        if pa.types.is_floating(kind):
            dtype = np_module().dtype(kind.to_pandas_dtype())
            if any(_is_rounded(value, dtype) for value in table[name].tolist()):
                yield name, dtype


def _json_fallback(table: Storage, notes: list[str]) -> Any:
    """The Arrow table, with JSON text for each column that Arrow refuses and a note for each such column."""
    pa = arrow_module()
    arrow = table.select().to_arrow()
    for name in table.names[1:]:
        try:
            part = table.select(name).to_arrow()
            field, column = part.schema.field(name), part.column(name)
        except MemoryError:
            raise
        except Exception:
            column, metadata, has_repr = _json_column(table[name].tolist())
            field = pa.field(name, column.type, metadata=metadata)
            notes.append(f"column {name!r} is stored as JSON text" + (" with repr text" if has_repr else ""))
        arrow = arrow.append_column(field, column)
    return arrow


class RowRecorder:
    """Buffer rows in memory and write Arrow on close.

    ``close()`` joins nested keys with ``.`` to name the columns. A key that is
    not a string is stored as its ``repr`` text, and a name that another path
    already has gets a trailing ``_``. A column with no common Arrow type is
    stored as JSON text. There each part that JSON cannot hold, such as ``bytes``
    or a tuple as a dict key, becomes its ``repr`` text, or its type name when
    ``repr`` fails. A dict key becomes text, so the keys ``1`` and ``"1"`` of one
    dict read back as one key. ``close()`` names these columns in a warning after
    it saves the recording. It also names each column that rounds an int because
    it holds floats too, and each empty mapping, which adds no column.

    Buffered rows and events are lost if the process crashes before ``close()``.
    Use ``keep_last_s`` to bound the time window retained in memory for long runs.
    Events attach to the most recent row and retain insertion order. The
    destination may be a new path or an empty directory.
    """

    def __init__(self, dir: str | Path, *, time: str = "time_s", keep_last_s: float | None = None,
                 compression: str | None = "zstd", metadata: Mapping[str, str] | None = None):
        if keep_last_s is not None and (not math.isfinite(keep_last_s) or keep_last_s < 0.):
            raise ValueError("RowRecorder: keep_last_s must be finite and nonnegative")
        self._path = Path(dir)
        _validate_recorded_run_target(self._path)
        self._time = time
        self._keep_last_s = keep_last_s
        self._compression = compression
        self._metadata = recorded_run_metadata(time=time, extra=metadata)
        self._rows: deque[tuple[dict, list]] = deque()
        self._receipt: RecordReceipt | None = None

    def __enter__(self) -> RowRecorder:
        self._require_open()
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()

    def _require_open(self) -> None:
        if self._receipt is not None:
            raise ValueError("RowRecorder: recording is closed")

    def append(self, row: Mapping[str, Any]) -> None:
        """Append a row with a finite, nondecreasing time."""
        self._require_open()
        if not isinstance(row, Mapping):
            raise ValueError(f"RowRecorder: expected a mapping as the row (got {type(row).__name__})")
        try:
            t = float(row[self._time])
        except KeyError as exc:
            raise ValueError(f"RowRecorder: row is missing time key {self._time!r}") from exc
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("RowRecorder: expected a finite row time") from exc
        if not math.isfinite(t) or (self._rows and t < self._rows[-1][0][self._time]):
            raise ValueError("RowRecorder: expected finite, nondecreasing row times")
        sample = _snapshot(row)
        sample[self._time] = t
        self._rows.append((sample, []))
        keep = self._keep_last_s
        if keep is not None:
            while True:
                row_t = self._rows[0][0][self._time]
                if keep == 0.:
                    expired = row_t != t
                else:
                    tol = 4 * math.ulp(max(abs(t), abs(row_t), keep))
                    elapsed = t - row_t
                    excess = (t - keep) - row_t if math.isinf(elapsed) else elapsed - keep
                    expired = excess > tol
                if not expired:
                    break
                self._rows.popleft()

    def event(self, item: Any) -> None:
        """Append an event payload to the most recently appended row."""
        self._require_open()
        if not self._rows:
            raise ValueError("RowRecorder: append a row before adding an event")
        self._rows[-1][1].append(_snapshot(item))

    def close(self) -> RecordReceipt:
        """Save the recording and return the persisted counts."""
        if self._receipt is not None:
            return self._receipt
        notes: list[str] = []
        rows, indices, times, items = [], [], [], []
        for index, (row, events) in enumerate(self._rows):
            rows.append(row)
            for item in events:
                indices.append(index)
                times.append(row[self._time])
                items.append(item)
        if rows:
            named = _flat_rows(rows, self._time, notes)
            table = Storage.from_records(named, time=self._time, metadata=self._metadata, backend="python")
        else:
            table = Storage.from_pylists([], {}, time=self._time, metadata=self._metadata, backend="python")
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".recording-", dir=self._path.parent) as tmp:
            staging = Path(tmp) / "run"
            staging.mkdir()
            try:
                arrow = table.to_arrow()
            except MemoryError:
                raise
            except Exception:
                arrow = _json_fallback(table, notes)
            notes += [f"column {name!r} rounds an int, because it is stored as {dtype}"
                      for name, dtype in _rounded_columns(table, arrow.schema)]
            write_table(staging / ROWS_FILE, arrow, self._compression)
            if items:
                metadata = recorded_run_metadata(time="time", fmt=RECORDED_EVENTS_FORMAT)
                pa = arrow_module()
                values, field_metadata, has_repr = _json_column(items)
                if has_repr:
                    notes.append("some event payloads are stored with repr text")
                schema = pa.schema([("row", pa.int64()), ("time", pa.float64())], metadata=metadata)
                sidecar = Storage.from_arrow(pa.table([indices, times], schema=schema), backend="arrow").to_arrow()
                sidecar = sidecar.append_column(pa.field("item", values.type, metadata=field_metadata), values)
                write_table(staging / "events.arrow", sidecar, self._compression)
            _validate_recorded_run_target(self._path)
            try:
                staging.rename(self._path)
            except OSError:
                _validate_recorded_run_target(self._path)
                raise
        self._rows.clear()
        self._receipt = RecordReceipt(self._path, len(rows), len(items))
        if notes:  # last, so that a warning raised as an error cannot lose the recording
            warnings.warn(f"RowRecorder: {'; '.join(notes)}", RuntimeWarning, stacklevel=2)
        return self._receipt
