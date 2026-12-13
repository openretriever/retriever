"""Buffer rows and publish a recorded-run Arrow directory on close."""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Mapping
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, NamedTuple

from retriever._internal.optional import arrow_module, np_module
from retriever.config import _validate_recorded_run_target
from retriever.storage._arrow import numpy_to_column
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


class RowRecorder:
    """Buffer rows in memory and write Arrow on close.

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
        rows, indices, times, items = [], [], [], []
        for index, (row, events) in enumerate(self._rows):
            rows.append(row)
            for item in events:
                indices.append(index)
                times.append(row[self._time])
                items.append(item)
        if rows:
            table = Storage.from_records(rows, time=self._time, metadata=self._metadata, backend="python")
        else:
            table = Storage.from_pylists([], {}, time=self._time, metadata=self._metadata, backend="python")
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".recording-", dir=self._path.parent) as tmp:
            staging = Path(tmp) / "run"
            staging.mkdir()
            table.save(staging / ROWS_FILE, compression=self._compression)
            if items:
                metadata = recorded_run_metadata(time="time", fmt=RECORDED_EVENTS_FORMAT)
                pa, np = arrow_module(), np_module()
                payloads = np.empty(len(items), dtype=object)
                payloads[:] = items
                values, field_metadata = numpy_to_column(payloads, encoding="json")
                schema = pa.schema([pa.field("row", pa.int64()), pa.field("time", pa.float64()),
                                    pa.field("item", values.type, metadata=field_metadata)], metadata=metadata)
                events = pa.Table.from_arrays([indices, times, values], schema=schema)
                sidecar = Storage.from_arrow(events, backend="arrow")
                sidecar.save(staging / "events.arrow", compression=self._compression)
            _validate_recorded_run_target(self._path)
            try:
                staging.rename(self._path)
            except OSError:
                _validate_recorded_run_target(self._path)
                raise
        self._rows.clear()
        self._receipt = RecordReceipt(self._path, len(rows), len(items))
        return self._receipt
