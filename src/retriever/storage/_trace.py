"""Open the row and event tables of a recorded-run directory."""

from pathlib import Path
from typing import Iterable, NamedTuple

from retriever._internal.optional import arrow_module, np_module
from retriever.storage._core import ROWS_FILE, Storage
from retriever.storage._format import META_FORMAT, META_TIME, RECORDED_EVENTS_FORMAT, RECORDED_RUN_FORMAT


class ArrowTrace(NamedTuple):
    rows: Storage
    events: Storage | None


def open_arrow_trace(path: str | Path, /, *, mmap: bool = True,
                     columns: Iterable[str] | None = None) -> ArrowTrace:
    """Open rows (optionally projected) and the complete optional event sidecar.

    The declared row clock may contain ties. Event records retain file order;
    their row indices refer to the unfiltered row table. An absent sidecar
    returns None, and a present empty sidecar returns an empty Storage.
    """
    path = Path(path)
    if path.is_dir():
        path = path / ROWS_FILE
    if path.name != ROWS_FILE:
        raise ValueError(f"expected a recording directory or {ROWS_FILE}")
    rows = Storage.open(path, mmap=mmap, columns=columns, backend="arrow")
    if rows.metadata.get(META_FORMAT) != RECORDED_RUN_FORMAT:
        raise ValueError(f"{path.name}: expected {RECORDED_RUN_FORMAT}")
    if not rows.time_name or rows.metadata.get(META_TIME) != rows.time_name:
        raise ValueError(f"{path.name}: expected a declared row time column")
    # Storage.open has already checked the row clock for nulls, order and finiteness.
    pa = arrow_module()
    clock_type = rows[rows.time_name].arrow().type
    if not (pa.types.is_floating(clock_type) or pa.types.is_integer(clock_type)):
        raise ValueError(f"{path.name}: expected a numeric row time column")

    sidecar = path.with_name("events.arrow")
    if not sidecar.exists():
        return ArrowTrace(rows, None)
    events = Storage.open(sidecar, mmap=mmap, backend="arrow")
    if events.metadata.get(META_FORMAT) != RECORDED_EVENTS_FORMAT:
        raise ValueError(f"{sidecar.name}: expected {RECORDED_EVENTS_FORMAT}")
    missing = {"row", "time", "item"}.difference(events.names)
    if missing:
        raise ValueError(f"{sidecar.name}: missing columns {sorted(missing)}")
    index = events["row"].arrow()
    if not pa.types.is_integer(index.type) or index.null_count:
        raise ValueError(f"{sidecar.name}: row must contain non-null integers")
    indices = index.to_numpy()
    if len(indices) and (int(indices.min()) < 0 or int(indices.max()) >= rows.num_rows):
        raise ValueError(f"{sidecar.name}: row index out of bounds")
    stamp = events["time"].arrow()
    if stamp.null_count or not (pa.types.is_floating(stamp.type) or pa.types.is_integer(stamp.type)):
        raise ValueError(f"{sidecar.name}: time must contain finite numbers")
    if not np_module().isfinite(stamp.to_numpy()).all():
        raise ValueError(f"{sidecar.name}: time must contain finite numbers")
    return ArrowTrace(rows, events)
