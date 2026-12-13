"""Shared columnar storage for time series: one buffer set, many views.

``Storage`` holds immutable columns that share one sorted time axis, in the
style of a tensor library's storage plus views::

    from retriever.storage import Storage, sources

    store = Storage.open("recording/rows.arrow")      # memory-mapped when uncompressed
    window = store.between(10.0, 20.0).select("speed", "gripper.closed")
    speed = window.behavior("speed")                  # Behavior view, dtype/shape from metadata
    store.column("pose")[..., :3].numpy()             # strided view; the row axis is implied
    sources(speed > 1.0)                              # ("speed",): the columns an expression reads

Importing this module imports neither numpy nor pyarrow. The ``"arrow"``
backend needs the ``retriever-core[arrow]`` extra (``pip install
'retriever-core[arrow]'``); the ``"numpy"`` backend needs numpy; the
``"python"`` backend needs neither.

See ``retriever.storage._format`` for the recorded-run file layout.
"""

from retriever._internal.optional import ARROW_INSTALL_HINT, arrow_module, np_module
from retriever.storage._core import (
    BACKEND_ENV,
    BACKENDS,
    Column,
    ColumnMeta,
    EventTable,
    Storage,
    resolve_backend,
    sources,
)
from retriever.storage._format import (
    META_FORMAT,
    META_TIME,
    RECORDED_EVENTS_FORMAT,
    RECORDED_RUN_FORMAT,
    recorded_run_metadata,
)


from retriever.storage._record import RecordReceipt, RowRecorder
from retriever.storage._trace import ArrowTrace, open_arrow_trace


def column_to_numpy(arr, dtype=None, shape=None, encoding=None):
    """Arrow array -> ndarray, or MaskedArray when any value is null (see ``_arrow``)."""
    from retriever.storage._arrow import column_to_numpy as impl

    return impl(arr, dtype, shape, encoding)


def numpy_to_column(values, *, rows_null=None, encoding=None):
    """numpy array -> ``(pyarrow.Array, field metadata)`` (see ``_arrow``)."""
    from retriever.storage._arrow import numpy_to_column as impl

    return impl(values, rows_null=rows_null, encoding=encoding)


__all__ = [
    "ARROW_INSTALL_HINT",
    "ArrowTrace",
    "BACKENDS",
    "BACKEND_ENV",
    "Column",
    "ColumnMeta",
    "EventTable",
    "META_FORMAT",
    "META_TIME",
    "RecordReceipt",
    "RECORDED_EVENTS_FORMAT",
    "RECORDED_RUN_FORMAT",
    "RowRecorder",
    "Storage",
    "arrow_module",
    "column_to_numpy",
    "np_module",
    "numpy_to_column",
    "open_arrow_trace",
    "recorded_run_metadata",
    "resolve_backend",
    "sources",
]
