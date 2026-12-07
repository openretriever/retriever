"""The recorded-run Arrow format (private; re-exported by :mod:`retriever.storage`).

A recording is a directory::

    recording/
      rows.arrow     # one row per recorded step; Arrow IPC file, zstd buffers
      events.arrow   # optional: one row per emitted event
      meta.json      # optional: format version, source files and their hashes

``rows.arrow`` layout:

- One time column (float64, no nulls, sorted). The schema metadata
  ``retriever.time`` names it.
- Every other column holds one sample per row. Names are dotted paths
  (``policy.action``, ``device.<name>.<key>``, ...); nested mappings are
  flattened with dots.
- Fixed-shape samples use ``arrow.fixed_shape_tensor``; variable-length
  samples use ``list<T>`` (``Stream.shape`` is ``None``).
- Scalar bools use ``arrow.bool8`` so they read into numpy with zero copy.
- Nulls are Arrow validity bits. Field metadata ``retriever.dtype`` and
  ``retriever.shape`` keep the sample dtype and shape, also for columns that
  are null in every row. ``retriever.encoding = "json"`` marks a column that
  holds one JSON text per row.

Schema metadata: ``retriever.format = "recorded-run/1"``, ``retriever.time``,
and any further producer keys (for example ``quaternion_order``).

Compression: archive as zstd IPC. For zero-copy sharing across processes,
write an uncompressed copy (``Storage.save(path, compression=None)`` or
``Storage.share()``) as a local cache.
"""

from __future__ import annotations

from typing import Dict, Mapping, Optional

META_FORMAT = "retriever.format"
META_TIME = "retriever.time"
RECORDED_RUN_FORMAT = "recorded-run/1"
RECORDED_EVENTS_FORMAT = "recorded-events/1"


def recorded_run_metadata(
    *, time: str = "time_s", fmt: str = RECORDED_RUN_FORMAT, extra: Optional[Mapping[str, str]] = None
) -> Dict[str, str]:
    """Schema metadata of a recorded-run table: format, time column and producer keys."""
    meta = {str(k): str(v) for k, v in (extra or {}).items()}
    meta[META_FORMAT] = fmt
    meta[META_TIME] = time
    return meta
