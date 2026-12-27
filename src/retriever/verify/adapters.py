# SPDX-License-Identifier: Apache-2.0
"""Import selected sensor channels from recordings, step logs and array windows.

A field mapping goes from check input to recording key. The mapping belongs
to the check author. The name filter catches common result fields. It cannot
identify arbitrary aliases, so select only trusted sensor channels.
A missing reading stays missing, including in a Boolean event stream.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from itertools import pairwise
from numbers import Integral
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np

from retriever.temporal._clock import host_times
from retriever.temporal._gate import Readings, gate, unpack

__all__ = ["TraceBatch", "from_jsonl", "from_npz", "from_sim", "from_steps", "stack"]

Fields = Mapping[str, str] | Iterable[str]

# Only named sensor fields are read. Reject accidental use of result columns,
# including common qualified spellings such as "episode.isSuccess".
_RESULT = frozenset(
    "reward rewards score scores success successful label labels outcome verdict "
    "verdicts blame violation violated violations passed failed pass fail result "
    "results expected prediction predictions grading solved done terminated "
    "correct completed ok gt win ground_truth groundtruth".split()
)


def _name(key: str) -> str:
    if not isinstance(key, str) or not key or key.strip() != key:
        raise ValueError("expected a nonempty field name")
    tokens = re.split(
        r"[^a-z0-9]+", re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", key).lower()
    )
    names = set(tokens)
    names.update(f"{a}_{b}" for a, b in pairwise(tokens))
    if _RESULT.intersection(names):
        raise ValueError(f"result metadata cannot be a sensor or clock: {key!r}")
    return key


def _fields(fields: Fields) -> dict[str, str]:
    if isinstance(fields, (str, bytes)):
        raise TypeError("supply a sequence of names or a mapping of names to keys")
    items = fields.items() if isinstance(fields, Mapping) else ((k, k) for k in fields)
    selected = {}
    for key, source in items:
        if _name(key) in selected:
            raise ValueError(f"duplicate channel {key!r}")
        selected[key] = _name(source)
    if not selected:
        raise ValueError("select at least one sensor")
    return selected


def _times(raw):
    times = host_times(raw)
    if not len(times):
        raise ValueError("expected at least one timestamp")
    return times


def _window(raw, steps):
    if raw.ndim == 1:
        raw = raw[None, :]
    if raw.ndim != 2 or not raw.shape[0] or raw.shape[1] != steps:
        raise ValueError("sensor arrays must have shape (time,) or (batch, time)")
    out = np.array(raw, dtype=np.float64, copy=True)
    out.setflags(write=False)
    return out


@dataclass(frozen=True, eq=False)
class TraceBatch:
    """A snapshot of scalar readings with shape (batch, time) on one clock.

    It remembers which readings were integers or flags. A new batch that is made from
    ``signals``, also by ``dataclasses.replace``, holds only floats, so a signal with
    ``dtype=bool`` refuses it. If a recording stores flags as 0 and 1, declare a number
    signal ``x`` and write ``x != 0``.
    """

    times: np.ndarray
    signals: Mapping[str, np.ndarray]
    _kinds: dict[str, frozenset[str]] = field(
        default_factory=dict, init=False, repr=False
    )

    def __post_init__(self):
        times = _times(self.times)
        read = {_name(k): gate(x, f"sensor {k!r}") for k, x in self.signals.items()}
        signals = {k: _window(x.values, len(times)) for k, x in read.items()}
        if not signals or len({x.shape for x in signals.values()}) != 1:
            raise ValueError("select sensors with the same batch and time dimensions")
        object.__setattr__(self, "times", times)
        object.__setattr__(self, "signals", MappingProxyType(signals))
        # The snapshot is in 64-bit floats, so an array type such as uint8 is gone.
        kinds = {k: x.kinds & frozenset("bif") for k, x in read.items()}
        object.__setattr__(self, "_kinds", kinds)

    def _readings(self):
        return {k: Readings(x, self._kinds[k]) for k, x in self.signals.items()}

    def evaluate(self, suite):
        """Run the check suite on this snapshot and report first violations."""
        return suite.evaluate(self._readings(), self.times)

    def evaluate_counts(self, suite):
        """Report only aggregate pass, fail and unknown counts."""
        return suite.evaluate_counts(self._readings(), self.times)


def stack(traces: Iterable[TraceBatch]) -> TraceBatch:
    """Batch recordings without interpolating observations or mixing clocks."""
    batches = tuple(traces)
    if not batches:
        raise ValueError("expected at least one trace")
    first = batches[0]
    for trace in batches[1:]:
        if trace.signals.keys() != first.signals.keys() or not np.array_equal(
            trace.times, first.times
        ):
            raise ValueError("all traces need the same channels and timestamps")
    batch = TraceBatch(
        first.times,
        {
            name: np.concatenate([trace.signals[name] for trace in batches], axis=0)
            for name in first.signals
        },
    )
    for name in first.signals:
        batch._kinds[name] = frozenset().union(*(t._kinds[name] for t in batches))
    return batch


def _reading(value: Any, label: str) -> Any:
    """Keep one reading in its own type. A simulator can reuse the memory of an array."""
    if isinstance(value, (list, tuple)) or getattr(value, "ndim", None):
        raise TypeError("each sensor value must be one number, a flag or null")
    return unpack(value, label)


def _tick(value):
    if (
        not isinstance(value, Integral)
        or isinstance(value, (bool, np.bool_))
        or value < 0
    ):
        raise ValueError("tick and epoch must be nonnegative integers")
    return int(value)


def _identity(row, index):
    epoch = _tick(row["epoch"]) if "epoch" in row else None
    offset = _tick(row["tick"]) - index if "tick" in row else None
    episode = row.get("episode_id")
    if "episode_id" in row and (type(episode) not in (str, int) or episode == ""):
        raise ValueError("expected a string or integer episode ID")
    return episode, epoch, offset


def from_steps(
    rows: Iterable[Mapping[str, Any]],
    fields: Fields,
    *,
    time_key="time",
    values_key=None,
) -> TraceBatch:
    """Read one episode. Use values_key for a nested sensor dictionary.

    Explicit tick numbers must be consecutive. Separate episodes before
    calling this function. Missing observations become NaN, never zero.
    """
    keys = _fields(fields)
    _name(time_key)
    if values_key is not None:
        _name(values_key)
    times, columns = [], {k: [] for k in keys}
    origin = None
    for i, row in enumerate(rows):
        if not isinstance(row, Mapping) or time_key not in row:
            raise ValueError(f"missing timestamp at row {i}")
        identity = _identity(row, i)
        if i == 0:
            origin = identity
        elif identity != origin:
            raise ValueError(
                "expected one episode, one epoch and consecutive tick numbers"
            )
        values = row if values_key is None else row.get(values_key)
        if not isinstance(values, Mapping):
            raise ValueError(f"missing sensor mapping at row {i}")
        times.append(_reading(row[time_key], "a clock"))
        for name, source in keys.items():
            columns[name].append(_reading(values.get(source), f"sensor {name!r}"))
    return TraceBatch(times, columns)


def _unique(pairs):
    mapping = dict(pairs)
    if len(mapping) != len(pairs):
        raise ValueError("duplicate JSON field")
    return mapping


def from_jsonl(path, fields: Fields, *, time_key="time", values_key=None) -> TraceBatch:
    """Read one JSON object per tick. Duplicate fields are ambiguous."""
    with Path(path).open(encoding="utf-8") as stream:
        rows = (json.loads(line, object_pairs_hook=_unique) for line in stream)
        return from_steps(rows, fields, time_key=time_key, values_key=values_key)


def from_npz(path, fields: Fields, *, time_key="time") -> TraceBatch:
    """Read numeric windows and their shared time axis without unpickling.

    np.savez drops the mask of a masked array. Fill missing readings with NaN
    before you save them.
    """
    keys = _fields(fields)
    _name(time_key)
    loaded = np.load(path, allow_pickle=False)
    if not isinstance(loaded, np.lib.npyio.NpzFile):
        raise ValueError("expected a named NPZ archive")
    with loaded as archive:
        if len(set(archive.files)) != len(archive.files):
            raise ValueError("duplicate array key")
        if not {time_key, *keys.values()}.issubset(archive.files):
            raise ValueError("missing clock or sensor array")
        members = set(archive.zip.namelist())

        def read(key):
            # np.load looks for a member with the bare name first, so the key
            # "x.npy" would give the array "x".
            return archive[f"{key}.npy" if f"{key}.npy" in members else key]

        return TraceBatch(read(time_key), {k: read(v) for k, v in keys.items()})


def from_sim(recording, fields: Fields) -> TraceBatch:
    """Read a Binding at every recorded row or an iterable of SimSample objects."""
    from retriever.sim import Binding, InputNotAvailable, SimSample

    if isinstance(recording, Binding):
        times = _times(recording.ticks("rows"))

        def read(name, stream, t):
            try:
                return _reading(stream.at(float(t)), f"sensor {name!r}")
            except InputNotAvailable:
                return np.nan

        data = {}
        for name, source in _fields(fields).items():
            stream = recording.signal(source)
            data[name] = [read(name, stream, t) for t in times]
        return TraceBatch(times, data)

    def steps():
        for sample in recording:
            if not isinstance(sample, SimSample):
                raise TypeError("expected a Binding or SimSample records")
            yield {
                "time": sample.time,
                "tick": sample.tick,
                "epoch": sample.epoch,
                "values": sample.values,
            }

    return from_steps(steps(), fields, values_key="values")
