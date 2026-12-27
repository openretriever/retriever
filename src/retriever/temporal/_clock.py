# SPDX-License-Identifier: Apache-2.0
"""Reusable clock geometry. No trajectory is ever passed to clock preparation."""

from __future__ import annotations

from dataclasses import dataclass
from math import inf
from typing import Any

import numpy as np

from retriever.flow._behavior_values import TIME_ROUNDING_FACTOR as ROUNDING

from ._array import Arrays, array_kind, is_jax, is_tensor, is_zero
from ._gate import LARGE, SMALLEST, gate
from ._scan import blocks, queue, resident_ranges


def rounding(a, times, duration, width):
    """The array form of time_rounding_tolerance, at most half of the width."""
    allowance = ROUNDING * a.xp.clip(a.xp.abs(times), abs(duration), None)
    return a.xp.clip(allowance, None, max(width, 0.0) / 2)


@dataclass(frozen=True)
class Window:
    start: object
    width: int | None
    ready: object
    resident: bool = False

    def reduce(self, a, parts, join, identity, prefix=None):
        if self.width is not None:
            return blocks(a, parts, self.width, join, prefix)
        if self.resident or a.jax:
            start = self.start if self.resident else a.stage(self.start, a.index)
            return resident_ranges(
                a, parts, start, a.ticks(len(start)) + 1, join, identity
            )
        return queue(
            a, parts, self.start, range(1, len(self.start) + 1), join, identity
        )


def read_times(times):
    if is_tensor(times):
        times = times.detach()
    return gate(times if array_kind(times) == "numpy" else np.asarray(times), "a clock")


def _no_flags(read):
    if "b" in read.kinds:
        raise ValueError("expected real times, not flags")
    return read


def host_times(times):
    read = _no_flags(read_times(times))
    if read.values.ndim != 1:
        raise ValueError("times must be 1-D")
    # Nothing can change a copy in bytes, and no array on a device shares its memory.
    times = np.frombuffer(read.values.tobytes())
    if not np.isfinite(times).all() or (times[1:] < times[:-1]).any():
        raise ValueError("times must be finite and increasing, without a masked value")
    if ((times != 0) & (np.abs(times) < SMALLEST)).any():
        raise ValueError(f"a time must be 0 or at least {SMALLEST} in size")
    same = np.flatnonzero(times[1:] == times[:-1])
    if len(same):
        # A live rule folds a repeated time once, with its last reading.
        k = int(same[0])
        raise ValueError(
            f"the time {float(times[k])!r} occurs twice, at positions {k} and {k + 1}, "
            "keep one reading for each time, because times must be strictly increasing"
        )
    return times


class Clock:
    """The times of a batch in 64-bit floats, with the window plans that belong to them.

    The constructor reads times on the host and makes both copies, so they agree. The
    fields are private, because a change of an array would leave plans of other times.
    ``_host`` is None if the times are known only on their device.
    """

    __slots__ = ("_host", "_plans", "_times", "_valid")

    def __init__(self, times, *, target=None):
        host, a = host_times(times), target or Arrays()
        self._times, self._host, self._valid = a.stage(host, a.real), host, None
        self._plans: dict[tuple, Window] = {}

    @classmethod
    def _wrap(cls, times: Any, host: Any = None, valid: Any = None) -> Clock:
        """Take times that the host has checked, or that the device checks in ``valid``."""
        clock = cls.__new__(cls)
        clock._times, clock._host, clock._valid = times, host, valid
        clock._plans = {}
        return clock

    def _window(self, duration, eps, sustained=False):
        key = (duration, eps, sustained)
        if key not in self._plans:
            self._plans[key] = self._plan(duration, eps, sustained)
        return self._plans[key]

    def _plan(self, duration, eps, sustained):
        a = Arrays.infer([self._times]) if self._host is None else Arrays()
        x = self._times if self._host is None else self._host
        i = a.ticks(len(x))
        width = duration - eps
        if not len(x) or width <= 0:
            return Window(i, 1, 0)
        tol = rounding(a, x, width if sustained else duration, width)
        if sustained:
            # Include the observation immediately preceding the start of the dwell.
            # The clock can be too coarse for the width. Time must still pass.
            edge = a.search(x, x - width + tol, right=True)
            start = a.xp.minimum(edge, a.search(x, x)) - 1
        else:
            cutoff = x - width - tol
            if eps > 0:
                cutoff = a.xp.minimum(x, a.xp.maximum(cutoff, x - duration + tol))
            start = a.search(x, cutoff)
        if self._host is None:
            return Window(a.clip(start, 0, len(x) - 1), None, start >= 0, True)
        ready = int(np.count_nonzero(start < 0))
        start = np.maximum(start, 0)
        # Even a nominally fixed dt can have a different cutoff at a decimal tie.
        # Prove the offset before using one block size for the entire schedule.
        steps = int(np.max(i - start))
        block = steps + 1 if np.array_equal(start, np.maximum(i - steps, 0)) else None
        return Window(start, block, ready)


def prepare_clock(times, *, device=None, backend=None):
    """Validate a host clock and stage its one-dimensional metadata once.

    Pass the returned object to evaluate_batch. It keeps a copy of the times.
    """
    if is_jax(times):
        raise ValueError(
            "prepare_clock expects host timestamps, pass resident timestamps directly"
        )
    if is_tensor(times) and times.device.type != "cpu":
        raise ValueError("prepare_clock expects host timestamps")
    return Clock(times, target=Arrays.target(device, backend))


def resolve_clock(a, times):
    if isinstance(times, Clock):
        source = Arrays.infer([times._times])
        if source.name != a.name or (
            source.device is not None
            and a.device is not None
            and source.device != a.device
        ):
            raise ValueError("clock and signals must use the same backend and device")
        # A JAX transform can change the array of a clock, but not its host copy.
        return (
            Clock._wrap(a.stage(times._host, a.real), times._host) if a.jax else times
        )
    if a.jax and not is_jax(times):
        if a.accelerator:
            raise TypeError("prepare a JAX clock before accelerator evaluation")
        return prepare_clock(times, device=a.device, backend="jax")
    if a.accelerator or a.jax:
        integer = "i" in _no_flags(gate(times, "a clock")).kinds
        values = a.array(times, a.real)
        if values.ndim != 1:
            raise ValueError("times must be 1-D")
        size = a.xp.abs(values)
        valid = (size < (LARGE if integer else inf)) & (
            (size >= SMALLEST) | is_zero(a, times)
        )
        valid = valid.all() & (values[1:] > values[:-1]).all()
        return Clock._wrap(values, valid=valid)
    return Clock(times, target=a)
