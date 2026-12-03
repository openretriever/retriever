"""Clock helpers for check programs: references, previous samples and rate clocks on given ticks.

A check program should not choose a schedule. When a rule needs one (a value
captured at the first sample after a settle time, the value at the previous
sample, a reference frozen some seconds after reset), the program calls one of
these helpers through its :class:`~retriever.sim.Binding`, which supplies the
ticks of a named clock (``sim.reference(value, after=1.0)``). The functions
here take the ticks explicitly, so they name no clock themselves::

    from retriever.sim.clock import rate_ticks, reference

    ticks = rate_ticks(rows, 0.02)                     # one row every 0.02 s
    ref, ready = reference(pose, ticks, after=1.0, origin=0.0, eps=1e-8)
    still = ready & ((pos(pose) - pos(ref)).norm() <= 0.01)

Each reference helper returns a :class:`Reference` ``(value, ready)``:
``value`` is the reference and ``ready`` a bool Behavior that says when it may
be used. A missing input stays missing; the helpers never fill it.

Elapsed time is measured from ``origin`` as ``t - origin``, as a rule written
in elapsed seconds compares it.
"""

from __future__ import annotations

from typing import Any, NamedTuple, Optional

import numpy as np

from retriever.flow.types import Behavior

__all__ = ["Reference", "frozen_after_reset", "previous_sample", "rate_ticks", "reference"]


class Reference(NamedTuple):
    """A reference value and a bool Behavior that is True where it may be used."""

    value: Behavior
    ready: Behavior


def _ticks(ticks: Any) -> np.ndarray:
    t = np.asarray(ticks, dtype=float)
    if t.ndim != 1 or (t.size > 1 and not np.all(t[1:] >= t[:-1])):
        raise ValueError("ticks must be a sorted 1-D array of times")
    return t


def rate_ticks(times: Any, rate: float, *, tol: float = 1e-9, after: Optional[float] = None,
               on: Any = None) -> np.ndarray:
    """The times of a clock that keeps a time once ``rate`` seconds have passed since the last kept one.

    The first time is kept; then a time ``t`` is kept when ``t + tol >= next``,
    and sets ``next = t + rate``. ``tol`` absorbs float error in the times.
    With ``after``, the clock starts strictly after that time. With ``on``
    (times), only the kept times that are in ``on`` are returned.
    """
    times = _ticks(times)
    keep, next_t = [], -np.inf
    start = 0 if after is None else int(times.searchsorted(after, side="right"))
    for k in range(start, len(times)):
        t = times[k]
        if t + tol >= next_t:
            keep.append(k)
            next_t = t + rate
    out = times[np.asarray(keep, dtype=np.int64)]
    return out if on is None else out[np.isin(out, on)]


def reference(value: Behavior, ticks: Any, *, after: float, origin: float = 0.0, eps: float = 0.0) -> Reference:
    """``value`` captured at the first tick whose elapsed time ``t - origin`` is at least ``after - eps``.

    ``value`` is the captured value from that tick on (missing before it, and
    missing for good when the value at that tick is missing); ``ready`` is
    True from that tick on and False before it, and False everywhere when no
    tick qualifies. Several references with the same arguments share one tick.
    """
    ticks = _ticks(ticks)
    k = int((ticks - origin).searchsorted(after - eps, side="left"))
    tick = float(ticks[k]) if k < len(ticks) else float("inf")
    return Reference(value.on(ticks).captured_at(0.0, origin=tick), Behavior.time() >= tick)


def previous_sample(value: Behavior, ticks: Any) -> Reference:
    """``value`` at the tick before the current one; ``ready`` is True from the second tick on.

    At and before the first tick there is no previous sample: ``value`` is
    missing there and ``ready`` is False. Later, a missing sample gives a
    missing previous value while ``ready`` stays True, so the rule that reads
    it is unknown, not False.
    """
    ticks = _ticks(ticks)
    second = float(ticks[1]) if len(ticks) > 1 else float("inf")
    return Reference(value.on(ticks).prev(), Behavior.time() >= second)


def frozen_after_reset(value: Behavior, seconds: float, *, origin: float = 0.0, ticks: Any = None,
                       kept: Any = None) -> Reference:
    """``value`` frozen at ``origin + seconds`` (``Behavior.frozen_after``), and whether it was recorded there.

    ``ready`` tells whether the last tick at or before the cutoff is one of the
    ``kept`` times (the times that hold ``value``). Frozen the same way, it is
    True or False for the rest of the run. Without ``kept`` (every tick holds
    the value), ``ready`` is True. ``ticks`` defaults to ``kept``.
    """
    frozen = value.frozen_after(seconds, origin=origin)
    if kept is None:
        return Reference(frozen, Behavior.constant(True))
    kept_times = np.asarray(kept, dtype=float)
    ticks = kept_times if ticks is None else _ticks(ticks)
    have = Behavior.sampled(ticks, np.isin(ticks, kept_times), initial=False)
    return Reference(frozen, have.frozen_after(seconds, origin=origin))
