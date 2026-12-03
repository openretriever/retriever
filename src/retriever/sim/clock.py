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

Elapsed time. :func:`elapsed` gives the seconds of each tick since ``origin``.
Without ``rate`` it is the float difference ``t - origin``. With ``rate`` (ticks
per second) it is ``n / rate`` with ``n`` the whole number of ticks since
``origin``: the time a simulator reports when it counts integer ticks from
reset and divides by its rate. The two forms can differ in the last bit, so a
comparison at an exact boundary (``elapsed >= after`` with ``eps=0``) needs
the form of the rule it restates. :func:`frozen_after_reset` takes ``rate``
the same way. :meth:`Binding.reference` and :meth:`Binding.frozen_after_reset`
pass the binding's ``tick_rate``.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, NamedTuple, Optional

import numpy as np

from retriever.flow.types import Behavior

__all__ = ["Reference", "elapsed", "frozen_after_reset", "previous_sample", "rate_ticks", "reference"]


class Reference(NamedTuple):
    """A reference value and a bool Behavior that is True where it may be used."""

    value: Behavior
    ready: Behavior


def _is_bool(value: Any) -> bool:
    """A Python or numpy bool, or a bool array (0-d too)."""
    return isinstance(value, (bool, np.bool_)) or (isinstance(value, np.ndarray) and value.dtype.kind == "b")


def _reject_bools(what: str, values: Any, noun: str = "numbers") -> None:
    """Raise ``ValueError`` when ``values`` (an array or a sequence) holds a bool, before any cast.

    ``np.asarray`` turns a bool among numbers into ``0`` or ``1`` (``[True, 0]``
    becomes ``[1, 0]``), so the items are checked first: a bool is never a
    time, a row index or a rate.
    """
    if isinstance(values, np.ndarray):
        if values.dtype.kind == "b" or (values.dtype.kind == "O" and any(map(_is_bool, values.ravel()))):
            raise ValueError(f"{what} must be {noun}, got a bool")
    elif _is_bool(values) or (isinstance(values, Sequence) and not isinstance(values, (str, bytes))
                              and any(map(_is_bool, values))):
        raise ValueError(f"{what} must be {noun}, got a bool")


def _rate(rate: Any, what: str = "rate") -> float:
    """A positive finite number of ticks per second (not a bool)."""
    if _is_bool(rate) or not np.isfinite(float(rate)) or float(rate) <= 0:
        raise ValueError(f"{what} must be a positive number of ticks per second, got {rate!r}")
    return float(rate)


def _ticks(ticks: Any, name: str = "ticks") -> np.ndarray:
    _reject_bools(name, ticks)
    t = np.asarray(ticks, dtype=float)
    if t.ndim != 1 or (t.size > 1 and not np.all(t[1:] >= t[:-1])):
        raise ValueError(f"{name} must be a sorted 1-D array of times")
    return t


def elapsed(ticks: Any, origin: float = 0.0, rate: Optional[float] = None) -> np.ndarray:
    """Seconds since ``origin`` at each tick.

    Without ``rate``: ``t - origin``. With ``rate`` (ticks per second): ``n / rate``
    where ``n = round((t - origin) * rate)`` is the whole number of ticks since
    ``origin``. A tick more than 1e-9 s from a whole tick raises
    ``ValueError``.
    """
    t = _ticks(ticks)
    if rate is None:
        return t - origin
    rate = _rate(rate)
    scaled = (t - origin) * rate
    n = np.rint(scaled)
    off = np.abs(scaled - n) / rate
    if np.any(off > 1e-9):
        k = int(np.argmax(off))
        raise ValueError(f"tick {t[k]!r} is not a whole number of ticks of rate {rate!r} after origin {origin!r}")
    return n / rate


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


def reference(value: Behavior, ticks: Any, *, after: float, origin: float = 0.0, eps: float = 0.0,
              rate: Optional[float] = None) -> Reference:
    """``value`` captured at the first tick whose elapsed time is at least ``after - eps``.

    The elapsed time is :func:`elapsed` ``(ticks, origin, rate)``, compared as
    ``elapsed >= after - eps``. ``value`` is the captured value from that tick
    on (missing before it, and missing for good when the value at that tick is
    missing); ``ready`` is True from that tick on and False before it, and
    False everywhere when no tick qualifies. Several references with the same
    arguments share one tick.
    """
    ticks = _ticks(ticks)
    k = int(elapsed(ticks, origin, rate).searchsorted(after - eps, side="left"))
    tick = float(ticks[k]) if k < len(ticks) else float("inf")
    return Reference(value.on(ticks).captured_at(0.0, origin=tick), Behavior.time() >= tick)


def previous_sample(value: Behavior, ticks: Any) -> Reference:
    """``value`` at the tick before the current one; ``ready`` is True from the second tick on.

    At and before the first tick there is no previous sample: ``value`` is
    missing there and ``ready`` is False. Later, a missing sample gives a
    missing previous value while ``ready`` stays True, so the rule that reads
    it is unknown, not False. Repeated tick times count once: one sample per
    time.
    """
    ticks = np.unique(_ticks(ticks))
    second = float(ticks[1]) if len(ticks) > 1 else float("inf")
    return Reference(value.on(ticks).prev(), Behavior.time() >= second)


def frozen_after_reset(value: Behavior, seconds: float, *, origin: float = 0.0, ticks: Any = None,
                       kept: Any = None, rate: Optional[float] = None) -> Reference:
    """``value`` frozen ``seconds`` after ``origin`` (``Behavior.frozen_after``), and whether it was recorded there.

    Without ``rate`` the cutoff is the time ``origin + seconds``. With ``rate``
    (ticks per second) the cutoff is the last of ``ticks`` whose
    :func:`elapsed` time ``n / rate`` is at most ``seconds``, so a tick at an
    exact boundary counts as a tick counter counts it; when no tick is that
    early, the cutoff is ``origin + seconds``. ``rate`` needs ``ticks`` or
    ``kept``.

    ``ready`` tells whether the last tick at or before the cutoff is one of the
    ``kept`` times (the times that hold ``value``). Frozen the same way, it is
    True or False for the rest of the run. Without ``kept`` (every tick holds
    the value), ``ready`` is True. ``ticks`` defaults to ``kept``. Both must be
    sorted 1-D arrays of times.
    """
    kept_times = None if kept is None else _ticks(kept, "kept")
    ticks = kept_times if ticks is None else _ticks(ticks)
    after, at = seconds, origin
    if rate is not None:
        if ticks is None:
            raise ValueError("frozen_after_reset: rate needs ticks or kept")
        k = int(elapsed(ticks, origin, rate).searchsorted(seconds, side="right")) - 1
        if k >= 0:
            after, at = 0.0, float(ticks[k])          # frozen at that tick's own time
    frozen = value.frozen_after(after, origin=at)
    if kept_times is None:
        return Reference(frozen, Behavior.constant(True))
    have = Behavior.sampled(ticks, np.isin(ticks, kept_times), initial=False)
    return Reference(frozen, have.frozen_after(after, origin=at))
