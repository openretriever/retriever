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

Inputs are checked before numpy converts them. Ticks and times are 1-D
sorted arrays of real numbers (integers or floats): a bool (also one among
numbers in a list, which ``np.asarray`` would turn into ``0`` or ``1``), NaN,
a complex number, a datetime, a timedelta or a string raises ``ValueError``.
Rates, origins and settle times are real numbers (not bools) that are finite
as floats; a rate must be positive and a tolerance or slack ``>= 0``.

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
import math
from numbers import Real
from typing import Any, NamedTuple, Optional

import numpy as np

from retriever.flow.types import Behavior

__all__ = ["Reference", "elapsed", "frozen_after_reset", "previous_sample", "rate_ticks", "reference"]


class Reference(NamedTuple):
    """A reference value and a bool Behavior that is True where it may be used."""

    value: Behavior
    ready: Behavior


_BOOLS = (bool, np.bool_)


def _is_real_type(t: type) -> bool:
    """Instances of ``t`` are real numbers and not bools (numpy registers timedelta64 as an integer: not one)."""
    return issubclass(t, Real) and not issubclass(t, (bool, np.bool_, np.timedelta64))


def _real_array(name: str, values: Any, noun: str = "real numbers") -> np.ndarray:
    """``values`` as a numpy array of real numbers (dtype kind ``i``, ``u`` or ``f``), checked before any cast.

    Bools, complex numbers, datetimes, timedeltas, strings and other objects
    raise ``ValueError``. A bool among the numbers of a Python list or tuple
    raises too, although ``np.asarray([True, 2.0])`` would give ``[1.0, 2.0]``:
    the item types are read first (``set(map(type, values))``). An object
    array must hold real numbers only; it is converted to a numeric array.
    """
    if not isinstance(values, np.ndarray):
        if (isinstance(values, Sequence) and not isinstance(values, (list, tuple, str, bytes))
                and not hasattr(values, "__array__")):
            values = list(values)                     # a sequence numpy would read item by item
        if isinstance(values, (list, tuple)):
            types = set(map(type, values))
            if types <= {float}:                      # Python floats: exact, the common case
                return np.fromiter(values, float, len(values))
            if any(issubclass(t, _BOOLS) for t in types) or (
                    any(issubclass(t, np.ndarray) for t in types)
                    and any(isinstance(v, np.ndarray) and v.dtype.kind == "b" for v in values)):
                raise ValueError(f"{name} must be {noun}, got a bool")
            if types <= {int}:
                try:
                    return np.fromiter(values, np.int64, len(values))
                except OverflowError:                 # beyond int64: numpy picks uint64 or objects below
                    pass
        try:
            values = np.asarray(values)
        except (TypeError, ValueError, OverflowError):
            raise ValueError(f"{name} must be {noun}") from None
    kind = values.dtype.kind
    if kind == "b":
        raise ValueError(f"{name} must be {noun}, got a bool")
    if kind == "O":
        items = values.ravel().tolist()
        types = set(map(type, items))
        if any(issubclass(t, _BOOLS) for t in types):
            raise ValueError(f"{name} must be {noun}, got a bool")
        if not all(map(_is_real_type, types)):
            raise ValueError(f"{name} must be {noun}, got {sorted(t.__name__ for t in types)}")
        try:
            values = np.asarray(items).reshape(values.shape)
            if values.dtype.kind == "O":              # fractions or integers beyond 64 bits
                values = values.astype(float)
        except (TypeError, ValueError, OverflowError):
            raise ValueError(f"{name} must be {noun} that fit a float") from None
    elif kind not in "iuf":
        raise ValueError(f"{name} must be {noun}, got {values.dtype} values")
    return values


def _real_scalar(name: str, x: Any, *, finite: bool = True, positive: bool = False, nonnegative: bool = False,
                 noun: Optional[str] = None) -> float:
    """``x`` as a float: a real number (a 0-d array is its scalar), never a bool, complex number or string.

    NaN always raises; an infinity raises with ``finite``; ``positive`` asks
    for ``x > 0`` and ``nonnegative`` for ``x >= 0``. An integer too large for
    a float raises ``ValueError`` too.
    """
    v = x[()] if isinstance(x, np.ndarray) and x.ndim == 0 else x
    if noun is None:
        noun = (("a positive " if positive else "a non-negative " if nonnegative else "a ")
                + ("finite " if finite else "") + "real number")
    if not isinstance(v, Real) or isinstance(v, _BOOLS) or isinstance(v, np.timedelta64):
        raise ValueError(f"{name} must be {noun}, got {x!r}")
    try:
        f = float(v)
    except (OverflowError, TypeError, ValueError):
        raise ValueError(f"{name} must be {noun}, got {x!r}") from None
    if f != f or (finite and math.isinf(f)) or (positive and not f > 0) or (nonnegative and not f >= 0):
        raise ValueError(f"{name} must be {noun}, got {x!r}")
    return f


def _rate(rate: Any, what: str = "rate") -> float:
    """A positive finite number of ticks per second (not a bool)."""
    return _real_scalar(what, rate, positive=True, noun="a positive number of ticks per second")


def _ticks(ticks: Any, name: str = "ticks") -> np.ndarray:
    """``ticks`` as a sorted 1-D float array of times (no bool, no NaN)."""
    t = _real_array(name, ticks, "times").astype(float, copy=False)
    if t.ndim != 1 or (t.size and np.isnan(t).any()) or (t.size > 1 and not np.all(t[1:] >= t[:-1])):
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
    origin = _real_scalar("origin", origin)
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
    (times), only the kept times that are in ``on`` are returned. ``rate``
    must be finite and positive, ``tol`` finite and ``>= 0``, ``after`` finite.
    """
    times = _ticks(times)
    rate = _real_scalar("rate", rate, positive=True, noun="a positive finite number of seconds")
    tol = _real_scalar("tol", tol, nonnegative=True)
    after = None if after is None else _real_scalar("after", after)
    keep, next_t = [], -np.inf
    start = 0 if after is None else int(times.searchsorted(after, side="right"))
    for k in range(start, len(times)):
        t = times[k]
        if t + tol >= next_t:
            keep.append(k)
            next_t = t + rate
    out = times[np.asarray(keep, dtype=np.int64)]
    return out if on is None else out[np.isin(out, _real_array("on", on, "times"))]


def reference(value: Behavior, ticks: Any, *, after: float, origin: float = 0.0, eps: float = 0.0,
              rate: Optional[float] = None) -> Reference:
    """``value`` captured at the first tick whose elapsed time is at least ``after - eps``.

    The elapsed time is :func:`elapsed` ``(ticks, origin, rate)``, compared as
    ``elapsed >= after - eps``. ``value`` is the captured value from that tick
    on (missing before it, and missing for good when the value at that tick is
    missing); ``ready`` is True from that tick on and False before it, and
    False everywhere when no tick qualifies. Several references with the same
    arguments share one tick. ``after`` and ``origin`` must be finite and
    ``eps`` finite and ``>= 0``.
    """
    ticks = _ticks(ticks)
    after = _real_scalar("after", after)
    eps = _real_scalar("eps", eps, nonnegative=True)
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
    sorted 1-D arrays of times; ``seconds`` and ``origin`` must be finite.
    """
    seconds = _real_scalar("seconds", seconds)
    origin = _real_scalar("origin", origin)
    if rate is not None:
        rate = _rate(rate)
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
