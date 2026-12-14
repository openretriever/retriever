"""Clock helpers for check programs: references, previous samples and rate clocks on given ticks.

A check program should not choose a schedule. When a rule needs one (a value
captured at the first sample after a settle time, the value at the previous
sample, a reference frozen some seconds after reset), the program calls one of
these helpers through its :class:`~retriever.sim.Binding`, which supplies the
ticks of a named clock (``sim.reference(value, after=1.0)``). The functions
here take the ticks explicitly, so they name no clock themselves::

    from retriever.sim.clock import rate_ticks, reference

    ticks = rate_ticks(rows, period=0.02)              # one row every 0.02 s
    ref, ready = reference(pose, ticks, after=1.0, origin=0.0, eps=1e-8)
    still = ready & ((pos(pose) - pos(ref)).norm() <= 0.01)

Each reference helper returns a :class:`Reference` ``(value, ready)``:
``value`` is the reference and ``ready`` a bool Behavior that says when it may
be used. A missing input stays missing; the helpers never fill it.

Inputs are checked on their exact values, before numpy converts them. Ticks
and times are 1-D arrays of real numbers (integers, floats or fractions),
without NaN and sorted as given; they become float64 times. A bool (also one
nested anywhere in a list, which ``np.asarray`` would turn into ``0`` or
``1``), a complex number, a datetime, a timedelta, a string, and a finite
value beyond the float range raise ``ValueError``. Frequencies (``hz``),
periods (``period``), origins and settle times are real numbers (not bools)
that are finite and within the float range; ``hz`` and ``period`` must be
positive (also as a float) and a tolerance or slack ``>= 0``.

Elapsed time. :func:`elapsed` gives the seconds of each tick since ``origin``.
Without ``hz`` it is the float difference ``t - origin``. With ``hz`` (ticks
per second) it is ``n / hz`` with ``n`` the whole number of ticks since
``origin``: the time a simulator reports when it counts integer ticks from
reset and divides by its tick frequency. The two forms can differ in the last
bit, so a comparison at an exact boundary (``elapsed >= after`` with ``eps=0``)
needs the form of the rule it restates. :func:`frozen_after_reset` takes
``hz`` the same way. :meth:`Binding.reference` and
:meth:`Binding.frozen_after_reset` pass the binding's ``tick_rate``.
"""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Sequence
from fractions import Fraction
from itertools import islice
import math
from numbers import Integral, Rational, Real
import operator
from typing import Any, NamedTuple, Optional

import numpy as np

from retriever.flow.types import Behavior

__all__ = ["Reference", "elapsed", "frozen_after_reset", "previous_sample", "rate_ticks", "reference", "window_start"]


class Reference(NamedTuple):
    """A reference value and a bool Behavior that is True where it may be used."""

    value: Behavior
    ready: Behavior


_BOOLS = (bool, np.bool_)
_MAX_DEPTH = 64                                   # more levels than numpy nests arrays
_EXACT_FLOATS = frozenset({float, np.float64, np.float32, np.float16}      # float types a float64 holds exactly
                          | ({np.longdouble} if np.dtype(np.longdouble).itemsize <= 8 else set()))
_INT_EXACT = 2.0 ** 53                            # a float64 below this size holds an integer exactly
_NARROW_FLOATS = (np.float32, np.float16)
_DTYPE = operator.attrgetter("dtype")
_STEP = 4096                                      # items checked per step where a check may stop early


def _shown(x: Any, text: Any = repr) -> str:
    """``repr(x)`` (or ``text(x)``) for an error message, cut to at most 60 characters."""
    try:
        r = text(x)
    except ValueError:                                # an integer with too many digits to print
        return f"an {type(x).__name__} value too long to print"
    return r if len(r) <= 60 else r[:57] + "..."


def _is_real_type(t: type) -> bool:
    """Instances of ``t`` are real numbers and not bools (numpy registers timedelta64 as an integer: not one)."""
    return issubclass(t, Real) and not issubclass(t, (bool, np.bool_, np.timedelta64))


def _is_container(t: type) -> bool:
    """Instances of ``t`` hold items that numpy reads one by one: lists, tuples, other sequences and arrays."""
    if issubclass(t, (str, bytes, np.generic)):
        return False
    return issubclass(t, (list, tuple, np.ndarray, Sequence)) or hasattr(t, "__array__")


def _leaf_types(values: Any, types: Optional[set] = None) -> set:
    """The types of the scalars inside the container ``values``, at any depth, as numpy would read them.

    Lists, tuples and other sequences give the types of their items; an array
    gives its dtype's scalar type, or the types of its items when it holds
    objects; another object with ``__array__`` is read through numpy.
    ``types``, the item types of ``values`` when already known, saves a pass.
    Containers nested deeper than numpy reads give ``object``.
    """
    out: set = set()
    level = [values]
    for depth in range(_MAX_DEPTH):
        if not level:
            return out
        if depth or types is None:
            types = set()
            for c in level:
                types.update(map(type, c))
        nested: dict = {}                             # by id: a container met twice is read once
        for t in types:
            if not _is_container(t):
                out.add(t)
                continue
            if issubclass(t, (list, tuple)) or (issubclass(t, Sequence) and not hasattr(t, "__array__")):
                nested.update({id(v): v for c in level for v in c if type(v) is t})
                continue
            for v in (v for c in level for v in c if type(v) is t):    # arrays, and objects read as arrays
                try:
                    a = np.asarray(v)
                except (TypeError, ValueError, OverflowError):
                    out.add(object)
                    continue
                if a.dtype.kind == "O":
                    items = a.ravel().tolist()
                    nested[id(items)] = items
                else:
                    out.add(a.dtype.type)
        level = list(nested.values())
    if level:
        out.add(object)
    return out


def _check_types(name: str, types: set, noun: str) -> None:
    """Raise ``ValueError`` unless every type in ``types`` is a real number type; a bool is not one."""
    if any(issubclass(t, _BOOLS) for t in types):
        raise ValueError(f"{name} must be {noun}, got a bool")
    bad = sorted({t.__name__ for t in types if not _is_real_type(t)})
    if bad:
        raise ValueError(f"{name} must be {noun}, got {', '.join(bad)}")


def _exact_number(v: Any) -> Any:
    """``v`` as an exact Python number (an ``int``, ``float`` or ``Fraction``); ``ValueError`` when not a real number.

    A numpy integer becomes an ``int``, a float of up to 64 bits a ``float``,
    a wider finite float (a long double) its exact ``Fraction``, and a
    ``Fraction`` (also one built from numpy integers) a ``Fraction`` of Python
    ints. Another real type gives its float value.
    """
    t = type(v)
    if t is float or t is int:
        return v
    if not _is_real_type(t):
        raise ValueError(f"not a real number: {t.__name__}")
    if issubclass(t, Integral):
        return operator.index(v)
    if issubclass(t, np.floating) and np.dtype(t).itemsize > 8 and np.isfinite(v):
        return Fraction(*v.as_integer_ratio())
    if issubclass(t, Rational):
        return Fraction(operator.index(v.numerator), operator.index(v.denominator))
    return float(v)


def _exact_reals(name: str, items: Any, shape: tuple, noun: str, types: Optional[set] = None) -> np.ndarray:
    """Flat real items as an array of ``shape`` that holds them exactly: ``int64``, ``uint64``, ``float64`` or objects.

    ``types``, the item types when known: Python ints and floats are exact as they are.
    """
    if types is not None and types <= {int, float}:
        exact, kinds = items, types
    else:
        try:
            exact = [_exact_number(v) for v in items]
        except (TypeError, ValueError, OverflowError, ZeroDivisionError):
            raise ValueError(f"{name} must be {noun}") from None
        kinds = set(map(type, exact))
    dtype: Any = object
    if exact and kinds <= {int}:
        lo, hi = min(exact), max(exact)
        dtype = np.int64 if -2 ** 63 <= lo and hi < 2 ** 63 else np.uint64 if lo >= 0 and hi < 2 ** 64 else object
    elif kinds <= {float}:
        dtype = np.float64
    if dtype is not object:
        return np.array(exact, dtype=dtype).reshape(shape)
    out = np.empty(len(exact), dtype=object)
    out[:] = exact
    return out.reshape(shape)


def _stacked_reals(arrays: Any) -> Optional[np.ndarray]:
    """A list of 0-d arrays of one numeric dtype as one flat array, without conversion; None for other arrays.

    The result is what their scalars give in :func:`_list_reals`: floats of
    up to 64 bits as float64, other numbers in their native type (native
    byte order).
    """
    d0, n = arrays[0].dtype, len(arrays)
    if d0.kind not in "iuf" or arrays[0].ndim or arrays[-1].ndim or arrays[-1].dtype != d0:
        return None
    dtypes = map(_DTYPE, arrays)
    for start in range(0, n, _STEP):                  # stops at the first step that holds another dtype
        if operator.countOf(islice(dtypes, _STEP), d0) != min(_STEP, n - start):
            return None
    try:
        arr = np.array(arrays, dtype=d0)              # every item has this dtype: nothing is cast
    except (TypeError, ValueError):                   # arrays of several shapes
        return None
    if arr.shape != (len(arrays),):                   # (n, *shape) when the arrays are not 0-d
        return None
    wide = d0.kind == "f" and d0.itemsize <= 8
    return arr.astype(np.float64 if wide else d0.newbyteorder("="), copy=False)


def _list_reals(name: str, values: Any, noun: str, shape: Optional[tuple] = None,
                floats: Optional[list] = None) -> np.ndarray:
    """A list or tuple of real numbers (or an object array's items, with its ``shape``) for :func:`_real_values`.

    ``floats``, a list that receives ``float()`` of each item (a float64 array
    of ``shape``) when the result holds objects and those floats were already
    computed on the way.
    """
    n = len(values)
    shape = (n,) if shape is None else shape
    if not n:
        return np.empty(shape)
    t0 = type(values[0])                              # one counting pass when every item has the first one's type
    types = {t0} if type(values[-1]) is t0 and operator.countOf(map(type, values), t0) == n else set(map(type, values))
    if types == {np.ndarray}:
        stacked = _stacked_reals(values)
        if stacked is not None:
            return stacked.reshape(shape)
    if any(map(_is_container, types)):
        if all(isinstance(v, np.ndarray) and v.ndim == 0 for v in values if _is_container(type(v))):
            scalars = [v[()] if isinstance(v, np.ndarray) else v for v in values]
            left = sorted(t.__name__ for t in set(map(type, scalars)) if issubclass(t, np.ndarray))
            if left:                                  # a masked element stays an array
                raise ValueError(f"{name} must be {noun}, got {', '.join(left)}")
            return _list_reals(name, scalars, noun, shape, floats)
        _check_types(name, _leaf_types(values, types), noun)    # a bool at any depth raises
        try:
            nested = np.asarray(values)
        except (TypeError, ValueError, OverflowError):
            raise ValueError(f"{name} must be {noun}") from None
        if nested.dtype.kind == "O" and any(map(_is_container, set(map(type, nested.ravel().tolist())))):
            raise ValueError(f"{name} must be {noun}")    # lists of several lengths (older numpy keeps them)
        return _real_values(name, nested, noun)       # more than one dimension, or objects
    _check_types(name, types, noun)
    if len(types) == 1 and t0 in _NARROW_FLOATS:      # read in their own type, then widened: exact
        return np.fromiter(values, t0, n).astype(np.float64).reshape(shape)
    if types <= _EXACT_FLOATS:                        # Python and numpy floats: the common case
        return np.fromiter(values, np.float64, n).reshape(shape)
    if len(types) == 1 and issubclass(t0, np.floating):
        return np.fromiter(values, t0, n).reshape(shape)    # one wider float type (a long double): held as it is
    if all(issubclass(t, Integral) for t in types):
        if len(types) == 1:
            t = t0 if issubclass(t0, np.integer) else np.int64
            try:
                return np.fromiter(values, t, n).reshape(shape)
            except (OverflowError, TypeError, ValueError):    # beyond int64, or another integer type: exact below
                pass
    elif all(t in _EXACT_FLOATS or issubclass(t, Integral) for t in types):
        try:
            arr = np.fromiter(values, np.float64, n)
        except (OverflowError, TypeError, ValueError):    # an integer beyond the float range: exact below
            arr = None
        if arr is not None and arr.max() < _INT_EXACT and arr.min() > -_INT_EXACT:
            return arr.reshape(shape)                 # every integer was below 2**53: held exactly (NaN goes on)
        out = _exact_reals(name, values, shape, noun, types)
        if arr is not None and floats is not None and out.dtype.kind == "O":
            floats.append(arr.reshape(shape))         # float() of each item: an int or float rounds to nearest
        return out
    return _exact_reals(name, values, shape, noun, types)


def _real_values(name: str, values: Any, noun: str = "real numbers", floats: Optional[list] = None) -> np.ndarray:
    """``values`` as an array that holds them exactly, checked before numpy converts them.

    The result is a numeric array (dtype kind ``i``, ``u`` or ``f``), or an
    object array of exact Python numbers (``int``, ``float``, ``Fraction``)
    when no numeric dtype holds them all: integers beyond 64 bits, fractions,
    long double items in a list, integers beyond ``2**53`` among floats. A
    bool raises ``ValueError``, also one nested at any depth in a list, which
    ``np.asarray([True, 2.0])`` would turn into ``1.0``: the item types are
    read first. So do complex numbers, datetimes, timedeltas, strings and
    other objects. Masked entries are invalid coordinates.
    ``floats``: see :func:`_list_reals`.
    """
    if not isinstance(values, np.ndarray):
        if (isinstance(values, Sequence) and not isinstance(values, (list, tuple, str, bytes))
                and not hasattr(values, "__array__")):
            values = list(values)                     # a sequence numpy would read item by item
        if isinstance(values, (list, tuple)):
            return _list_reals(name, values, noun, floats=floats)
        try:
            values = np.asarray(values)
        except (TypeError, ValueError, OverflowError):
            raise ValueError(f"{name} must be {noun}") from None
    kind = values.dtype.kind
    if kind == "b":
        raise ValueError(f"{name} must be {noun}, got a bool")
    if kind not in "iufO":
        raise ValueError(f"{name} must be {noun}, got {values.dtype} values")
    if np.ma.isMaskedArray(values):
        if np.ma.is_masked(values):
            raise ValueError(f"{name} must be {noun}, got a masked value")
        values = np.asarray(values)
    if kind == "O":
        return _list_reals(name, values.ravel().tolist(), noun, values.shape, floats)
    return values


def _float64(name: str, values: np.ndarray, noun: str = "real numbers") -> np.ndarray:
    """An array from :func:`_real_values` as float64; a finite value beyond the float range raises ``ValueError``."""
    if values.dtype == np.float64:
        return values
    if values.dtype.kind == "O":
        try:
            return np.fromiter(map(float, values.ravel().tolist()), np.float64, values.size).reshape(values.shape)
        except OverflowError:
            raise ValueError(f"{name} must be {noun} within the float range") from None
    with np.errstate(over="ignore"):
        out = values.astype(np.float64)
    if values.dtype.kind == "f" and values.dtype.itemsize > 8 and out.size:
        over = np.isinf(out) & np.isfinite(values)    # a long double beyond the float64 range
        if over.any():
            raise ValueError(f"{name} must be {noun} within the float range, got {_shown(values[over][0], str)}")
    return out


def _real_array(name: str, values: Any, noun: str = "real numbers") -> np.ndarray:
    """``values`` as a numeric array (dtype kind ``i``, ``u`` or ``f``), checked before any cast.

    See :func:`_real_values`. Exact values that no numeric dtype holds
    (integers beyond 64 bits, fractions) become float64; a finite value
    beyond the float range raises ``ValueError``.
    """
    values = _real_values(name, values, noun)
    return _float64(name, values, noun) if values.dtype.kind == "O" else values


def _has_nan(values: np.ndarray) -> bool:
    """A NaN among the values of an array from :func:`_real_values`."""
    if values.dtype.kind == "f":
        return bool(np.isnan(values).any())
    return values.dtype.kind == "O" and any(v != v for v in values.tolist())


def _real_times(name: str, values: Any) -> np.ndarray:
    """``values`` as a sorted 1-D float64 array of times, checked on the exact values before the cast.

    The values must be real numbers (:func:`_real_values`), 1-D, without NaN
    and sorted (non-decreasing) as given, so ``[2**53 + 1, 2**53]`` and
    ``[Fraction(1, 3), 1 / 3]`` raise although their floats are equal.
    Rounding to float64 keeps the order. A finite value beyond the float
    range raises ``ValueError``.
    """
    floats: list = []
    values = _real_values(name, values, floats=floats)
    if values.ndim != 1:
        raise ValueError(f"{name} must be a sorted 1-D array, got {values.ndim} dimensions")
    times = None
    if values.size > 1:
        if values.dtype.kind == "O":
            times, order = _object_order(values, floats[0] if floats else None)
        else:
            order = values[1:] >= values[:-1]         # exact; False at a NaN
        if not order.all():
            if _has_nan(values):
                raise ValueError(f"{name} must be a sorted 1-D array without NaN")
            k = int(np.argmin(order))
            raise ValueError(f"{name} must be a sorted 1-D array, got {_shown(values[k], str)} before "
                             f"{_shown(values[k + 1], str)}")
    elif _has_nan(values):
        raise ValueError(f"{name} must be a sorted 1-D array without NaN")
    return _float64(name, values) if times is None else times


def _object_order(values: np.ndarray, f: Optional[np.ndarray] = None) -> tuple:
    """``(float64 times or None, values[1:] >= values[:-1])`` for a 1-D object array of exact Python numbers.

    The comparison is exact. Converting to float64 rounds to nearest, which
    keeps order: ``a <= b`` gives ``float(a) <= float(b)``. So two neighbours
    whose floats differ are ordered as their floats are, and only neighbours
    with equal floats (or a NaN) are compared as Python numbers. The times are
    ``float()`` of each value, as :func:`_float64` gives them; None when one
    is beyond the float range (then every pair is compared as Python numbers).
    ``f``, those floats when already computed.
    """
    if f is None:
        try:
            f = np.fromiter(values, np.float64, values.size)    # float() of each value, correctly rounded
        except OverflowError:
            return None, values[1:] >= values[:-1]
    order = f[1:] > f[:-1]
    tie = ~(order | (f[1:] < f[:-1]))                 # equal floats, or a NaN: decided exactly
    if tie.any():
        k = np.flatnonzero(tie)
        order[k] = [b >= a for a, b in zip(values[k].tolist(), values[k + 1].tolist(), strict=True)]
    return f, order


def _real_scalar(name: str, x: Any, *, finite: bool = True, positive: bool = False, nonnegative: bool = False,
                 noun: Optional[str] = None) -> float:
    """``x`` as a float: a real number (a 0-d array is its scalar), never a bool, complex number or string.

    The checks run on the exact value (:func:`_exact_number`), before the
    float conversion. NaN always raises; an infinity raises with ``finite``;
    ``positive`` asks for ``x > 0`` and ``nonnegative`` for ``x >= 0``. A
    finite value beyond the float range (a large integer, fraction or long
    double) raises ``ValueError``, and so does a positive value that rounds to
    ``0.0`` when ``positive`` is asked.
    """
    v = x[()] if isinstance(x, np.ndarray) and x.ndim == 0 else x
    if noun is None:
        noun = (("a positive " if positive else "a non-negative " if nonnegative else "a ")
                + ("finite " if finite else "") + "real number")
    try:
        e = _exact_number(v)
    except (TypeError, ValueError, OverflowError, ZeroDivisionError):
        raise ValueError(f"{name} must be {noun}, got {_shown(x)}") from None
    infinite = isinstance(e, float) and math.isinf(e)
    if e != e or (finite and infinite) or (positive and not e > 0) or (nonnegative and not e >= 0):
        raise ValueError(f"{name} must be {noun}, got {_shown(x)}")
    if infinite:
        return e
    try:
        f = float(e)
    except OverflowError:
        f = math.inf
    if math.isinf(f) or (positive and f == 0):
        raise ValueError(f"{name} must be {noun} within the float range, got {_shown(x)}")
    return f


def _hz(hz: Any, what: str = "hz") -> float:
    """A positive finite number of ticks per second (not a bool)."""
    return _real_scalar(what, hz, positive=True, noun="a positive number of ticks per second")


def _ticks(ticks: Any, name: str = "ticks") -> np.ndarray:
    """``ticks`` as a sorted 1-D float array of times (:func:`_real_times`)."""
    return _real_times(name, ticks)


def elapsed(ticks: Any, origin: float = 0.0, *, hz: Optional[float] = None) -> np.ndarray:
    """Seconds since ``origin`` at each tick.

    Without ``hz``: ``t - origin``. With ``hz`` (ticks per second): ``n / hz``
    where ``n = round((t - origin) * hz)`` is the whole number of ticks since
    ``origin``. A row within one quarter tick of the grid (inclusive) counts
    as the nearest tick. This window is independent of the number of physics
    steps between rows. For times outside it, omit hz to use t - origin.
    Whole-tick counts are intended for simulator tick clocks: jittered wall-clock
    or driver timestamps, float32 times, and even a slightly wrong rate on a
    short recording can pass this window, so omit hz for those (t - origin).
    """
    t = _ticks(ticks)
    origin = _real_scalar("origin", origin)
    if hz is None:
        return t - origin
    hz = _hz(hz)
    with np.errstate(invalid="ignore", over="ignore"):
        scaled = (t - origin) * hz
        n = np.rint(scaled)
        offset = np.abs(scaled - n)
    # Below half a tick the nearest integer is unambiguous. Allow a quarter
    # tick of accumulated timestamp drift regardless of additions per row;
    # reject a time or rate that places the row farther off the grid.
    bad = ~(offset <= 0.25)
    if np.any(bad):
        k = int(np.argmax(bad))
        location = f"tick {k} of the clock at {float(t[k])!r}"
        if not np.isfinite(offset[k]):
            raise ValueError(f"{location}: time is not finite in ticks at {hz!r} Hz. "
                             "Pass no tick rate to use elapsed time t - origin.")
        raise ValueError(
            f"{location}: offset {offset[k]:.9g} ticks from the nearest tick; "
            f"drift this large cannot be counted in whole ticks at {hz!r} Hz. "
            "Pass no tick rate to use elapsed time t - origin."
        )
    return n / hz


def rate_ticks(times: Any, *, period: float, tol: Optional[float] = None, after: Optional[float] = None,
               on: Any = None) -> np.ndarray:
    """The times of a clock that keeps a time once ``period`` seconds have passed since the last kept one.

    The first time is kept; then a time ``t`` is kept when ``t + tol >= next``,
    and sets ``next = t + period``. By default the tolerance in seconds is
    max(1e-9, four float64 spacings at abs(t)). An explicit tolerance overrides it.
    With ``after``, the clock starts strictly after that time. With ``on``
    (a sorted 1-D array of times without NaN, checked as ``times`` is), only
    the kept times that are in ``on`` are returned. ``period`` must be finite
    and positive, ``tol`` finite and ``>= 0``, ``after`` finite.
    """
    times = _ticks(times)
    period = _real_scalar("period", period, positive=True, noun="a positive finite number of seconds")
    tol = None if tol is None else _real_scalar("tol", tol, nonnegative=True)
    after = None if after is None else _real_scalar("after", after)
    keep, next_t = [], -np.inf
    start = 0 if after is None else int(times.searchsorted(after, side="right"))
    allowance = (np.fmax(1e-9, 4.0 * np.spacing(np.abs(times))) if tol is None else tol)
    latest = times + allowance
    for k in range(start, len(times)):
        t = times[k]
        if latest[k] >= next_t:
            keep.append(k)
            next_t = t + period
    out = times[np.asarray(keep, dtype=np.int64)]
    if on is None:
        return out
    return out[np.isin(out, _real_times("on", on))]    # float times, as the given times become


def window_start(like: Behavior, *, period: float | None = None, ticks: Any = None,
                 origin: float = 0.0) -> Behavior[bool]:
    """Mark the first sample of each slow window on ``like``'s schedule.

    Pass exactly one of ``period`` or ``ticks``. Each slow tick closes a
    window ``(previous_tick, tick]``. With ``period``, the slow ticks form the
    fixed grid ``origin + k * period``. The ``rate_ticks(period=...)`` and
    ``Binding.clock(period=...)`` helpers keep a row once a period has passed since
    the last kept row. With explicit ``ticks``, leave ``origin`` at 0.0. The
    first window has no lower bound and there are no windows after the last
    tick. Missing values in ``like`` still count as samples on its schedule.
    """
    if (period is None) == (ticks is None):
        raise ValueError("window_start: pass exactly one of period or ticks")
    if ticks is not None:
        if origin != 0.0:
            raise ValueError("window_start: origin must be 0.0 with explicit ticks")
        ticks = _ticks(ticks, "ticks").copy()

        def end_at(t: float) -> float | Fraction | None:
            k = bisect_left(ticks, t)
            return float(ticks[k]) if k < len(ticks) else None
    else:
        spacing = _real_scalar("period", period, positive=True)
        phase = _real_scalar("origin", origin)

        def end_at(t: float) -> float | Fraction | None:
            offset = (t - phase) / spacing
            if abs(offset) >= _INT_EXACT / 2:
                # The float quotient may overflow or lose a whole period.
                base, width = Fraction(phase), Fraction(spacing)
                return base + math.ceil((Fraction(t) - base) / width) * width
            k = math.ceil(offset)
            # Test the generated endpoints directly. Division can round an
            # exact tick above its integer index, or a later sample down to it.
            left = phase + (k - 1) * spacing
            if t <= left:
                return left
            right = phase + k * spacing
            return right if t <= right else phase + (k + 1) * spacing

    def advance(state: tuple[float | Fraction | None, bool], t: float, _dt: float,
                _value: Any) -> tuple[float | Fraction | None, bool]:
        end, _ = state
        t = float(t)
        if end is not None and t <= end:
            return end, False
        end = end_at(t)
        return (math.inf, False) if end is None else (end, True)

    sampled_time = Behavior.time().on(like)
    return sampled_time.scan((None, False), advance).apply(operator.itemgetter(1), dtype=bool, shape=())


def reference(value: Behavior, ticks: Any, *, after: float, origin: float = 0.0, eps: float = 0.0,
              hz: Optional[float] = None) -> Reference:
    """``value`` captured at the first tick whose elapsed time is at least ``after - eps``.

    The elapsed time is :func:`elapsed` ``(ticks, origin, hz=hz)``, compared as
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
    origin = _real_scalar("origin", origin)
    cutoff = after - eps
    if hz is None:
        # Preserve the recorded comparison when adding origin rounds across a tick.
        k = int(elapsed(ticks, origin).searchsorted(cutoff))
        boundary = origin + cutoff
        if k > 0 and ticks[k - 1] >= boundary:
            cutoff, origin = math.nextafter(float(ticks[k - 1]), math.inf), 0.0
        elif k < len(ticks) and ticks[k] < boundary:
            cutoff, origin = float(ticks[k]), 0.0
    else:
        hz = _hz(hz)
        elapsed(ticks, origin, hz=hz)              # validate the tick grid
        scaled = cutoff * hz
        if math.isfinite(scaled):
            n = math.ceil(scaled)
            if (n - 1) / hz >= cutoff:
                n -= 1
            elif n / hz < cutoff:
                n += 1
            cutoff = (n - 0.5) / hz               # between the two eligible grid intervals
    return Reference(value.on(ticks).captured_at(cutoff, origin=origin),
                     Behavior.constant(True).on(ticks).captured_at(cutoff, origin=origin).default(False))


def previous_sample(value: Behavior, ticks: Any) -> Reference:
    """``value`` at the tick before the current one; ``ready`` is True from the second tick on.

    At and before the first tick there is no previous sample: ``value`` is
    missing there and ``ready`` is False. Later, a missing sample gives a
    missing previous value while ``ready`` stays True, so the rule that reads
    it is unknown, not False. Repeated tick times count once: one sample per
    time.
    """
    ticks = np.unique(_ticks(ticks))
    return Reference(value.on(ticks).prev(),
                     Behavior.constant(True).on(ticks).prev(initial=False).default(False))


def frozen_after_reset(value: Behavior, seconds: float, *, origin: float = 0.0, ticks: Any = None,
                       kept: Any = None, hz: Optional[float] = None) -> Reference:
    """``value`` frozen ``seconds`` after ``origin`` (``Behavior.frozen_after``), and whether it was recorded there.

    Without ``hz`` the cutoff is the time ``origin + seconds``. With ``hz``
    (ticks per second), the last tick whose :func:`elapsed` time ``n / hz``
    is at most ``seconds`` defines the boundary. On a gap-free grid without
    ``kept``, the cutoff is half a tick after that grid time, so live inputs
    freeze at the last eligible tick. With gaps or with ``kept``, the cutoff
    is the last eligible recorded tick. If the recording starts after the
    boundary, the cutoff is ``origin + seconds``. ``hz`` needs ``ticks`` or
    ``kept``. The combination ``kept=...`` and ``hz=...`` is offline-only.

    ``ready`` tells whether the last tick at or before the cutoff is one of the
    ``kept`` times (the times that hold ``value``). Frozen the same way, it is
    True or False for the rest of the run. Without ``kept`` (every tick holds
    the value), ``ready`` is True. ``ticks`` defaults to ``kept``. Both must be
    sorted 1-D arrays of times; ``seconds`` and ``origin`` must be finite.
    """
    seconds = _real_scalar("seconds", seconds)
    origin = _real_scalar("origin", origin)
    if hz is not None:
        hz = _hz(hz)
    kept_times = None if kept is None else _ticks(kept, "kept")
    ticks = kept_times if ticks is None else _ticks(ticks)
    after, at = seconds, origin
    if hz is not None:
        if ticks is None:
            raise ValueError("frozen_after_reset: hz needs ticks or kept")
        grid = elapsed(ticks, origin, hz=hz)
        k = int(grid.searchsorted(seconds, side="right")) - 1
        scaled = seconds * hz
        if (kept_times is None and (k >= 0 or not len(ticks)) and math.isfinite(scaled)
                and np.all(np.diff(np.rint(grid * hz)) == 1)):
            after = (math.floor(scaled + 1e-9) + 0.5) / hz
        elif k >= 0:
            after, at = 0.0, float(ticks[k])          # frozen at that tick's own time
    frozen = value.frozen_after(after, origin=at)
    if kept_times is None:
        return Reference(frozen, Behavior.constant(True))
    have = Behavior.sampled(ticks, np.isin(ticks, kept_times), initial=False)
    return Reference(frozen, have.frozen_after(after, origin=at))
