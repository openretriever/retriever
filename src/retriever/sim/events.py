"""Event alignment: pair a reference event list with a derived event list, kind by kind.

A check program that re-derives device transitions (a value switching on, a
count reaching a limit) from simulator inputs can compare them with the events a
reference run emitted. :func:`align` pairs the two lists of each kind in order
of occurrence: the k-th reference event with the k-th derived event. Each pair
gets a status:

- ``AGREE``: ``|dt - latency| <= tol + eps`` (``dt = derived_t - reference_t``) and
  the compared payload fields are equal.
- ``DIFFER``: both events exist, but the time or a compared field is off.
- ``MISSING_DERIVED``: a reference event has no derived partner.
- ``MISSING_REFERENCE``: a derived event has no reference partner.

The default ``eps`` is 1e-9 seconds. Set ``eps=0`` to resolve sub-nanosecond
gaps between exact timestamps.

:func:`summarize` counts the pairs of each kind. A kind is ``FAIL`` when one
pair is not ``AGREE``; otherwise it is ``BLOCKED`` when it has 0 reference
events (nothing was confirmed), and ``AGREE`` only when every one of its
reference events agrees::

    from retriever.sim.events import Rule, align, overall, summarize

    reference = {"a": [(2.0, {"x": 1})], "b": []}
    derived = {"a": [(2.0, {"x": 1})], "b": []}
    pairs = align(reference, derived, {"a": Rule(tol=0.01, fields=("x",)), "b": Rule(tol=0.01)})
    table = summarize(pairs, kinds=["a", "b"])
    table["a"].status, table["b"].status, overall(table)   # "AGREE", "BLOCKED", "BLOCKED"

An event list is a sequence of ``(time, payload)`` pairs (a ``TimedBuffer``,
an ``EventLog`` list, or a plain list), an ``EventStream``, or a sequence of
bare times. Events are put in time order with a stable sort, so events at
equal times keep their given order and pair in that order.

Payload fields are compared by :func:`payload_diff`, which states the rules.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction
from itertools import chain, compress, repeat
import math
import operator
import sys
from numbers import Integral, Number, Rational, Real
from typing import Any, Iterable, NamedTuple, Optional, Sequence, Union

from retriever.flow.types import EventStream

__all__ = [
    "ABSENT",
    "AGREE",
    "BLOCKED",
    "DIFFER",
    "FAIL",
    "MISSING_DERIVED",
    "MISSING_REFERENCE",
    "KindSummary",
    "Pair",
    "Rule",
    "align",
    "overall",
    "pair_events",
    "payload_diff",
    "summarize",
]

AGREE = "AGREE"
DIFFER = "DIFFER"
MISSING_DERIVED = "MISSING_DERIVED"
MISSING_REFERENCE = "MISSING_REFERENCE"
FAIL = "FAIL"
BLOCKED = "BLOCKED"
ABSENT = "<absent>"  # shown for a compared payload field that one side does not have


@dataclass(frozen=True)
class Rule:
    """How one kind is compared.

    ``latency``: the expected ``derived_t - reference_t`` in seconds.
    ``tol``: the allowed deviation from ``latency`` in seconds (inclusive).
    ``fields``: payload fields that must be equal; a dotted name reads a nested
    mapping (``"a.b"``). ``field_tol``: the ``tol`` of :func:`payload_diff`
    for the compared fields: the allowed absolute difference of two real
    numbers (also element by element in arrays and lists), except that two
    integers must be equal exactly. ``eps``: float slack added to ``tol``.
    The four numbers must be real numbers (not bools) that are finite as
    floats.
    """

    latency: float = 0.0
    tol: float = 0.0
    fields: tuple[str, ...] = ()
    field_tol: float = 0.0
    eps: float = 1e-9

    def __post_init__(self) -> None:
        for name in ("latency", "tol", "field_tol", "eps"):
            _finite_float(getattr(self, name), f"Rule.{name}")
        if self.tol < 0 or self.field_tol < 0 or self.eps < 0:
            raise ValueError("Rule.tol, Rule.field_tol and Rule.eps must be >= 0")
        if isinstance(self.fields, str):
            raise TypeError("Rule.fields is a tuple of field names, not one string")


class Pair(NamedTuple):
    """One aligned pair: the k-th event of a kind on each side (``None`` where one side has none)."""

    kind: str
    k: int
    reference_t: Optional[Union[float, Fraction]]
    derived_t: Optional[Union[float, Fraction]]
    dt: Optional[Union[float, Fraction]]
    status: str
    payload_diff: dict
    reference: Any = None
    derived: Any = None


class KindSummary(NamedTuple):
    """Counts of one kind and its status (``AGREE``, ``FAIL`` or ``BLOCKED``)."""

    kind: str
    n_reference: int
    n_derived: int
    agree: int
    differ: int
    missing_derived: int
    missing_reference: int
    status: str
    reason: str = ""


EventList = Union[EventStream, Iterable[Any]]


def _scalar(value: Any) -> Any:
    """A 0-d numpy array as its scalar (a numpy scalar, or the object it holds); other values unchanged."""
    np = sys.modules.get("numpy")
    if np is not None and isinstance(value, np.ndarray) and value.ndim == 0:
        return value[()]
    return value


def _is_real(value: Any) -> bool:
    """A real number that is not a bool (Python and numpy integers and floats, fractions).

    A numpy timedelta64 is not one: numpy registers it as an integer type, but
    it is a duration.
    """
    if not isinstance(value, Real) or isinstance(value, bool):
        return False
    np = sys.modules.get("numpy")
    return np is None or not isinstance(value, np.timedelta64)


def _is_bool(value: Any) -> bool:
    """A Python or numpy bool."""
    if isinstance(value, bool):
        return True
    np = sys.modules.get("numpy")                     # no numpy bool can exist before numpy is imported
    return np is not None and isinstance(value, np.bool_)


def _fraction(x: Any) -> Fraction:
    """A rational number as a Fraction of two Python ints.

    A Fraction can hold numpy integers (``Fraction(np.uint64(7))`` keeps the
    numpy numerator), and arithmetic on them can leave the integers.
    ``operator.index`` gives the exact Python int of every integer type.
    """
    return Fraction(operator.index(x.numerator), operator.index(x.denominator))


def _finite_float(value: Any, what: str) -> float:
    """``value`` as a float; ``ValueError`` unless it is a real number (not a bool) that is finite as a float."""
    if _is_real(value):
        try:
            x = float(_fraction(value) if isinstance(value, Rational) and not isinstance(value, Integral) else value)
        except (OverflowError, ValueError, TypeError):  # an integer too large for a float
            x = math.inf
        if math.isfinite(x):
            return x
    raise ValueError(f"{what} must be a finite real number, got {value!r}")


def _exact_seconds(value: Real) -> Fraction:
    if isinstance(value, Rational):
        return _fraction(value)
    if hasattr(value, "as_integer_ratio"):
        return Fraction(*value.as_integer_ratio())
    return Fraction(float(value))


def _event_time(value: Any, what: str) -> Union[float, Fraction]:
    t = _scalar(value)
    stamp = _finite_float(t, what)
    np = sys.modules.get("numpy")
    if np is not None and isinstance(t, np.floating) and t.dtype.itemsize > 8:
        return _exact_seconds(t)
    if isinstance(t, Rational) and (not isinstance(t, Integral) or int(t) != stamp):
        return _fraction(t)
    return stamp


def _events(events: EventList) -> list[tuple[Union[float, Fraction], Any]]:
    """``(time, payload)`` pairs in time order (stable for equal times)."""
    if events is None:
        return []
    if isinstance(events, EventStream) and not isinstance(events, list):
        events = events.events()
    out = []
    for item in events:
        if isinstance(item, tuple) and len(item) == 2:
            t, payload = item
        elif isinstance(_scalar(item), Number) and not _is_bool(_scalar(item)):
            t, payload = item, None
        else:
            raise TypeError(f"an event is a (time, payload) pair or a time, got {item!r}")
        out.append((_event_time(t, "event time"), payload))
    out.sort(key=lambda e: e[0])
    return out


_MISSING = object()   # a field that a payload does not have (shown as ABSENT)


def _field(payload: Any, name: str) -> Any:
    value = payload
    if not isinstance(value, Mapping):
        # The binding depends on this module for timestamp validation.
        from retriever.sim.binding import LogEvent

        if isinstance(value, LogEvent):
            value = value.payload
    for part in name.split("."):
        try:
            if isinstance(value, Mapping) and part in value:
                value = value[part]
                continue
        except Exception:                             # a mapping that cannot be read counts as not having it
            pass
        return _MISSING
    return value


# -- payload comparison -----------------------------------------------------------------------------
#
# One exact comparison defines equality: _form gives a value its canonical form, a tuple whose first item
# names its kind, and _same compares two forms by the rules of payload_diff. The fast path (_fast_same)
# compares numeric arrays and lists with numpy; it is used only where its result is the result of the
# exact comparison. _same(a, b, tol, fast=False) is the exact comparison alone (the reference of the tests).

_INF = float("inf")
_DBL_MAX = sys.float_info.max
_NAT = -(2 ** 63)                     # the int64 value of NaT
_NEVER = ("never",)                   # NaT, or a complex or Decimal value with a NaN part: equal to nothing
_NONE = ("none",)
_NAN = ("nan",)                       # NaN equals NaN
_POS_INF = ("inf", 1)                 # an infinity equals only the same infinity
_NEG_INF = ("inf", -1)
_UNIT_SECONDS = {"W": 604800, "D": 86400, "h": 3600, "m": 60, "s": 1, "ms": Fraction(1, 10 ** 3),
                 "us": Fraction(1, 10 ** 6), "ns": Fraction(1, 10 ** 9), "ps": Fraction(1, 10 ** 12),
                 "fs": Fraction(1, 10 ** 15), "as": Fraction(1, 10 ** 18)}
_DECIMAL_SPAN = 10 ** 4               # a Decimal beyond 10**±this has no float equal (see _decimal_part)


class _Tol(NamedTuple):
    """A checked ``tol``: its exact value and the float64 value the fast path uses."""

    exact: Any                        # an int or a Fraction; None when infinite
    infinite: bool
    zero: bool
    t64: float                        # float(exact), or inf when it is beyond the float range


def _tolerance(tol: Any) -> _Tol:
    """``tol`` checked without ``float()`` (an integer of any size is fine); ``ValueError`` when it is not a real >= 0."""
    t = _scalar(tol)
    bad = ValueError(f"payload_diff: tol must be a real number >= 0, got {tol!r}")
    if not _is_real(t):
        raise bad
    if isinstance(t, Integral):
        q = int(t)
    elif isinstance(t, Rational):
        try:
            q = _fraction(t)
        except (TypeError, ValueError, ZeroDivisionError):
            raise bad from None
    else:
        if t != t:                                    # NaN
            raise bad
        if t == _INF:
            return _Tol(None, True, False, _INF)
        ratio = getattr(t, "as_integer_ratio", None)  # float and every numpy float
        if ratio is None or t == -_INF:
            raise bad
        q = Fraction(*ratio())
    if q < 0:
        raise bad
    return _Tol(q, False, q == 0, float(q) if q <= _DBL_MAX else _INF)


def _days_from_civil(y: int, m: int, d: int) -> int:
    """Days from 1970-01-01 to a date of the proleptic Gregorian calendar (any year, exact)."""
    y -= m <= 2
    era = y // 400
    yoe = y - era * 400
    doy = (153 * (m - 3 if m > 2 else m + 9) + 2) // 5 + d - 1
    return era * 146097 + yoe * 365 + yoe // 4 - yoe // 100 + doy - 719468


def _float_form(x: float) -> tuple:
    """The form of a Python float."""
    if x != x:
        return _NAN
    if x == _INF:
        return _POS_INF
    if x == -_INF:
        return _NEG_INF
    return ("real", x, False)


def _part(x: Any) -> Any:
    """One part of a complex number (a float of any precision): its exact value, ``"+inf"`` or ``"-inf"``; ``None`` for NaN."""
    if x != x:
        return None
    if x == _INF:
        return "+inf"
    if x == -_INF:
        return "-inf"
    return ("q", Fraction(*x.as_integer_ratio()))


def _complex_form(re: Any, im: Any) -> tuple:
    a, b = _part(re), _part(im)
    return _NEVER if a is None or b is None else ("nonreal", a, b)


def _decimal_part(x: Any) -> Any:
    """A finite Decimal as its exact value.

    A nonzero Decimal whose leading digit is more than ``10**4`` decimal places
    from the point equals no float (not even an extended-precision one); it
    is kept as its digits and exponent, without trailing zeros, so it equals
    only the same Decimal value and no huge integer is built.
    """
    if not x:
        return ("q", 0)
    if -_DECIMAL_SPAN <= x.adjusted() <= _DECIMAL_SPAN:
        return ("q", Fraction(*x.as_integer_ratio()))
    sign, digits, exponent = x.as_tuple()
    strip = len(digits) - len(bytes(digits).rstrip(b"\x00"))
    return ("decimal", sign, digits[:len(digits) - strip], exponent + strip)


def _decimal_form(x: Any) -> tuple:
    if x.is_nan():                                    # quiet or signaling: equal to nothing, never raised
        return _NEVER
    if x.is_infinite():
        return ("nonreal", "-inf" if x.is_signed() else "+inf", ("q", 0))
    return ("nonreal", _decimal_part(x), ("q", 0))


def _timedelta_seconds(x: Any) -> Any:
    """Exact seconds of a Python timedelta (a subclass with a ``nanoseconds`` count keeps it)."""
    s = x.days * 86400 + x.seconds + Fraction(x.microseconds, 10 ** 6)
    ns = getattr(x, "nanoseconds", 0)
    return s + Fraction(ns, 10 ** 9) if type(ns) is int and ns else s


def _datetime_form(x: Any, dt: Any) -> tuple:
    """A Python date or datetime as an instant: exact seconds since 1970-01-01 (a date is its midnight).

    A naive datetime is the same kind as a numpy datetime64. An aware datetime
    is converted to UTC and equals only an aware datetime. A datetime whose
    fields are not integers (a missing time, such as a NaT of another library)
    equals nothing.
    """
    try:
        fields = (x.year, x.month, x.day)
        if not isinstance(x, dt.datetime):
            return ("instant", _days_from_civil(*fields) * 86400) if all(type(f) is int for f in fields) else _NEVER
        fields += (x.hour, x.minute, x.second, x.microsecond)
        if not all(type(f) is int for f in fields):
            return _NEVER
        s = (_days_from_civil(*fields[:3]) * 86400 + x.hour * 3600 + x.minute * 60 + x.second
             + Fraction(x.microsecond, 10 ** 6))
        ns = getattr(x, "nanosecond", 0)              # a subclass that keeps nanoseconds
        if type(ns) is int and ns:
            s += Fraction(ns, 10 ** 9)
        offset = x.utcoffset()
        return ("instant", s) if offset is None else ("instant_utc", s - _timedelta_seconds(offset))
    except Exception:                                 # a broken time zone: compared as an object
        return ("other", x)


def _calendar_seconds(unit: str, n: int) -> Any:
    """Exact seconds since 1970-01-01 of ``n`` units after it (years and months by the calendar)."""
    if unit == "Y":
        return _days_from_civil(1970 + n, 1, 1) * 86400
    if unit == "M":
        years, month = divmod(n, 12)
        return _days_from_civil(1970 + years, month + 1, 1) * 86400
    return n * _UNIT_SECONDS[unit]


def _numpy_scalar_form(x: Any, np: Any) -> tuple:
    if isinstance(x, np.bool_):
        return ("bool", bool(x))
    if isinstance(x, (np.datetime64, np.timedelta64)):   # before np.integer: numpy makes timedelta64 one
        if np.isnat(x):
            return _NEVER
        unit, mult = np.datetime_data(x.dtype)
        n = int(x.astype(np.int64)) * mult
        if unit == "generic":                         # a count without a unit: equals only the same count
            return ("generic_instant" if isinstance(x, np.datetime64) else "generic_duration", n)    # without one
        if isinstance(x, np.datetime64):
            return ("instant", _calendar_seconds(unit, n))
        if unit in ("Y", "M"):
            return ("calendar_duration", unit, n)     # no fixed length in seconds
        return ("duration", n * _UNIT_SECONDS[unit])
    if isinstance(x, np.integer):
        return ("real", int(x), True)
    if isinstance(x, np.floating):
        if x.dtype.itemsize <= 8:
            return _float_form(float(x))              # float16, float32, float64: float() is exact
        if x != x:
            return _NAN
        if np.isinf(x):
            return _POS_INF if x > 0 else _NEG_INF
        return ("real", Fraction(*x.as_integer_ratio()), False)    # extended precision, never rounded
    if isinstance(x, np.complexfloating):
        return _complex_form(x.real, x.imag)
    if isinstance(x, np.str_):
        return ("str", str(x))
    if isinstance(x, np.bytes_):
        return ("bytes", bytes(x))
    return ("other", x)


def _array_items(x: Any) -> list:
    """The elements of an array in order, exact: Python values where they hold the value, else numpy scalars."""
    kind, size = x.dtype.kind, x.dtype.itemsize
    if kind in "biuUSO" or (kind == "f" and size <= 8) or (kind == "c" and size <= 16):
        return x.ravel().tolist()
    return list(x.ravel())                            # datetimes, timedeltas, extended precision, records


def _array_form(x: Any, np: Any) -> tuple:
    """An array: a 0-d array is its scalar; a masked element is None; a subclass is a plain array."""
    if isinstance(x, np.ma.MaskedArray):
        mask = np.ma.getmaskarray(x)
        data = np.asarray(np.ma.getdata(x))
        if mask.any():
            if data.ndim == 0:
                return _NONE
            obj = np.empty(data.shape, dtype=object)
            flat = obj.reshape(-1)
            for i, v in enumerate(_array_items(data)):
                flat[i] = v
            flat[mask.reshape(-1)] = None
            data = obj
        x = data
    elif type(x) is not np.ndarray:
        x = np.asarray(x)
    if x.ndim == 0:
        return _form(x[()])
    return ("seq", "array", x)


def _other_form(x: Any) -> tuple:
    """The form of a value of a type that :func:`_form` does not dispatch directly."""
    if isinstance(x, Integral):
        return ("real", int(x), True)
    if isinstance(x, float):
        return _float_form(float(x))
    if isinstance(x, Rational):
        return ("real", _fraction(x), False)
    if isinstance(x, complex):
        return _complex_form(x.real, x.imag)
    dec = sys.modules.get("decimal")
    if dec is not None and isinstance(x, dec.Decimal):
        return _decimal_form(x)
    if isinstance(x, str):
        return ("str", str.__str__(x))
    if isinstance(x, (bytes, bytearray)):
        return ("bytes", bytes(x))
    dt = sys.modules.get("datetime")
    if dt is not None:
        if isinstance(x, dt.date):                    # datetime is a subclass of date
            return _datetime_form(x, dt)
        if isinstance(x, dt.timedelta):
            return ("duration", _timedelta_seconds(x))
    if isinstance(x, list):
        return ("seq", "list", x)
    if isinstance(x, tuple):
        return ("seq", "tuple", x)
    if isinstance(x, Mapping):
        return ("map", x)
    return ("other", x)


def _form(x: Any) -> tuple:
    """The canonical form of one value: a tuple whose first item names its kind.

    ``("bool", b)``; ``("real", v, is_integer)`` with ``v`` an int, float or
    Fraction (all exact); ``_NAN``, ``_POS_INF``, ``_NEG_INF``;
    ``("nonreal", re, im)``; ``("instant", s)`` and ``("instant_utc", s)``,
    ``("duration", s)`` in exact seconds; ``("calendar_duration", unit, n)``;
    ``("generic_instant", n)`` and ``("generic_duration", n)``; ``("str", s)``;
    ``("bytes", b)``; ``_NONE``; ``_NEVER``;
    ``("seq", "list" | "tuple" | "array", container)``; ``("map", mapping)``;
    ``("other", value)``. Containers keep their items, which get their forms
    as they are compared. A datetime64 or timedelta64 in numpy's generic unit
    (a count without a unit) equals only one of its own kind in the generic
    unit with the same count: never a value with a unit, which numpy would
    read the count in.
    """
    t = type(x)
    if t is float:
        return _float_form(x)
    if t is int:
        return ("real", x, True)
    if t is str:
        return ("str", x)
    if t is bool:
        return ("bool", x)
    if x is None:
        return _NONE
    if t is list:
        return ("seq", "list", x)
    if t is tuple:
        return ("seq", "tuple", x)
    if t is dict:
        return ("map", x)
    np = sys.modules.get("numpy")
    if np is not None:
        if isinstance(x, np.ndarray):
            return _array_form(x, np)
        if isinstance(x, np.generic):
            return _numpy_scalar_form(x, np)
    return _other_form(x)


def _strict_eq(a: Any, b: Any) -> bool:
    """``a == b`` and ``b == a`` both give a single bool ``True`` (an array result or an exception differs)."""
    np = sys.modules.get("numpy")
    for x, y in ((a, b), (b, a)):
        try:
            r = x == y
        except Exception:
            return False
        if r is not True and not (np is not None and type(r) is np.bool_ and r):
            return False
    return True


def _same_real(fa: tuple, fb: tuple, tol: _Tol) -> bool:
    a, b = fa[1], fb[1]
    if a == b:                                        # exact for ints, floats and fractions
        return True
    if (fa[2] and fb[2]) or tol.zero:                 # two integers: exact, tol does not apply
        return False
    return tol.infinite or abs(Fraction(a) - Fraction(b)) <= tol.exact


def _level(x: Any, kind: str) -> Any:
    """The items one level down: a list or tuple itself; an array's rows, or its elements when it is 1-D."""
    if kind != "array":
        return x
    return _array_items(x) if x.ndim == 1 else list(x)


def _same_seq(fa: tuple, fb: tuple, tol: _Tol, fast: bool) -> bool:
    ka, xa, kb, xb = fa[1], fa[2], fb[1], fb[2]
    if ka != kb and ka != "array" and kb != "array":
        return False                                  # a list never equals a tuple
    if fast:
        result = _fast_same(xa, ka, xb, kb, tol)
        if result is not None:
            return result
    if ka == "array" and kb == "array":
        if xa.shape == xb.shape:
            return all(_same(u, v, tol, fast) for u, v in zip(_array_items(xa), _array_items(xb)))
        if xa.dtype.kind != "O" and xb.dtype.kind != "O":
            return False                              # elements are scalars: the shapes must match
        # an object array holds its items as they are (a list item may match a row): level by level
    n = len(xa)
    if n != len(xb):
        return False
    if n == 0:
        # two empty levels: an array of shape (0, k) has a level below, which a list or tuple does not have
        if ka == "array" and kb == "array":
            return xa.shape == xb.shape
        return (ka != "array" or xa.ndim == 1) and (kb != "array" or xb.ndim == 1)
    return all(_same(u, v, tol, fast) for u, v in zip(_level(xa, ka), _level(xb, kb)))


def _key(k: Any) -> Any:
    """A canonical hash key, or None when equality requires a pairwise comparison."""
    f = _form(k)
    tag = f[0]
    if tag == "real":
        return ("real", f[1])                         # 1, 1.0 and Fraction(1) are one key
    if tag == "seq":
        if f[1] == "array":
            # Nested item tuples lose trailing dimensions after an empty axis.
            # Use the shape-aware sequence comparator for array keys.
            return None
        items = tuple(map(_key, _level(f[2], f[1])))
        return None if any(item is None for item in items) else ("seq", f[1], items)
    if tag == "never":
        return ("never", object())                    # equal to no other key
    if tag in ("map", "other"):
        return None
    return f


def _same_map(a: Any, b: Any, tol: _Tol, fast: bool) -> bool:
    if len(a) != len(b):
        return False
    ea, eb = list(a.items()), list(b.items())
    ka, kb = [_key(k) for k, _ in ea], [_key(k) for k, _ in eb]
    if None not in ka and None not in kb:
        ia = dict(zip(ka, (v for _, v in ea)))
        ib = dict(zip(kb, (v for _, v in eb)))
        if len(ia) == len(ea) and len(ib) == len(eb):
            return ia.keys() == ib.keys() and all(_same(v, ib[k], tol, fast) for k, v in ia.items())
    # Dict lookup can accept one direction of custom equality. Compare such
    # keys by the payload contract in both directions, with no tolerance.
    # Canonical collisions also require a one-to-one assignment of entries.
    exact = _tolerance(0)
    candidates = [[j for j, (key_b, vb) in enumerate(eb)
                   if _same(key_a, key_b, exact, fast) and _same(va, vb, tol, fast)] for key_a, va in ea]
    left_match = [-1] * len(ea)
    right_match = [-1] * len(eb)
    for start in range(len(ea)):
        pending = [start]
        parent = {}
        while pending:
            left = pending.pop()
            for right in candidates[left]:
                if right in parent:
                    continue
                parent[right] = left
                if right_match[right] == -1:
                    break
                pending.append(right_match[right])
            else:
                continue
            # Follow the augmenting path back to the unmatched start.
            while right != -1:
                left = parent[right]
                right_match[right] = left
                right, left_match[left] = left_match[left], right
            break
        else:
            return False
    return True


def _same(a: Any, b: Any, tol: _Tol, fast: bool = True) -> bool:
    """``a`` and ``b`` are equal by the rules of :func:`payload_diff`; ``fast=False`` is the exact comparison alone."""
    fa, fb = _form(a), _form(b)
    kind = fa[0]
    if kind != fb[0] or kind == "never":
        return False
    if kind == "seq":
        return _same_seq(fa, fb, tol, fast)
    if kind == "real":
        return _same_real(fa, fb, tol)
    if kind == "map":
        return _same_map(fa[1], fb[1], tol, fast)
    if kind == "other":
        return _strict_eq(fa[1], fb[1])
    return fa == fb


# -- fast path: numeric arrays and lists with numpy -----------------------------------------------------

_GROUP = {"b": "b", "i": "r", "u": "r", "f": "r", "c": "c", "M": "M", "m": "m", "U": "U", "S": "S"}
_BAND = 2.0 ** -51                    # 4 units of float64 rounding (see _floats_close)
_TINY = 2.0 ** -1073                  # 2 subnormal steps
_INT_SLACK = 2.0 ** -41               # 2**12 units of float64 rounding of 1: the error terms of a rounded integer
_I64_MAX = 2 ** 63 - 1
_TIME = object()                      # list leaves that are datetime64 or timedelta64 scalars (see _fast_array)
_DTYPE = operator.attrgetter("dtype")
_AS = {"W": 604800 * 10 ** 18, "D": 86400 * 10 ** 18, "h": 3600 * 10 ** 18, "m": 60 * 10 ** 18,
       "s": 10 ** 18, "ms": 10 ** 15, "us": 10 ** 12, "ns": 10 ** 9, "ps": 10 ** 6, "fs": 10 ** 3, "as": 1}
_CALENDAR_SPAN = 2 ** 54              # years or months a datetime64 count may hold for the int64 calendar
_extended: list = []                  # [bool], once known: long double compares exactly (see _extended_exact)


def _extended_exact(np: Any) -> bool:
    """numpy's long double is an IEEE extended or quadruple float.

    Its 64 or more significand bits hold every float64 and every 64-bit
    integer, so numpy's ``==`` on long double arrays (and on a long double
    array against a float64 or 64-bit integer array, which numpy converts to
    long double first) is exact. A double-double long double is not one.
    """
    if not _extended:
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            info = np.finfo(np.longdouble)
        _extended.append(bool(info.nexp == 15 and info.nmant >= 63))
    return _extended[0]


def _scan(x: Any) -> Any:
    """(container type of each level, shape, leaf types) of a regular nested list or tuple; None when ragged.

    More than 32 levels (more than a numpy array has, or a list that contains
    itself) is None too.
    """
    levels, shape, items = [type(x)], [len(x)], [x]
    while len(shape) <= 32:
        types: set = set()
        for c in items:
            types.update(map(type, c))
        if len(types) == 1 and (list in types or tuple in types):
            levels.append(types.pop())
            items = [v for c in items for v in c]
            lengths = set(map(len, items))
            if len(lengths) != 1:
                return None
            shape.append(lengths.pop())
            continue
        return levels, tuple(shape), types
    return None


def _leaf_dtype(leaves: set, np: Any) -> Any:
    """A dtype that holds list leaves of these types without loss; ``int`` for Python ints, ``_TIME`` for
    datetime64 or timedelta64 scalars (their unit decides); None when none does."""
    if not leaves or leaves <= {float, np.float64, np.float32, np.float16}:
        return np.float64                             # every float16, float32 and float64 is a float64
    if leaves <= {bool, np.bool_}:
        return np.bool_
    if leaves <= {complex, np.complex128, np.complex64}:
        return np.complex128
    if len(leaves) == 1:
        (t,) = leaves
        if t is int:
            return int
        if issubclass(t, (np.datetime64, np.timedelta64)):   # before np.integer: numpy makes timedelta64 one
            return _TIME
        if issubclass(t, np.integer):
            return np.dtype(t)
        if issubclass(t, np.floating) and (np.dtype(t).itemsize <= 8 or _extended_exact(np)):
            return np.dtype(t)                        # one long double type, as its arrays (see _fast_array)
    return None


_JOIN_FROM = 1000                     # numpy's dtype == can join a time unit to another only from this multiple up
_EQ_UNITS = 3                         # units told apart by dtype ==, one pass each (see _Units.of)
_UNIT_CHUNK = 4096                    # list leaves read per step when their units are told apart (see _Units.of)
_NAT_FIRST = 128                      # time leaves from which a list's counts are searched for NaT at once (_Units.of)
_NAT_BYTES = _NAT.to_bytes(8, sys.byteorder, signed=True)    # NaT as a time scalar stores its count
_TOP = 7 if sys.byteorder == "little" else 0      # where the top byte of a stored count is (NaT's is 0x80)
_WITH_NAT = object()                  # time leaves of which one is NaT: the sequence equals nothing (see _Units.of)


class _Units(NamedTuple):
    """List leaves that are datetime64 (or timedelta64) scalars, read without any conversion.

    ``counts`` holds each leaf's int64 count as the scalar stores it, in its
    own unit, and ``codes`` the index of that unit in ``units`` (flat, in
    leaf order; None for one unit). No unit change is made, so nothing can
    overflow or round here: numpy's own conversion of a scalar to another
    unit can wrap (``2**62`` seconds read as ``M8[1000ms]``). :func:`_units_compare`
    compares the leaves unit pair by unit pair.
    """

    shape: tuple
    codes: Any
    counts: Any
    units: list

    @classmethod
    def of(cls, flat: Sequence, shape: tuple, np: Any) -> Any:
        """The leaves ``flat``; ``_WITH_NAT`` when one is NaT (see below); None for more than 16 units, or
        scalars that do not store 8 bytes each.

        A NaT, in any unit or none, equals nothing (:func:`_numpy_scalar_form`),
        so leaves of which one is NaT equal no value; they are found before
        any unit is read. A first leaf that is NaT is found by its stored
        bytes before any other leaf is read. Else the stored counts are
        searched for NaT: for ``_NAT_FIRST`` or more leaves by one array pass
        (short against reading each unit); for fewer, the array pass is made
        only when the top byte of some count is NaT's (a byte search, shorter
        than the array pass for a few leaves).

        The unit of the first leaf is matched with numpy's dtype ``==``, one
        pass; leaves in that one unit give ``codes`` None. That alone is not
        exact in general: numpy 1.26 to 2.5 give ``u == v`` also when ``u``'s
        base is ``k`` (1 to 3) steps finer than ``v``'s and ``u``'s multiple
        divided by ``v``'s, rounded down, is ``1000**k`` (so
        ``M8[2001ms] == M8[2s]``, in that order only). A ``u`` with a
        multiple below 1000 is never such a ``u``, so ``u == v`` then holds
        only for ``v == u`` exactly; for a larger multiple ``v == u`` is
        checked too (both hold only for one unit). Later numpy gives ``==``
        for units of exactly one length, and a count read as stored then
        means the same time in either unit. Else the leaves are read in
        steps of ``_UNIT_CHUNK`` (:func:`_unit_step`): each leaf's dtype is
        read once, leaves in the first three units are matched in the same
        way, one pass per unit over the dtypes left, and leaves in other
        units by ``np.datetime_data``: exact, and stopped at the 17th unit.
        """
        n = len(flat)
        if b"".join(flat[:1]) == _NAT_BYTES:
            return _WITH_NAT                          # a NaT first: no other leaf is read
        raw = b"".join(flat)                          # each scalar's stored count (native byte order)
        if len(raw) != 8 * n:
            return None
        counts = np.frombuffer(raw, dtype=np.int64)
        if (n >= _NAT_FIRST or b"\x80" in raw[_TOP::8]) and counts.min() == _NAT:    # the least int64 is NaT
            return _WITH_NAT
        unit = flat[0].dtype
        if all(map(unit.__eq__, map(_DTYPE, flat))) and (
                np.datetime_data(unit)[1] < _JOIN_FROM or all(map(operator.eq, map(_DTYPE, flat), repeat(unit)))):
            return cls(shape, None, counts, [unit])   # one unit, the common case
        codes = np.empty(n, dtype=np.intp)
        units: list = []
        found: dict = {}                              # np.datetime_data of a unit past the first ones -> its index
        for start in range(0, n, _UNIT_CHUNK):        # in steps: a 17th unit stops the reading at once
            if not _unit_step(flat[start:start + _UNIT_CHUNK], start, codes, units, found, np):
                return None
        return cls(shape, codes, counts, units)


def _unit_step(part: Sequence, start: int, codes: Any, units: list, found: dict, np: Any) -> bool:
    """The unit codes of the time leaves ``part``, written to ``codes`` from ``start``; False at a 17th unit.

    Each leaf's dtype is read once. Leaves are matched to each of the first
    ``_EQ_UNITS`` units by numpy's dtype ``==``, one pass over the dtypes
    left per unit (both directions for a multiple of 1000 or more: see
    :meth:`_Units.of`); while there are fewer such units, the first leaf
    left starts the next one. Leaves in none of them are matched by
    ``np.datetime_data`` (``found``); a new unit is appended to ``units``.
    """
    dtypes = list(map(_DTYPE, part))
    rest = np.arange(start, start + len(dtypes))     # where the leaves whose unit is still to be found are
    for k in range(_EQ_UNITS):
        if k == len(units):
            units.append(dtypes[0])
        unit = units[k]
        mine = np.fromiter(map(unit.__eq__, dtypes), bool, len(dtypes))
        if np.datetime_data(unit)[1] >= _JOIN_FROM:   # == can join: both directions hold for one unit only
            mine &= np.fromiter(map(operator.eq, dtypes, repeat(unit)), bool, len(dtypes))
        codes[rest[mine]] = k
        if mine.all():
            return True
        if mine.any():
            other = ~mine
            rest = rest[other]
            dtypes = list(compress(dtypes, other.tolist()))
    keys = list(map(np.datetime_data, dtypes))
    for key in dict.fromkeys(keys):
        if key not in found:
            if len(units) == 16:
                return False
            found[key] = len(units)
            units.append(dtypes[keys.index(key)])
    codes[rest] = np.fromiter(map(found.__getitem__, keys), np.intp, len(keys))
    return True


def _units_compare(x: Any, y: Any, tol: _Tol, np: Any) -> Optional[bool]:
    """Two fast-path values of one kind of leaf, at least one :class:`_Units`, compared unit pair by unit pair.

    The leaves of each pair of units (one from each side) are compared by
    :func:`_fast_compare`, which is exact. The sequences are equal when every
    leaf is, so one pair that differs decides ``False``; otherwise a pair that
    the exact comparison must decide gives None.
    """
    if x.shape != y.shape:
        return False

    def parts(v: Any) -> tuple:
        if type(v) is _Units:
            return v.codes, v.counts, v.units
        flat = v.reshape(-1)
        return np.zeros(flat.size, dtype=np.intp), flat, [None]       # an array: one part, its values as they are

    (cx, vx, ux), (cy, vy, uy) = parts(x), parts(y)
    pair = cx * len(uy) + cy
    decided = True
    for p in np.flatnonzero(np.bincount(pair)).tolist():      # the unit pairs that occur
        i, j = divmod(p, len(uy))
        at = pair == p
        a, b = vx[at], vy[at]
        result = _fast_compare(a if ux[i] is None else a.view(ux[i]), b if uy[j] is None else b.view(uy[j]), tol, np)
        if result is False:
            return False
        decided = decided and result is not None
    return True if decided else None


def _fast_array(x: Any, kind: str, np: Any) -> tuple:
    """``(array, list levels)`` for the fast path, or ``(None, None)`` when it does not apply.

    An array qualifies when it holds bools, integers, floats, complex numbers,
    datetimes, timedeltas, strings or bytes; a float wider than 64 bits only
    where numpy compares it exactly (:func:`_extended_exact`). An array in a
    non-native byte order is converted to the native one first, so its values
    can be read as int64 counts. A list or tuple qualifies when it is regular
    (no ragged level), every level is a list or every level is a tuple, and
    its leaves convert to an array without loss (all floats of up to 64 bits,
    all long doubles where their arrays qualify, all bools, all complex
    numbers, all Python ints of one 64-bit integer range, all numpy integers
    of one type, or all datetime64 or all timedelta64 scalars), so a bool
    among numbers or an integer mixed with floats is left to the exact
    comparison. Datetime64 or timedelta64 leaves in several units give a
    :class:`_Units` instead of an array (at most 16 units), and leaves of
    which one is NaT give ``_WITH_NAT``.
    """
    if kind == "array":
        dtype = x.dtype
        if dtype.kind not in _GROUP or (dtype.kind == "f" and dtype.itemsize > 8 and not _extended_exact(np)):
            return None, None
        return (x if dtype.isnative else x.astype(dtype.newbyteorder("="))), None
    if type(x) is not list and type(x) is not tuple:
        return None, None
    scanned = _scan(x)
    if scanned is None:
        return None, None
    levels, shape, leaves = scanned
    dtype = _leaf_dtype(leaves, np)
    if dtype is None:
        return None, None

    def leaves_in_order() -> Any:
        flat = x
        for _ in range(len(shape) - 1):
            flat = chain.from_iterable(flat)
        return flat

    n = math.prod(shape)
    try:
        if dtype is int:
            try:
                arr = np.fromiter(leaves_in_order(), np.int64, n)
            except OverflowError:                     # beyond int64: uint64 when every int fits it
                arr = np.asarray(x)
                if arr.dtype.kind not in "iu":
                    return None, None
        elif dtype is _TIME:
            flat = x if len(shape) == 1 else list(leaves_in_order())
            units = _Units.of(flat, shape, np)        # each count as stored, in its own unit
            if units is None:
                return None, None
            if units is _WITH_NAT or units.codes is not None:
                return units, levels
            arr = units.counts.view(units.units[0])   # one unit: the counts as they are
        else:
            arr = np.fromiter(leaves_in_order(), dtype, n)
    except (TypeError, ValueError, OverflowError):
        return None, None
    return arr.reshape(shape), levels


def _ints_equal(x: Any, y: Any, np: Any) -> bool:
    """Two integer arrays of one shape are equal exactly."""
    if "i" in (x.dtype.kind, y.dtype.kind) and np.dtype(np.uint64) in (x.dtype, y.dtype):
        s, u = (x, y) if y.dtype.kind == "u" else (y, x)   # uint64 and a signed type: no common integer type
        return not bool((s < 0).any()) and bool(np.array_equal(s.astype(np.uint64), u))
    return bool(np.array_equal(x, y))                 # one common integer type holds both exactly


def _int_float_equal(i: Any, f: Any, np: Any) -> Any:
    """Element by element: an integer equals a float exactly (no rounding of either)."""
    f = f.astype(np.float64, copy=False)
    eq = f == i.astype(np.float64)                    # NaN and infinities equal no integer
    if i.dtype.itemsize < 8 or not eq.any():
        return eq                                     # integers of up to 32 bits are exact in a float64
    # fl(i) == f: f is integral and |f| <= 2**64; confirm in the integer type
    eq &= f < (2.0 ** 63 if i.dtype.kind == "i" else 2.0 ** 64)
    eq &= np.where(eq, f, 0.0).astype(i.dtype) == i
    return eq


def _floats_equal(x: Any, y: Any, np: Any) -> bool:
    """Two float arrays of one shape are equal exactly; NaN equals NaN.

    numpy's float ``==`` is exact, also between two widths: it converts the
    narrower float to the wider one, which holds it exactly.
    """
    eq = x == y
    if eq.all():
        return True
    ne = ~eq
    return bool(np.all(np.isnan(x[ne]) & np.isnan(y[ne])))


def _rounding(v: Any, vf: Any, np: Any) -> Any:
    """``v - vf`` exactly, as a float64 array: what converting the 64-bit integer array ``v`` to ``vf`` rounded.

    Above ``2**53`` a float64 rounds a 64-bit integer by at most ``2**10``, so
    the error itself is exact in a float64. It is computed in the integer
    type: ``vf`` is an integer value and converts back exactly, except where it
    rounded up to ``2**63`` (``int64``) or ``2**64`` (``uint64``), which that
    type does not hold; there the error is ``v - 2**63`` or ``v - 2**64``.
    """
    signed = v.dtype.kind == "i"
    over = vf >= (2.0 ** 63 if signed else 2.0 ** 64)
    wrap = bool(over.any())
    err = v - (np.where(over, 0.0, vf) if wrap else vf).astype(v.dtype)   # small, or right modulo 2**64 (uint64)
    if not signed:
        err = err.view(np.int64)
    if wrap:
        err = np.where(over, (v - 2 ** 62) - 2 ** 62 if signed else -((~v).view(np.int64) + 1), err)
    return err.astype(np.float64)


def _floats_close(x: Any, y: Any, tol: _Tol, np: Any) -> Optional[bool]:
    """Two real arrays of one shape (at least one of floats) are within ``tol > 0``, decided exactly.

    Floats of up to 64 bits convert to float64 exactly, and so do integers of
    at most ``2**53``. The float64 difference ``d`` of an element differs from
    the exact difference ``D`` by at most ``u * |D|`` (``u = 2**-53``, one
    rounding), plus ``u * |v|`` for a 64-bit integer ``v`` beyond ``2**53``
    (rounded once when converted). The float64 ``tol`` differs from the exact
    one by at most ``u * tol``, or half a subnormal step. An element whose
    ``|d - tol|`` is within those bounds (with margin) is near ``tol``; any
    other element is decided by ``d <= tol``, which then gives the exact
    result. When large integers put elements near ``tol``, their exact rounding
    errors (:func:`_rounding`, at most ``2**10``) are added back,
    ``d = |(vf - f) + e|``, which narrows the bound to
    ``u * (2 * |D| + 3 * 2**10)``. The elements still near ``tol`` are decided
    again exactly (:func:`_near_within`).
    """
    wide = tol.infinite or tol.exact >= 2 ** 1025      # wider than any two finite values here can differ
    if not wide and tol.t64 == _INF:
        return None                                   # a finite tol beyond the float range: exact comparison
    with np.errstate(over="ignore", invalid="ignore"):
        xf, yf = x.astype(np.float64, copy=False), y.astype(np.float64, copy=False)
        d = np.subtract(xf, yf)
        np.abs(d, out=d)
        if not np.isfinite(d).all():                  # a NaN or an infinity among the values, or an overflow
            finite = np.isfinite(xf) & np.isfinite(yf)
            a, b = xf[~finite], yf[~finite]           # NaN equals NaN; an infinity only the same infinity
            if not np.all((a == b) | (np.isnan(a) & np.isnan(b))):
                return False
            x, y, xf, yf, d = x[finite], y[finite], xf[finite], yf[finite], d[finite]
        if wide:
            return True                               # two finite numbers are within an infinite tol
        t = tol.t64
        side = 1 if x.dtype.kind in "iu" and x.dtype.itemsize == 8 else -1 if (
            y.dtype.kind in "iu" and y.dtype.itemsize == 8) else 0    # a 64-bit integer side (int-int never here)
        v, vf = (x, xf) if side == 1 else (y, yf)
        rounded = side != 0 and v.size and (vf.max() >= 2.0 ** 53 or vf.min() <= -2.0 ** 53)   # |v| > 2**53 rounds
        ok = d <= t
        scale = d + t
        if rounded:
            scale += np.abs(vf)
        scale *= _BAND
        scale += _TINY
        near = np.abs(d - t) <= scale
        if rounded and near.any():                    # add back the rounding of the integers: a narrow band
            d = np.subtract(xf, yf)
            d += side * _rounding(v, vf, np)
            np.abs(d, out=d)
            ok = d <= t
            scale = d + t
            scale *= _BAND
            scale += _TINY + _INT_SLACK
            near = np.abs(d - t) <= scale
    if near.any():
        if not (ok | near).all():
            return False                              # an element is decided not within: the near ones cannot help
        idx = np.flatnonzero(near)
        ok = ok.reshape(-1)
        ok[idx] = _near_within(*(v.reshape(-1)[idx] for v in (x, y, xf, yf)), tol, np)
    return bool(ok.all())


def _two_sum(a: Any, b: Any) -> tuple:
    """``(s, e)`` with ``s = fl(a + b)`` and ``s + e == a + b`` exactly (an error-free sum of float64 arrays)."""
    s = a + b
    bb = s - a
    return s, (a - (s - bb)) + (b - bb)


def _near_within(x: Any, y: Any, xf: Any, yf: Any, tol: _Tol, np: Any) -> Any:
    """``|x - y| <= tol``, decided exactly element by element, for 1-D arrays of the elements near ``tol``.

    With a ``tol`` that is a float64 value, the exact difference ``D`` is
    written as ``s + e`` (:func:`_two_sum`), so ``s`` is ``D`` rounded and
    ``D <= tol`` exactly when ``s < tol``, or ``s == tol`` and ``e <= 0`` (and
    so for ``-tol``). Two floats give ``D = x - y`` directly. A 64-bit integer
    ``v`` against a float ``f`` is split first, both parts exact:
    ``v - f = (v - trunc(f)) - (f - trunc(f))``, an int64 difference ``K``
    and a fraction below 1; ``|K| > 2**53`` puts ``|D|`` beyond any
    ``tol < 2**52``. Elements not reached so (a ``tol`` such as ``1/3``, a
    float beyond ``2**63``, a ``uint64`` above ``2**63``) are decided with
    fractions.
    """
    t = tol.t64
    ok = np.zeros(x.shape, dtype=bool)
    rest = np.ones(x.shape, dtype=bool)
    if Fraction(t) == tol.exact:                      # tol is a float64 value
        if x.dtype.kind in "iu" and x.dtype.itemsize == 8:
            iv, f, flip = x, yf, False
        elif y.dtype.kind in "iu" and y.dtype.itemsize == 8:
            iv, f, flip = y, xf, True                 # D = x - y = -(v - f)
        else:
            iv = f = flip = None
        with np.errstate(over="ignore", invalid="ignore"):
            if iv is None:                            # floats of up to 64 bits, held exactly by xf and yf
                s, e = _two_sum(xf, -yf)
                done = np.isfinite(s)
            else:
                whole = np.trunc(f)
                usable = np.abs(f) < 2.0 ** 63
                if iv.dtype.kind == "u":
                    usable &= iv < 2 ** 63
                    iv = iv.view(np.int64)
                w = np.where(usable, whole, 0.0).astype(np.int64)
                k = iv - w                            # K = v - trunc(f), exact unless it wraps (|K| >= 2**63)
                far = usable & ((((iv ^ w) & (iv ^ k)) < 0) | (k > 2 ** 53) | (k < -(2 ** 53)))
                done = usable & ~far
                s, e = _two_sum(np.where(done, k, 0).astype(np.float64), whole - f)   # K - frac(f)
                if flip:
                    s, e = -s, -e
                if t < 2.0 ** 52:                     # |D| > |K| - 1 >= 2**53 > tol: not within (ok stays False)
                    rest &= ~far
            le = (s < t) | ((s == t) & (e <= 0))      # D <= tol
            ge = (s > -t) | ((s == -t) & (e >= 0))    # D >= -tol
        ok[done] = (le & ge)[done]
        rest &= ~done
    if rest.any():
        r = np.flatnonzero(rest)
        # exact Python ints and floats: float() of a float of up to 64 bits is exact
        xs, ys = ((v[r].tolist() if v.dtype.kind in "iu" else map(float, vf[r].tolist())) for v, vf in ((x, xf), (y, yf)))
        ok[r] = [abs(Fraction(a) - Fraction(b)) <= tol.exact for a, b in zip(xs, ys)]
    return ok


def _fast_compare(x: Any, y: Any, tol: _Tol, np: Any) -> Optional[bool]:
    """Two fast-path arrays compared by the payload rules; None when the exact comparison must decide."""
    if x.shape != y.shape:
        return False
    if x.size == 0:
        return True
    kx, ky = x.dtype.kind, y.dtype.kind
    group = _GROUP[kx]
    if group != _GROUP[ky]:
        return False                                  # no element of one kind equals one of another
    if group == "r":
        if kx in "iu" and ky in "iu":
            return _ints_equal(x, y, np)              # two integers: exact, tol does not apply
        if (kx == "f" and x.dtype.itemsize > 8) or (ky == "f" and y.dtype.itemsize > 8):
            if not tol.zero:
                return None                           # extended precision within a tol: exact comparison
            if kx in "iu" or ky in "iu":              # numpy converts the integers to long double: exact
                return bool(np.all(x == y))           # (NaN and infinities equal no integer)
            return _floats_equal(x, y, np)
        if tol.zero:
            if kx in "iu":
                return bool(_int_float_equal(x, y, np).all())
            if ky in "iu":
                return bool(_int_float_equal(y, x, np).all())
            return _floats_equal(x, y, np)
        return _floats_close(x, y, tol, np)
    if group in "Mm":
        if np.datetime_data(x.dtype) != np.datetime_data(y.dtype):
            return _times_equal(x, y, np)             # two units (numpy's dtype == can join two: see _Units.of)
        xi, yi = x.view(np.int64), y.view(np.int64)   # native byte order (see _fast_array)
        return bool((xi == yi).all() and xi.min() != _NAT)    # NaT (the least int64) equals nothing
    return bool(np.array_equal(x, y))                 # bools, complex numbers, strings, bytes: exact ==


def _calendar_days(counts: Any, nat: Any, unit: str, mult: int, np: Any) -> Any:
    """Days since 1970-01-01 of datetime64 counts of years or months, or None when a count is too large.

    The proleptic Gregorian calendar of :func:`_days_from_civil`, on int64
    arrays: counts of at most ``2**54`` years or months keep every step below
    the int64 range. NaT counts are left out (their days are not used).
    """
    c = np.where(nat, 0, counts) if nat.any() else counts
    if max(-int(c.min()), int(c.max())) > _CALENDAR_SPAN // mult:
        return None
    n = c * np.int64(mult)
    if unit == "Y":                                   # January 1: in the year before, counted from March
        y = n + 1969
        doy = 306
    else:
        q = np.floor_divide(n, 12)
        m = n - 12 * q + 1                            # the month, 1 to 12
        y = q + 1970 - (m <= 2)
        doy = (153 * np.where(m > 2, m - 3, m + 9) + 2) // 5
    era = np.floor_divide(y, 400)
    yoe = y - 400 * era
    return era * 146097 + yoe * 365 + yoe // 4 - yoe // 100 + doy - 719468


def _multiples_equal(cx: Any, fx: int, cy: Any, fy: int, nat: Any, np: Any) -> bool:
    """``cx * fx == cy * fy`` for every element, exactly in int64; never at a NaT position.

    When the counts are small enough that neither product can leave the int64
    range (checked on the largest count), both sides are scaled to the finer
    unit and compared. Otherwise, as ``fx`` and ``fy`` are positive and
    coprime, the products are equal exactly when ``fy`` divides ``cx``, ``fx``
    divides ``cy`` and ``cx / fy == cy / fx``: no product is formed, so
    nothing can overflow. A factor beyond the int64 range has no multiple in
    it but 0.
    """
    has_nat = bool(nat.any())
    if fx > _I64_MAX or fy > _I64_MAX:
        eq = (cx == 0) & (cy == 0)
    else:
        if has_nat:
            cx, cy = np.where(nat, 0, cx), np.where(nat, 0, cy)   # NaT counts: never equal (masked below)
        if (max(-int(cx.min()), int(cx.max())) <= _I64_MAX // fx
                and max(-int(cy.min()), int(cy.max())) <= _I64_MAX // fy):
            eq = (cx if fx == 1 else cx * np.int64(fx)) == (cy if fy == 1 else cy * np.int64(fy))
        else:
            eq = (cx if fy == 1 else cx // np.int64(fy)) == (cy if fx == 1 else cy // np.int64(fx))
            if fy != 1:
                eq &= cx % np.int64(fy) == 0
            if fx != 1:
                eq &= cy % np.int64(fx) == 0
    return bool(np.all(eq & ~nat)) if has_nat else bool(eq.all())


def _times_equal(x: Any, y: Any, np: Any) -> Optional[bool]:
    """Two datetime64 (or two timedelta64) arrays of one shape in two units, compared exactly in int64.

    Every unit from weeks to attoseconds is a whole number of attoseconds, and
    two counts are compared as multiples of those lengths
    (:func:`_multiples_equal`). Datetime64 counts of years and months are
    compared in months when both units are years or months; against another
    unit they are first turned into days by the calendar. A timedelta64 in
    years or months equals only one in the same calendar unit (in whole years
    or months); against any other duration every element differs. A value
    in the generic unit equals no value in a unit (:func:`_form`), and NaT
    nothing, so a side in the generic unit differs. None (the exact
    comparison decides) for a calendar count beyond ``2**54`` against a unit
    of fixed length.
    """
    (ux, mx), (uy, my) = np.datetime_data(x.dtype), np.datetime_data(y.dtype)
    if ux == "generic" or uy == "generic":
        return False                                  # the other side has a unit (the units differ)
    cx, cy = x.view(np.int64), y.view(np.int64)
    nx, ny = cx == _NAT, cy == _NAT
    calendar = ("Y", "M")
    if x.dtype.kind == "m":
        if ux in calendar or uy in calendar:
            if ux != uy:
                return False                          # years, months and fixed lengths never equal each other
            sx, sy = mx, my
        else:
            sx, sy = mx * _AS[ux], my * _AS[uy]
    elif ux in calendar and uy in calendar:           # two instants in years or months: counted in months
        sx, sy = mx * (12 if ux == "Y" else 1), my * (12 if uy == "Y" else 1)
    else:
        if ux in calendar:
            cx, ux, mx = _calendar_days(cx, nx, ux, mx, np), "D", 1
        if uy in calendar:
            cy, uy, my = _calendar_days(cy, ny, uy, my, np), "D", 1
        if cx is None or cy is None:
            return None
        sx, sy = mx * _AS[ux], my * _AS[uy]
    g = math.gcd(sx, sy)
    return _multiples_equal(cx, sx // g, cy, sy // g, nx | ny, np)


def _fast_same(xa: Any, ka: str, xb: Any, kb: str, tol: _Tol) -> Optional[bool]:
    """Two sequences compared with numpy when both qualify (see :func:`_fast_array`); else None."""
    np = sys.modules.get("numpy")
    if np is None:
        return None
    x, lx = _fast_array(xa, ka, np)
    if x is None:
        return None
    if x is _WITH_NAT:
        return False                                  # a NaT leaf: equal to nothing
    y, ly = _fast_array(xb, kb, np)
    if y is _WITH_NAT:
        return False
    if y is None or (lx is not None and ly is not None and lx != ly):
        return None                                   # a list level against a tuple level: exact comparison
    if type(x) is _Units or type(y) is _Units:
        return _units_compare(x, y, tol, np)
    return _fast_compare(x, y, tol, np)


def payload_diff(reference: Any, derived: Any, fields: Sequence[str], tol: float = 0.0) -> dict:
    """The compared fields that differ: ``{field: [reference value, derived value]}``.

    A field one side does not have shows as :data:`ABSENT` and always differs.
    In a merged event entry, field paths start at the entry's payload.
    Two values are compared by kind, and values of two kinds never agree:

    - Bools (Python or numpy) equal only the same bool, never a number.
    - Real numbers (Python and numpy integers and floats, and
      :class:`fractions.Fraction`) are compared by their exact values; no value
      is rounded to a float. Two integers are equal only when they are equal
      exactly (``tol`` does not apply). Any other two real numbers are equal
      when ``|a - b| <= tol``, computed exactly (so ``np.float32(0.1)``
      differs from ``0.1`` at ``tol=0``, and an integer above ``2**53``
      differs from its float). NaN equals NaN. An infinity equals only the
      infinity of the same sign, for every ``tol``; two finite numbers are
      always within ``tol=inf``.
    - Complex numbers (Python or numpy) and :class:`decimal.Decimal` values
      are one kind, compared by exact value (``Decimal("1")`` equals
      ``complex(1)``; ``Decimal("0.1")`` does not equal ``complex(0.1)``).
      ``tol`` does not apply, a value with a NaN part equals nothing, and none
      equals a real number.
    - Instants: numpy datetime64 values and Python ``datetime`` and ``date``
      objects are one kind, compared as exact seconds since 1970-01-01 (a
      date is its midnight). Every unit is converted exactly, years and months
      by the proleptic Gregorian calendar, so no pair of units can overflow
      or wrap, and ``tol`` does not apply. A timezone-aware datetime is taken in UTC and equals only an
      aware datetime of the same instant. A datetime64 without a unit (numpy's
      generic unit) has no instant: it equals only a datetime64 without a
      unit with the same count. NaT equals nothing, NaT included.
    - Durations: numpy timedelta64 values and Python ``timedelta`` objects are
      one kind, compared as exact seconds (``tol`` does not apply). A timedelta64 in years or months
      (unit ``Y`` or ``M``, or a multiple of one) has no length in seconds: it
      equals only a timedelta64 in the same unit with the same count of whole
      years or months (``timedelta64(1, "Y")`` equals neither
      ``timedelta64(12, "M")`` nor ``timedelta64(365, "D")``). A timedelta64
      without a unit equals only one without a unit and with the same count.
      NaT equals nothing.
    - Strings (``str`` and numpy ``str_``) equal only strings, and bytes only
      bytes, by value. ``None`` equals only ``None``.
    - Lists, tuples and numpy arrays are equal when their shapes match and
      their items are equal by these rules, at any depth. A list never equals
      a tuple; an array may equal either. An n-d array is a nested sequence of
      its rows, a 0-d array is its scalar, an object array holds its items as
      they are, and a masked element of a masked array is ``None``. A scalar
      never equals a sequence, not even a sequence of one item.
    - Mappings (``dict`` and any other :class:`collections.abc.Mapping`) are
      equal when their keys match one to one and the values of matching keys
      are equal. Keys follow these rules without ``tol``.
    - Two values of any other type are equal when ``a == b`` and ``b == a``
      each give a single bool ``True``; any other result (an array from
      broadcasting, an exception) differs.

    ``tol`` is a real number ``>= 0``: an integer of any size, a float
    (``inf`` included) or a fraction, also as a numpy scalar or 0-d array.
    A bool, NaN, a negative number, a complex number, a Decimal, a timedelta
    or a string raises ``ValueError``.

    No pair of payloads makes payload_diff raise: a value that cannot be
    compared (a list that contains itself) differs. Numeric arrays and lists
    are compared with vectorized numpy operations that give the same results.
    """
    t = _tolerance(tol)
    diff = {}
    for name in fields:
        a, b = _field(reference, name), _field(derived, name)
        if a is _MISSING or b is _MISSING or not _payload_same(a, b, t):
            diff[name] = [ABSENT if a is _MISSING else a, ABSENT if b is _MISSING else b]
    return diff


def _payload_same(a: Any, b: Any, tol: _Tol) -> bool:
    try:
        return _same(a, b, tol)
    except Exception:                                 # a value that cannot be compared differs
        return False


def pair_events(reference: EventList, derived: EventList, rule: Rule = Rule(), kind: str = "") -> list[Pair]:
    """Pair events in timestamp order. Fraction and extended-precision timestamps keep exact seconds in the pair and its delta."""
    ref, der = _events(reference), _events(derived)
    latency = _finite_float(rule.latency, "Rule.latency")
    window = _finite_float(rule.tol, "Rule.tol") + _finite_float(rule.eps, "Rule.eps")
    pairs = []
    for k in range(max(len(ref), len(der))):
        if k >= len(der):
            t, p = ref[k]
            pairs.append(Pair(kind, k, t, None, None, MISSING_DERIVED, {}, p, None))
            continue
        if k >= len(ref):
            t, p = der[k]
            pairs.append(Pair(kind, k, None, t, None, MISSING_REFERENCE, {}, None, p))
            continue
        (rt, rp), (dtime, dp) = ref[k], der[k]
        if isinstance(rt, Fraction) or isinstance(dtime, Fraction):
            dt = _exact_seconds(dtime) - _exact_seconds(rt)
            on_time = abs(dt - _exact_seconds(rule.latency)) <= _exact_seconds(rule.tol) + _exact_seconds(rule.eps)
        else:
            dt = dtime - rt
            on_time = abs(dt - latency) <= window
        diff = payload_diff(rp, dp, rule.fields, rule.field_tol)
        pairs.append(Pair(kind, k, rt, dtime, dt, AGREE if on_time and not diff else DIFFER, diff, rp, dp))
    return pairs


def align(reference: Mapping[str, EventList], derived: Mapping[str, EventList],
          rules: Union[Rule, Mapping[str, Rule], None] = None) -> list[Pair]:
    """Pair the events of every kind in ``reference`` or ``derived``, kind by kind.

    ``rules`` is one :class:`Rule` for every kind, or a mapping from kind to
    rule (a kind without a rule uses ``Rule()``: no latency, no tolerance).
    Kinds come in the order of ``reference``, then the kinds only ``derived`` has.
    """
    kinds = list(reference) + [kind for kind in derived if kind not in reference]
    out = []
    for kind in kinds:
        rule = rules if isinstance(rules, Rule) else (rules or {}).get(kind, Rule())
        out.extend(pair_events(reference.get(kind, ()), derived.get(kind, ()), rule, kind))
    return out


def summarize(pairs: Iterable[Pair], kinds: Optional[Iterable[str]] = None,
              blocked: Optional[Mapping[str, str]] = None) -> dict[str, KindSummary]:
    """Count the pairs of each kind and give its status.

    ``kinds`` lists kinds to report first (default: none); a listed kind
    without pairs has 0 events on both sides and is ``BLOCKED``. Every kind
    of ``pairs`` is reported too, listed or not, so no pair is dropped.
    ``blocked`` maps a kind to a reason it cannot be judged (for example, the
    reference was not recorded); such a kind is ``BLOCKED`` whatever its pairs.
    """
    pairs = list(pairs)
    names = list(dict.fromkeys(list(kinds or []) + [p.kind for p in pairs]))
    blocked = dict(blocked or {})
    for kind in blocked:
        if kind not in names:
            names.append(kind)
    out = {}
    for kind in names:
        mine = [p for p in pairs if p.kind == kind]
        count = {s: sum(p.status == s for p in mine) for s in (AGREE, DIFFER, MISSING_DERIVED, MISSING_REFERENCE)}
        n_ref = sum(p.reference_t is not None for p in mine)
        n_der = sum(p.derived_t is not None for p in mine)
        if kind in blocked:
            status, reason = BLOCKED, blocked[kind]
        elif count[DIFFER] or count[MISSING_DERIVED] or count[MISSING_REFERENCE]:
            status, reason = FAIL, ""
        elif n_ref == 0:
            status, reason = BLOCKED, "0 reference events"
        else:
            status, reason = AGREE, ""
        out[kind] = KindSummary(kind, n_ref, n_der, count[AGREE], count[DIFFER], count[MISSING_DERIVED],
                                count[MISSING_REFERENCE], status, reason)
    return out


def overall(summaries: Mapping[str, KindSummary]) -> str:
    """``FAIL`` if one kind fails; else ``BLOCKED`` if one kind is blocked or there is none; else ``AGREE``."""
    statuses = [s.status for s in summaries.values()]
    if FAIL in statuses:
        return FAIL
    if not statuses or BLOCKED in statuses:
        return BLOCKED
    return AGREE
