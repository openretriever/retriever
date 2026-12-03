"""Event alignment: pair a reference event list with a derived event list, kind by kind.

A check program that re-derives device transitions (a value switching on, a
count reaching a limit) from simulator inputs can compare them with the events a
reference run emitted. :func:`align` pairs the two lists of each kind in order
of occurrence: the k-th reference event with the k-th derived event. Each pair
gets a status:

- ``AGREE``: ``|dt - latency| <= tol`` (``dt = derived_t - reference_t``) and
  the compared payload fields are equal.
- ``DIFFER``: both events exist, but the time or a compared field is off.
- ``MISSING_DERIVED``: a reference event has no derived partner.
- ``MISSING_REFERENCE``: a derived event has no reference partner.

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
an ``Events`` list, or a plain list), an ``EventStream``, or a sequence of
bare times. Events are put in time order with a stable sort, so events at
equal times keep their given order and pair in that order.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import sys
import warnings
from fractions import Fraction
from numbers import Integral, Number, Rational, Real
from typing import Any, Iterable, Mapping, NamedTuple, Optional, Sequence, Union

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
ABSENT = "<absent>"  # a compared payload field that one side does not have


@dataclass(frozen=True)
class Rule:
    """How one kind is compared.

    ``latency``: the expected ``derived_t - reference_t`` in seconds.
    ``tol``: the allowed deviation from ``latency`` in seconds (inclusive).
    ``fields``: payload fields that must be equal; a dotted name reads a nested
    mapping (``"a.b"``). ``field_tol``: the allowed absolute difference of two
    numeric field values when at least one is a float (also element by element
    in numeric arrays); two integers must be equal exactly (see
    :func:`payload_diff`).
    ``eps``: float slack added to ``tol``. The four numbers must be finite
    real numbers and not bools.
    """

    latency: float = 0.0
    tol: float = 0.0
    fields: tuple[str, ...] = ()
    field_tol: float = 0.0
    eps: float = 1e-9

    def __post_init__(self) -> None:
        for name in ("latency", "tol", "field_tol", "eps"):
            value = getattr(self, name)
            if not _is_real(value) or not math.isfinite(float(value)):
                raise ValueError(f"Rule.{name} must be a finite real number, got {value!r}")
        if self.tol < 0 or self.field_tol < 0 or self.eps < 0:
            raise ValueError("Rule.tol, Rule.field_tol and Rule.eps must be >= 0")
        if isinstance(self.fields, str):
            raise TypeError("Rule.fields is a tuple of field names, not one string")


class Pair(NamedTuple):
    """One aligned pair: the k-th event of a kind on each side (``None`` where one side has none)."""

    kind: str
    k: int
    reference_t: Optional[float]
    derived_t: Optional[float]
    dt: Optional[float]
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


def _events(events: EventList) -> list[tuple[float, Any]]:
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
        t = _scalar(t)                                # a 0-d array is its scalar
        if not _is_real(t) or not math.isfinite(float(t)):
            raise ValueError(f"event time must be a finite real number, got {t!r}")
        out.append((float(t), payload))
    out.sort(key=lambda e: e[0])
    return out


def _field(payload: Any, name: str) -> Any:
    value = payload
    for part in name.split("."):
        if isinstance(value, Mapping) and part in value:
            value = value[part]
        else:
            return ABSENT
    return value


def _scalar(value: Any) -> Any:
    """A 0-d numpy array as its scalar (a numpy scalar, or the object it holds); other values unchanged.

    So a 0-d array follows exactly the rules of its scalar.
    """
    np = sys.modules.get("numpy")
    if np is not None and isinstance(value, np.ndarray) and value.ndim == 0:
        return value[()]
    return value


def _is_real(value: Any) -> bool:
    """A real number that is not a bool (Python and numpy integers and floats).

    A numpy timedelta64 is not one: numpy registers it as an integer type, but
    its value depends on its unit, so it is compared by ``==`` (unit aware).
    """
    if not isinstance(value, Real) or isinstance(value, bool):
        return False
    np = sys.modules.get("numpy")
    return np is None or not isinstance(value, np.timedelta64)


def _exact(value: Any) -> Fraction:
    """The exact rational value of a finite real number (an integer or an extended-precision float is never rounded)."""
    if isinstance(value, Integral):
        return Fraction(int(value))
    if isinstance(value, Rational):
        return Fraction(value.numerator, value.denominator)
    ratio = getattr(value, "as_integer_ratio", None)  # float and every numpy float, np.longdouble too
    return Fraction(*ratio()) if ratio is not None else Fraction(float(value))


def _special(value: Any) -> Any:
    """``"nan"``, ``1`` (+inf) or ``-1`` (-inf) for a real number that is not finite; ``None`` when it is finite."""
    if isinstance(value, Rational):                   # integers and fractions are always finite
        return None
    np = sys.modules.get("numpy")
    if np is not None and isinstance(value, np.floating):
        if np.isnan(value):                           # tested in the value's own precision (np.longdouble too)
            return "nan"
        return (1 if value > 0 else -1) if np.isinf(value) else None
    x = float(value)
    if math.isnan(x):
        return "nan"
    return (1 if x > 0 else -1) if math.isinf(x) else None


def _is_double(value: Any) -> bool:
    """A Python float or a numpy float of at most 64 bits: ``float()`` gives its exact value."""
    if isinstance(value, float):                      # np.float64 is a float subclass
        return True
    np = sys.modules.get("numpy")
    return np is not None and isinstance(value, (np.float16, np.float32))


def _is_bool(value: Any) -> bool:
    """A Python or numpy bool."""
    if isinstance(value, bool):
        return True
    np = sys.modules.get("numpy")                     # no numpy bool can exist before numpy is imported
    return np is not None and isinstance(value, np.bool_)


def _same_number(a: Any, b: Any, tol: float) -> bool:
    """Two real numbers (not bools) are equal by the payload rules of :func:`payload_diff`."""
    if isinstance(a, Integral) and isinstance(b, Integral):
        return int(a) == int(b)                       # integers: exact, no tolerance
    sa, sb = _special(a), _special(b)
    if sa is not None or sb is not None:
        # NaN equals only NaN, and an infinity only the infinity of the same sign, whatever tol is
        return sa == sb
    if _is_double(a) and _is_double(b):
        x, y = float(a), float(b)                     # two floats of at most 64 bits: within tol
        return x == y or abs(x - y) <= tol
    if math.isinf(tol):
        return True                                   # two finite numbers are within an infinite tol
    # an integer and a float, or an extended-precision float or fraction: exact difference within tol
    return abs(_exact(a) - _exact(b)) <= _exact(tol)


def _is_array(value: Any) -> bool:
    return hasattr(value, "shape") and hasattr(value, "dtype") and getattr(value, "ndim", 0) > 0


def _leaf_kinds(seq: Any, np: Any, out: set) -> None:
    """Add to ``out`` one kind letter for each leaf type of a nested list or tuple.

    ``b`` bool, ``i`` integer, ``f`` other real, ``c`` complex, ``M`` datetime64,
    ``m`` timedelta64, ``O`` anything else; a nested array adds its dtype kind
    (``u`` counts as ``i``).
    """
    for t in set(map(type, seq)):
        if issubclass(t, (list, tuple)):
            for item in seq:
                if type(item) is t:
                    _leaf_kinds(item, np, out)
        elif issubclass(t, np.ndarray):
            out.update("i" if item.dtype.kind == "u" else item.dtype.kind for item in seq if type(item) is t)
        elif issubclass(t, (bool, np.bool_)):
            out.add("b")
        elif issubclass(t, np.datetime64):
            out.add("M")
        elif issubclass(t, np.timedelta64):           # before Integral: numpy makes it an integer type
            out.add("m")
        elif issubclass(t, Integral):
            out.add("i")
        elif issubclass(t, Real):
            out.add("f")
        elif issubclass(t, (complex, np.complexfloating)):
            out.add("c")
        else:
            out.add("O")


def _one_time_unit(seq: Any, dtype: Any) -> bool:
    """Every datetime or timedelta leaf of a nested list or tuple has the unit of ``dtype``."""
    return all(_one_time_unit(item, dtype) if isinstance(item, (list, tuple)) else item.dtype == dtype
               for item in seq)


def _sequence_array(value: Any, other: Any, np: Any) -> Any:
    """A list or tuple as an array, without rounding any item.

    The native array is kept when it holds every item without loss: all items
    are of one kind (floats, complex numbers, bools, datetimes or timedeltas),
    or all are integers and the array has the dtype of the integer array
    ``other`` (``None`` when the other side is not an array). Otherwise (integers mixed with floats, a large integer, or an
    item of another type) the items are kept as Python objects (dtype=object)
    and compared one by one.
    """
    if isinstance(value, (list, tuple)):
        try:
            native = np.asarray(value)
        except (TypeError, ValueError, OverflowError):
            native = None
        if native is not None and native.dtype.kind in "biufcMm":
            kind = "i" if native.dtype.kind == "u" else native.dtype.kind
            leaves: set = set()
            _leaf_kinds(value, np, leaves)
            if leaves <= {kind} and (kind != "i" or (other is not None and native.dtype == other.dtype)):
                # datetimes or timedeltas of several units: numpy may wrap one when it converts
                # them to one unit, so they are compared one by one instead
                if kind not in "Mm" or _one_time_unit(value, native.dtype):
                    return native
    return np.asarray(value, dtype=object)


def _numbers(x: Any) -> list:
    """The elements of a numeric array in order, without rounding.

    Python numbers when they hold the value exactly; an extended-precision
    float or complex number (np.longdouble, np.clongdouble) stays a numpy
    scalar, because ``tolist`` would round it to a Python float.
    """
    kind, size = x.dtype.kind, x.dtype.itemsize
    if kind in "biu" or (kind == "f" and size <= 8) or (kind == "c" and size <= 16):
        return x.ravel().tolist()
    return list(x.ravel())


def _items(x: Any) -> list:
    """The elements of an array in order; numbers as by :func:`_numbers`, other values as numpy scalars."""
    return _numbers(x) if x.dtype.kind in "biufc" else list(x.ravel())


def _in_unit(x: Any, dtype: Any, np: Any) -> Any:
    """A datetime64 or timedelta64 array in the unit of ``dtype``; ``None`` when a value does not fit.

    numpy 1 wraps a value that overflows the new unit and numpy 2 raises
    ``OverflowError``; a round trip back to the old unit finds a wrapped value.
    """
    if x.dtype == dtype:
        return x
    try:
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out = x.astype(dtype)
            back = out.astype(x.dtype)
    except (OverflowError, TypeError, ValueError):
        return None
    return out if np.array_equal(back.view(np.int64), x.view(np.int64)) else None


def _same_times(x: Any, y: Any, np: Any) -> bool:
    """Two datetime64 (or two timedelta64) arrays of one shape are equal in a common unit.

    NaT equals nothing, NaT included (as numpy compares it). A value that the
    common unit cannot hold makes the arrays differ (it equals no value of
    that unit).
    """
    if x.dtype != y.dtype:
        try:
            common = np.promote_types(x.dtype, y.dtype)
        except TypeError:                             # units without a common unit (years and days)
            return False
        x, y = _in_unit(x, common, np), _in_unit(y, common, np)
        if x is None or y is None:
            return False
    xi, yi = x.view(np.int64), y.view(np.int64)
    return bool(np.all((xi == yi) & (xi != np.iinfo(np.int64).min)))    # the int64 minimum is NaT


def _same_array(a: Any, b: Any, tol: float) -> bool:
    """Two arrays (or an array and a sequence) are equal: same shape, and equal element by element."""
    import numpy as np

    try:
        xa = np.asarray(a) if _is_array(a) else None
        ya = np.asarray(b) if _is_array(b) else None
        x = xa if xa is not None else _sequence_array(a, ya, np)
        y = ya if ya is not None else _sequence_array(b, xa, np)
    except (TypeError, ValueError):
        return False
    if x.shape != y.shape:
        return False
    if x.dtype.kind == "O" or y.dtype.kind == "O":
        # a sequence of mixed items or an object array: element by element by the scalar rules of _same
        return all(_same(u, v, tol) for u, v in zip(_items(x), _items(y)))
    kinds = x.dtype.kind + y.dtype.kind
    if kinds == "ff":
        if x.dtype.itemsize > 8 or y.dtype.itemsize > 8:
            # an extended-precision float array: element by element as numpy scalars, never rounded
            return all(_same_number(u, v, tol) for u, v in zip(_numbers(x), _numbers(y)))
        both_nan = np.isnan(x) & np.isnan(y)
        with np.errstate(invalid="ignore", over="ignore"):
            # x == y: equal infinities (inf - inf is NaN)
            close = np.abs(x.astype(float) - y.astype(float)) <= tol
            if math.isinf(tol):                       # inf - (-inf) and inf - 1.0 are within an infinite tol
                close &= np.isfinite(x) & np.isfinite(y)
            return bool(np.all(both_nan | (x == y) | close))
    if x.dtype.kind in "iu" and y.dtype.kind in "iu" and x.dtype == y.dtype:
        return bool(np.array_equal(x, y))             # integers: exact, no float conversion
    if x.dtype.kind in "iuf" and y.dtype.kind in "iuf":
        # integers of two dtypes, or integers and floats: element by element as Python numbers
        return all(_same_number(u, v, tol) for u, v in zip(_numbers(x), _numbers(y)))
    if x.dtype.kind != y.dtype.kind and ("b" in kinds or "c" in kinds or kinds[0] in "Mm" or kinds[1] in "Mm"):
        # a bool array never equals a number array, a complex array never equals a real array,
        # and a datetime or timedelta array equals only an array of its own kind
        return False
    if kinds in ("MM", "mm"):
        return _same_times(x, y, np)                  # datetimes and timedeltas in a common unit
    try:
        return bool(np.array_equal(x, y))
    except (TypeError, ValueError):
        return False


def _same(a: Any, b: Any, tol: float) -> bool:
    a, b = _scalar(a), _scalar(b)                     # a 0-d array follows the rules of its scalar
    if _is_bool(a) or _is_bool(b):
        return _is_bool(a) and _is_bool(b) and bool(a) == bool(b)
    if _is_real(a) and _is_real(b):
        return _same_number(a, b, tol)
    np = sys.modules.get("numpy")
    if np is not None and isinstance(a, (np.datetime64, np.timedelta64)) \
            and isinstance(b, (np.datetime64, np.timedelta64)):
        # numpy datetimes or timedeltas: only of one kind, in a common unit (never wrapped or raised)
        return type(a) is type(b) and _same_times(np.asarray(a).reshape(1), np.asarray(b).reshape(1), np)
    x = a if _is_real(a) else None
    y = b if _is_real(b) else None
    if _is_array(a) or _is_array(b):
        return _same_array(a, b, tol)
    if type(a) is type(b) and isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(_same(u, v, tol) for u, v in zip(a, b))
    if type(a) is type(b) and isinstance(a, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k], tol) for k in a)
    if not (type(a) is type(b) or (x is None and y is None)):
        return False                                  # a real number never equals a non-real value
    # two values that are not real numbers (Decimal, complex, str, ...): exact ==, no tolerance
    try:
        return bool(a == b)
    except (TypeError, ValueError):                   # a comparison without one truth value
        return False


def payload_diff(reference: Any, derived: Any, fields: Sequence[str], tol: float = 0.0) -> dict:
    """The compared fields that differ: ``{field: [reference value, derived value]}``.

    A field one side does not have shows as :data:`ABSENT` and always differs.
    Numbers follow these rules, so a large integer (an ID above ``2**53``) is
    never rounded to a float:

    - two integers (Python or numpy) are equal only when they are equal
      exactly; ``tol`` does not apply;
    - two floats are equal within ``tol``. A Python float and a numpy
      float16, float32 or float64 are compared by their exact values, with
      the difference computed as a Python float (so ``np.float32(0.1)``
      differs from ``0.1`` at ``tol=0``). A float with more precision
      (``np.longdouble`` where it is wider than 64 bits) or a
      :class:`fractions.Fraction` is compared by the exact difference, so it
      is never rounded to a Python float;
    - an integer and a float are equal when the exact difference (no
      rounding of the integer) is at most ``tol``;
    - NaN equals only NaN, and an infinity equals only the infinity of the
      same sign, for every ``tol`` (``inf`` too). An integer never equals a
      NaN or an infinity.

    ``tol`` is a real number ``>= 0`` (``inf`` allowed); another value raises
    ``ValueError``.

    Only real numbers follow these rules. A non-real :class:`numbers.Number`,
    such as :class:`decimal.Decimal` or :class:`complex` (Python or numpy),
    never equals a real number. Against another non-real value it is compared
    by exact ``==`` (so ``Decimal("1")`` equals ``complex(1)``); ``tol`` does
    not apply.

    Bools (Python or numpy) are equal only to bools; a bool never equals a
    number. A 0-d numpy array is compared as its scalar, by the same rules.
    A numpy datetime64 equals only a datetime64, and a timedelta64 only a
    timedelta64, compared in a common unit; a value that the common unit
    cannot hold differs (it is never wrapped and never raises), and NaT
    equals nothing, NaT included (as in numpy). Arrays are equal when their
    shapes match and every element is
    equal by the same rules (integer arrays element by element as integers; a
    complex array never equals a real array; datetime and timedelta arrays
    equal only arrays of their own kind, compared in a common unit). An array
    compared with a list or tuple uses the list as a numpy array when that
    array holds every item without loss: all floats, all complex numbers, all
    bools, all datetimes (or all timedeltas) of one unit, or all integers
    with the dtype of the integer array. Otherwise (integers mixed with
    floats, datetimes of several units, or items of other types) and for an
    object array, the elements are compared one by one with the Python items,
    so an integer in the list is never rounded. Lists, tuples
    and dicts are equal when both have the same type, the same length or keys,
    and equal items by these rules, at any depth. A value whose comparison has
    no single truth value differs.
    """
    if not _is_real(tol) or math.isnan(float(tol)) or tol < 0:
        raise ValueError(f"payload_diff: tol must be a real number >= 0, got {tol!r}")
    diff = {}
    for name in fields:
        a, b = _field(reference, name), _field(derived, name)
        if a is ABSENT or b is ABSENT or not _same(a, b, tol):
            diff[name] = [a, b]
    return diff


def pair_events(reference: EventList, derived: EventList, rule: Rule = Rule(), kind: str = "") -> list[Pair]:
    """Pair two event lists of one kind in order of occurrence (see the module docstring)."""
    ref, der = _events(reference), _events(derived)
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
        dt = dtime - rt
        diff = payload_diff(rp, dp, rule.fields, rule.field_tol)
        on_time = abs(dt - rule.latency) <= rule.tol + rule.eps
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
