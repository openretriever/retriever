"""Event alignment: pair a reference event list with a derived event list, kind by kind.

A check program that re-derives device transitions (a switch turning on, a
cycle starting) from simulator inputs can compare them with the events a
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

    reference = {"on": [(1.14, {"q": 0.8})], "off": []}
    derived = {"on": [(1.14, {"q": 0.8})], "off": []}
    pairs = align(reference, derived, {"on": Rule(tol=0.01, fields=("q",)), "off": Rule(tol=0.01)})
    table = summarize(pairs, kinds=["on", "off"])
    table["on"].status, table["off"].status, overall(table)   # "AGREE", "BLOCKED", "BLOCKED"

An event list is a sequence of ``(time, payload)`` pairs (a ``TimedBuffer``,
an ``Events`` list, or a plain list), an ``EventStream``, or a sequence of
bare times. Events are put in time order with a stable sort, so events at
equal times keep their given order and pair in that order.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Number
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
    mapping (``"travel.power"``). ``field_tol``: the allowed absolute difference
    of two numeric field values. ``eps``: float slack added to ``tol``.
    """

    latency: float = 0.0
    tol: float = 0.0
    fields: tuple[str, ...] = ()
    field_tol: float = 0.0
    eps: float = 1e-9

    def __post_init__(self) -> None:
        for name in ("latency", "tol", "field_tol", "eps"):
            value = getattr(self, name)
            if not isinstance(value, Number) or not math.isfinite(float(value)):
                raise ValueError(f"Rule.{name} must be a finite number, got {value!r}")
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
        elif isinstance(item, Number) and not isinstance(item, bool):
            t, payload = item, None
        else:
            raise TypeError(f"an event is a (time, payload) pair or a time, got {item!r}")
        if isinstance(t, bool) or not isinstance(t, Number) or not math.isfinite(float(t)):
            raise ValueError(f"event time must be a finite number, got {t!r}")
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


def _number(value: Any) -> Optional[float]:
    if isinstance(value, bool) or not isinstance(value, Number):
        return None
    return float(value)


def _same(a: Any, b: Any, tol: float) -> bool:
    x, y = _number(a), _number(b)
    if x is not None and y is not None:
        if math.isnan(x) or math.isnan(y):
            return math.isnan(x) and math.isnan(y)
        return abs(x - y) <= tol
    return bool(a == b) if type(a) is type(b) or (x is None and y is None) else False


def payload_diff(reference: Any, derived: Any, fields: Sequence[str], tol: float = 0.0) -> dict:
    """The compared fields that differ: ``{field: [reference value, derived value]}``.

    A field one side does not have shows as :data:`ABSENT` and always differs.
    Numbers (not bools) are equal within ``tol``; a bool never equals a number.
    """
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

    ``kinds`` lists the kinds to report (default: the kinds of ``pairs``); a
    listed kind without pairs has 0 events on both sides and is ``BLOCKED``.
    ``blocked`` maps a kind to a reason it cannot be judged (for example, the
    reference was not recorded); such a kind is ``BLOCKED`` whatever its pairs.
    """
    pairs = list(pairs)
    names = list(dict.fromkeys(list(kinds) if kinds is not None else [p.kind for p in pairs]))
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
