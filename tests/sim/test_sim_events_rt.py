"""retriever.sim.events: pairing a reference event list with a derived one, kind by kind."""

from __future__ import annotations

import math
import warnings

import pytest

from retriever import Behavior
from retriever.flow.types import TimedBuffer
from retriever.sim import EventLog
from retriever.sim.events import (
    ABSENT,
    AGREE,
    BLOCKED,
    DIFFER,
    FAIL,
    MISSING_DERIVED,
    MISSING_REFERENCE,
    Rule,
    align,
    overall,
    pair_events,
    payload_diff,
    summarize,
)


def statuses(pairs):
    return [p.status for p in pairs]


def test_empty_inputs_give_no_pairs_and_a_blocked_kind():
    assert pair_events([], []) == []
    assert pair_events(None, TimedBuffer()) == []
    assert align({}, {}) == []
    table = summarize([], kinds=["on"])
    assert table["on"].status == BLOCKED and table["on"].reason == "0 reference events"
    assert (table["on"].n_reference, table["on"].n_derived) == (0, 0)
    assert overall(table) == BLOCKED
    assert overall({}) == BLOCKED                      # no kind: nothing was confirmed


def test_equal_lists_agree_and_pair_in_order():
    ref = [(1.0, {"x": 1}), (2.0, {"x": 0}), (3.0, {"x": 1})]
    pairs = pair_events(ref, list(ref), Rule(tol=0.0, fields=("x",)), kind="on")
    assert statuses(pairs) == [AGREE] * 3
    assert [p.k for p in pairs] == [0, 1, 2]
    assert [p.dt for p in pairs] == [0.0, 0.0, 0.0]
    assert pairs[0].reference == {"x": 1} and pairs[0].derived == {"x": 1}
    table = summarize(pairs)
    assert table["on"] == table["on"]._replace(n_reference=3, n_derived=3, agree=3, status=AGREE)
    assert overall(table) == AGREE


def test_unsorted_input_is_put_in_time_order():
    pairs = pair_events([(2.0, "b"), (1.0, "a")], [1.0, 2.0])
    assert [(p.reference_t, p.reference) for p in pairs] == [(1.0, "a"), (2.0, "b")]
    assert statuses(pairs) == [AGREE, AGREE]


def test_extra_derived_event_is_missing_reference_and_the_kind_fails():
    pairs = pair_events([1.0], [1.0, 2.5], kind="on")
    assert statuses(pairs) == [AGREE, MISSING_REFERENCE]
    assert pairs[1].reference_t is None and pairs[1].derived_t == 2.5 and pairs[1].dt is None
    s = summarize(pairs)["on"]
    assert (s.n_reference, s.n_derived, s.missing_reference, s.status) == (1, 2, 1, FAIL)


def test_missing_derived_event_fails():
    pairs = pair_events([1.0, 2.0], [1.0], kind="off")
    assert statuses(pairs) == [AGREE, MISSING_DERIVED]
    assert pairs[1].derived_t is None and pairs[1].reference_t == 2.0
    assert summarize(pairs)["off"].status == FAIL


def test_derived_events_without_any_reference_event_fail_not_blocked():
    pairs = pair_events([], [0.5], kind="on")
    assert statuses(pairs) == [MISSING_REFERENCE]
    assert summarize(pairs)["on"].status == FAIL


def test_ordinal_pairing_shifts_after_an_early_extra_event():
    # The k-th pairs with the k-th: one early extra derived event makes the later pairs differ in time.
    pairs = pair_events([1.0, 2.0], [0.5, 1.0, 2.0], Rule(tol=0.01))
    assert statuses(pairs) == [DIFFER, DIFFER, MISSING_REFERENCE]


def test_tolerance_edges_are_inclusive_with_float_slack():
    rule = Rule(latency=0.0, tol=0.02)
    assert statuses(pair_events([2.5], [2.52], rule)) == [AGREE]           # 0.020000000000000018 within eps
    assert statuses(pair_events([2.5], [2.48], rule)) == [AGREE]           # early by tol
    assert statuses(pair_events([1.0], [1.02 + 1e-6], rule)) == [DIFFER]
    assert statuses(pair_events([1.0], [1.02 + 1e-6], Rule(tol=0.02, eps=1e-5))) == [AGREE]
    assert statuses(pair_events([2.5], [2.52], Rule(tol=0.02, eps=0.0))) == [DIFFER]
    assert statuses(pair_events([1.0], [1.0], Rule(tol=0.0))) == [AGREE]


def test_latency_is_the_expected_offset_and_dt_is_raw():
    rule = Rule(latency=0.2, tol=0.01)
    pairs = pair_events([1.0, 2.0], [1.2, 2.0], rule)
    assert statuses(pairs) == [AGREE, DIFFER]
    assert pairs[0].dt == pytest.approx(0.2) and pairs[1].dt == 0.0


def test_ties_at_equal_times_pair_in_given_order():
    ref = [(1.0, {"who": "a"}), (1.0, {"who": "b"})]
    same = pair_events(ref, [(1.0, {"who": "a"}), (1.0, {"who": "b"})], Rule(fields=("who",)))
    assert statuses(same) == [AGREE, AGREE]
    swapped = pair_events(ref, [(1.0, {"who": "b"}), (1.0, {"who": "a"})], Rule(fields=("who",)))
    assert statuses(swapped) == [DIFFER, DIFFER]
    assert swapped[0].payload_diff == {"who": ["a", "b"]}


def test_payload_fields_numbers_bools_nested_and_absent():
    assert payload_diff({"x": 0.5}, {"x": 0.5000001}, ("x",)) == {"x": [0.5, 0.5000001]}
    assert payload_diff({"x": 0.5}, {"x": 0.5000001}, ("x",), tol=1e-6) == {}
    assert payload_diff({"on": True}, {"on": 1}, ("on",)) == {"on": [True, 1]}     # a bool is not a number
    assert payload_diff({"on": True}, {"on": True}, ("on",)) == {}
    assert payload_diff({"a": {"b": 1}}, {"a": {"b": 2}}, ("a.b",)) == {"a.b": [1, 2]}
    assert payload_diff({"a": 1}, {}, ("a",)) == {"a": [1, ABSENT]}
    assert payload_diff(None, None, ("a",)) == {"a": [ABSENT, ABSENT]}             # absent on both sides differs
    assert payload_diff({"x": math.nan}, {"x": math.nan}, ("x",)) == {}
    assert list(payload_diff({"x": math.nan}, {"x": 1.0}, ("x",))) == ["x"]
    assert payload_diff({"s": "u"}, {"s": "u"}, ("s",)) == {}
    assert payload_diff({"s": "u"}, {"s": "v"}, ()) == {}                          # no field compared


def test_payload_difference_alone_makes_a_pair_differ():
    pairs = pair_events([(1.0, {"x": 1.0})], [(1.0, {"x": 2.0})], Rule(fields=("x",)))
    assert statuses(pairs) == [DIFFER]
    assert pairs[0].payload_diff == {"x": [1.0, 2.0]}


def test_align_takes_rules_per_kind_and_keeps_kind_order():
    ref = {"on": [1.0], "off": [2.0]}
    der = {"off": [2.05], "extra": [3.0]}
    pairs = align(ref, der, {"off": Rule(tol=0.1)})
    assert [(p.kind, p.status) for p in pairs] == [("on", MISSING_DERIVED), ("off", AGREE),
                                                     ("extra", MISSING_REFERENCE)]
    assert statuses(align({"on": [1.0]}, {"on": [1.05]}, Rule(tol=0.1))) == [AGREE]
    assert statuses(align({"on": [1.0]}, {"on": [1.05]})) == [DIFFER]               # no rule: no tolerance


def test_summarize_lists_requested_kinds_and_forced_blocks():
    pairs = align({"on": [1.0]}, {"on": [1.0]})
    table = summarize(pairs, kinds=["on", "off"], blocked={"c": "reference not recorded"})
    assert list(table) == ["on", "off", "c"]
    assert [table[k].status for k in table] == [AGREE, BLOCKED, BLOCKED]
    assert table["c"].reason == "reference not recorded"
    forced = summarize(pairs, blocked={"on": "reference not recorded"})
    assert forced["on"].status == BLOCKED and forced["on"].agree == 1
    assert overall(table) == BLOCKED
    assert overall(summarize(align({"a": [1.0]}, {"a": [2.0]}), kinds=["a", "b"])) == FAIL


def test_event_streams_events_lists_and_bare_times_are_accepted():
    up = Behavior.sampled([0.0, 1.0, 2.0, 3.0], [False, True, False, True]).rising()
    pairs = pair_events([1.0, 3.0], up)
    assert statuses(pairs) == [AGREE, AGREE]
    assert pairs[0].derived is True
    pairs = pair_events(EventLog([(1.0, {"x": 1})], "events/d/on"), [(1.0, {"x": 1})], Rule(fields=("x",)))
    assert statuses(pairs) == [AGREE]


def test_bad_events_and_rules_raise():
    with pytest.raises(ValueError, match="finite"):
        pair_events([math.nan], [])
    with pytest.raises(ValueError, match="finite"):
        pair_events([(True, None)], [])
    with pytest.raises(TypeError, match="pair"):
        pair_events(["on"], [])
    with pytest.raises(ValueError, match=">= 0"):
        Rule(tol=-0.1)
    with pytest.raises(ValueError, match="finite"):
        Rule(latency=math.inf)
    with pytest.raises(TypeError, match="tuple"):
        Rule(fields="x")
    for name in ("latency", "tol", "field_tol", "eps"):
        with pytest.raises(ValueError, match=f"Rule.{name}"):
            Rule(**{name: True})                       # a bool is not a number of seconds


def test_summarize_never_drops_pairs_of_kinds_it_was_not_given():
    pairs = align({"on": [1.0]}, {"on": [1.0], "extra": [2.0]})
    table = summarize(pairs, kinds=["on"])
    assert list(table) == ["on", "extra"]
    assert table["extra"].status == FAIL and table["extra"].missing_reference == 1
    assert overall(table) == FAIL
    assert list(summarize(pairs, kinds=["off"])) == ["off", "on", "extra"]


def test_array_payload_fields_compare_element_by_element():
    np = pytest.importorskip("numpy")
    a, b = np.array([1.0, 2.0]), np.array([1.0, 2.0])
    assert payload_diff({"v": a}, {"v": b}, ("v",)) == {}
    assert list(payload_diff({"v": a}, {"v": np.array([1.0, 2.5])}, ("v",))) == ["v"]
    assert payload_diff({"v": a}, {"v": np.array([1.0, 2.0 + 1e-9])}, ("v",), tol=1e-6) == {}
    assert list(payload_diff({"v": a}, {"v": np.array([1.0, 2.0, 3.0])}, ("v",))) == ["v"]   # shape differs
    assert payload_diff({"v": np.array([np.nan])}, {"v": np.array([np.nan])}, ("v",)) == {}
    assert list(payload_diff({"v": np.array([True])}, {"v": np.array([1])}, ("v",))) == ["v"]
    assert payload_diff({"v": np.array(["u", "w"])}, {"v": np.array(["u", "w"])}, ("v",)) == {}
    assert list(payload_diff({"v": a}, {"v": 1.0}, ("v",))) == ["v"]
    pairs = pair_events([(1.0, {"v": a})], [(1.0, {"v": np.array([0.0, 2.0])})], Rule(fields=("v",)))
    assert statuses(pairs) == [DIFFER]                  # not a crash on an ambiguous truth value

    class NoTruth:
        def __eq__(self, other):
            raise ValueError("no single truth value")

    assert list(payload_diff({"v": NoTruth()}, {"v": NoTruth()}, ("v",))) == ["v"]


def test_lists_tuples_and_dicts_holding_arrays_compare_item_by_item():
    np = pytest.importorskip("numpy")
    a, b = np.array([1.0, 2.0]), np.array([1.0, 2.0])
    assert payload_diff({"v": [a]}, {"v": [b]}, ("v",)) == {}
    assert payload_diff({"v": (a, 1)}, {"v": (b, 1)}, ("v",)) == {}
    assert payload_diff({"v": {"p": a, "q": [a]}}, {"v": {"q": [b], "p": b}}, ("v",)) == {}   # key order is free
    assert payload_diff({"v": [a]}, {"v": [b + 1e-9]}, ("v",), tol=1e-6) == {}
    assert list(payload_diff({"v": [a]}, {"v": [np.array([1.0, 2.5])]}, ("v",))) == ["v"]
    assert list(payload_diff({"v": [a]}, {"v": [a, a]}, ("v",))) == ["v"]                 # length differs
    assert list(payload_diff({"v": {"p": a}}, {"v": {"q": a}}, ("v",))) == ["v"]          # keys differ
    assert list(payload_diff({"v": [a]}, {"v": (a,)}, ("v",))) == ["v"]                   # list is not tuple
    assert list(payload_diff({"v": [True]}, {"v": [1]}, ("v",))) == ["v"]                 # nested bool is not a number
    assert payload_diff({"v": [[1, "u"], None]}, {"v": [[1, "u"], None]}, ("v",)) == {}
    pairs = pair_events([(1.0, {"v": [a]})], [(1.0, {"v": [b]})], Rule(fields=("v",)))
    assert statuses(pairs) == [AGREE]


def test_integer_payloads_compare_exactly_and_floats_within_tolerance():
    big = 2**53                                                 # big + 1 is the first integer a float cannot hold
    assert list(payload_diff({"id": big}, {"id": big + 1}, ("id",))) == ["id"]
    assert payload_diff({"id": big + 1}, {"id": big + 1}, ("id",)) == {}
    assert list(payload_diff({"id": 5}, {"id": 6}, ("id",), tol=2.0)) == ["id"]    # tol is for floats only
    assert payload_diff({"x": 0.5}, {"x": 0.5 + 1e-7}, ("x",), tol=1e-6) == {}
    assert list(payload_diff({"x": 0.5}, {"x": 0.5 + 1e-5}, ("x",), tol=1e-6)) == ["x"]
    # an integer and a float: the exact difference is within tol (the integer is not rounded)
    assert list(payload_diff({"id": big + 1}, {"id": float(big)}, ("id",))) == ["id"]
    assert payload_diff({"id": big + 1}, {"id": float(big)}, ("id",), tol=1.0) == {}
    assert payload_diff({"x": 3}, {"x": 3.0}, ("x",)) == {}
    assert list(payload_diff({"x": 3}, {"x": math.nan}, ("x",))) == ["x"]
    assert list(payload_diff({"x": 3}, {"x": math.inf}, ("x",))) == ["x"]
    pairs = pair_events([(1.0, {"id": big})], [(1.0, {"id": big + 1})], Rule(fields=("id",)))
    assert statuses(pairs) == [DIFFER]


def test_integer_array_payloads_compare_exactly():
    np = pytest.importorskip("numpy")
    big = 2**53
    a = np.array([big, big + 1, 7], dtype=np.int64)
    assert payload_diff({"v": a}, {"v": a.copy()}, ("v",)) == {}
    assert list(payload_diff({"v": a}, {"v": np.array([big, big, 7], dtype=np.int64)}, ("v",))) == ["v"]
    assert list(payload_diff({"v": a}, {"v": np.array([big, big, 7], dtype=np.uint64)}, ("v",))) == ["v"]
    assert payload_diff({"v": a}, {"v": a.astype(np.uint64)}, ("v",)) == {}
    assert list(payload_diff({"v": np.int64(big)}, {"v": np.int64(big + 1)}, ("v",))) == ["v"]
    assert list(payload_diff({"v": a}, {"v": a.astype(float)}, ("v",))) == ["v"]     # big + 1 is rounded in a float
    assert payload_diff({"v": np.array([1, 2])}, {"v": np.array([1.0, 2.0 + 1e-9])}, ("v",), tol=1e-6) == {}
    pairs = pair_events([(1.0, {"v": a})], [(1.0, {"v": np.array([big, big, 7])})], Rule(fields=("v",)))
    assert statuses(pairs) == [DIFFER]


def test_array_and_mixed_sequence_keep_integer_precision():
    np = pytest.importorskip("numpy")
    big = 2**53
    f = np.array([float(big), 0.5])
    assert list(payload_diff({"x": [big + 1, 0.5]}, {"x": f}, ("x",))) == ["x"]       # list vs array
    assert list(payload_diff({"x": f}, {"x": (big + 1, 0.5)}, ("x",))) == ["x"]       # array vs tuple
    assert payload_diff({"x": [big + 1, 0.5]}, {"x": f}, ("x",), tol=1.0) == {}
    assert payload_diff({"x": [big, 0.5]}, {"x": f}, ("x",)) == {}                    # equal mixed list
    assert payload_diff({"x": [[1, 0.5], [2, 3]]}, {"x": np.array([[1.0, 0.5], [2.0, 3.0]])}, ("x",)) == {}
    assert list(payload_diff({"x": [1, 0.5]}, {"x": np.array([1.0, 0.5, 2.0])}, ("x",))) == ["x"]   # shape
    obj = np.array([big + 1, 0.5], dtype=object)
    assert list(payload_diff({"x": obj}, {"x": f}, ("x",))) == ["x"]                  # object array
    assert payload_diff({"x": obj}, {"x": obj.copy()}, ("x",)) == {}
    assert list(payload_diff({"x": [True, 0.5]}, {"x": np.array([1.0, 0.5])}, ("x",))) == ["x"]   # bool item
    pairs = pair_events([(1.0, {"x": [big + 1, 0.5]})], [(1.0, {"x": f})], Rule(fields=("x",)))
    assert statuses(pairs) == [DIFFER]


def same(a, b, tol=0.0):
    return payload_diff({"x": a}, {"x": b}, ("x",), tol=tol) == {}


def test_non_real_numbers_never_equal_reals_and_compare_by_exact_equality():
    np = pytest.importorskip("numpy")
    from decimal import Decimal

    assert same(Decimal("1"), complex(1))                       # two non-real values: exact ==
    assert same(Decimal("0.5"), np.complex128(0.5))
    assert same(complex(1, 2), np.complex128(1 + 2j))
    assert not same(complex(1, 2), np.complex128(1 + 3j))
    assert not same(Decimal("1.0"), Decimal("1.5"), tol=1.0)    # tol does not apply
    assert not same(complex(1), 1.0)                            # never equal to a real number
    assert not same(Decimal("1"), 1)
    assert not same(np.complex128(1), np.float64(1))
    assert not same(complex(1), True)                           # nor to a bool
    assert not same(Decimal(1), True)
    assert not same(np.bool_(True), complex(1))
    assert same(np.bool_(True), True)
    assert not same(np.array([1 + 0j, 2 + 0j]), np.array([1.0, 2.0]))     # complex vs real array
    assert not same([1 + 0j, 2 + 0j], np.array([1.0, 2.0]))
    assert same([1 + 0j, 2 + 1j], np.array([1 + 0j, 2 + 1j]))


def test_list_vs_array_compares_exactly_on_both_paths():
    np = pytest.importorskip("numpy")
    big = 2**53
    floats = [0.5 * i for i in range(1000)]
    nested = [floats[i:i + 10] for i in range(0, 1000, 10)]
    ints = list(range(1000))
    # uniform lists: the vectorized path
    assert same(floats, np.array(floats))
    assert same(np.array(floats) + 1e-9, floats, tol=1e-6)
    assert not same(floats, np.array(floats) + 1e-3, tol=1e-6)
    assert same(nested, np.array(floats).reshape(100, 10))
    assert same(tuple(floats), np.array(floats, dtype=np.float32).astype(float))
    assert same(ints, np.arange(1000))
    assert not same(ints, np.arange(1, 1001))
    assert same([2**63, 2**64 - 1], np.array([2**63, 2**64 - 1], dtype=np.uint64))
    assert not same([2**63, 2**64 - 2], np.array([2**63, 2**64 - 1], dtype=np.uint64))
    assert same([True, False], np.array([True, False]))
    assert not same([True, False], np.array([1, 0]))
    assert same([2**64 - 1, 1], np.array([2**64 - 1, 1], dtype=np.uint64))
    assert not same([2**64 - 2, 1], np.array([2**64 - 1, 1], dtype=np.uint64))
    assert same([1, 2], np.array([1, 2], dtype=np.int32))
    assert not same([big + 1, 2], np.array([big, 2]).astype(np.float64))
    # integers mixed with floats: the exact path
    assert same([1, 0.5], np.array([1.0, 0.5]))
    assert not same([big + 1, 0.5], np.array([float(big), 0.5]))
    assert same([big, 0.5], np.array([float(big), 0.5]))


def test_datetime_and_timedelta_lists_equal_arrays_in_a_common_unit():
    np = pytest.importorskip("numpy")
    days = np.array(["2020-01-01", "2020-01-02"], dtype="datetime64[D]")
    seconds = days.astype("datetime64[s]")
    assert same([np.datetime64("2020-01-01"), np.datetime64("2020-01-02")], seconds)
    assert same(list(seconds), days)
    assert not same([np.datetime64("2020-01-01"), np.datetime64("2020-01-03")], seconds)
    assert same([np.timedelta64(5, "s")], np.array([5000], dtype="timedelta64[ms]"))
    assert not same([np.timedelta64(5, "s")], np.array([5001], dtype="timedelta64[ms]"))
    assert not same([np.timedelta64(1, "D")], np.array(["1970-01-02"], dtype="datetime64[D]"))
    assert not same([np.timedelta64(5, "s")], np.array([5]))     # a timedelta never equals a number
    assert same(np.timedelta64(5, "s"), np.timedelta64(5000, "ms"))
    assert not same(np.timedelta64(5, "s"), 5)
    assert same([np.timedelta64(5, "s"), "a"], np.array([np.timedelta64(5000, "ms"), "a"], dtype=object))


def test_equal_infinities_agree_and_other_infinities_differ():
    np = pytest.importorskip("numpy")
    inf = math.inf
    assert same(inf, inf) and same(-inf, -inf)
    assert same(np.float32(inf), inf)
    assert not same(inf, -inf)
    assert not same(inf, 1e308, tol=1.0)
    assert not same(inf, 10**400)
    assert same(np.array([inf, -inf, 1.0]), np.array([inf, -inf, 1.0]))
    assert same([inf, -inf], np.array([inf, -inf]))
    assert same([1, inf], np.array([1.0, inf]))                 # mixed list, one by one
    assert not same(np.array([inf]), np.array([-inf]))
    assert not same(np.array([inf]), np.array([1.0]), tol=1e9)
    pairs = pair_events([(1.0, {"x": inf})], [(1.0, {"x": inf})], Rule(fields=("x",)))
    assert statuses(pairs) == [AGREE]


def test_zero_dim_arrays_follow_the_rules_of_their_scalar():
    np = pytest.importorskip("numpy")
    assert not same(np.array(True), np.array(1))                # a bool never equals a number
    assert not same(np.array(1), np.array(True))
    assert not same(np.array(True), 1) and not same(1, np.array(True))
    assert same(np.array(True), np.array(True)) and same(np.array(False), False)
    assert not same(np.array(1 + 0j), np.array(1.0))            # a non-real never equals a real
    assert not same(np.array(1.0), np.array(1 + 0j))
    assert same(np.array(1 + 0j), complex(1))
    assert same(np.array(1.0), 1.0) and same(2.5, np.array(2.5))
    assert same(np.array(2**60 + 1), 2**60 + 1) and not same(np.array(2**60 + 1), float(2**60))
    assert same(np.array(1.0), np.array(1.05), tol=0.1)
    day = np.datetime64("2020-01-01", "D")
    assert same(np.array(day), day.astype("datetime64[s]"))     # a common unit
    assert not same(np.array(day), np.array(day.astype(np.int64)))
    assert not same(np.array(np.timedelta64(5, "s")), np.array(5))
    assert not same(np.array(day), np.array(np.timedelta64(day.astype(np.int64), "D")))
    assert same(np.array("a", dtype=object), "a")
    pairs = pair_events([(np.array(1.0), None)], [(1.0, None)])  # a 0-d time is its scalar
    assert statuses(pairs) == [AGREE]


def test_extended_precision_floats_and_fractions_are_compared_without_rounding():
    np = pytest.importorskip("numpy")
    from fractions import Fraction

    third = Fraction(1, 3)
    near = third + Fraction(1, 10**30)                          # the same Python float as third
    assert float(third) == float(near)
    assert not same(third, near)                                # tol=0: exactly equal only
    assert same(third, near, tol=1e-20)
    assert not same(third, float(third))                        # 1/3 is not a binary float
    assert same(Fraction(1, 2), 0.5) and same(Fraction(1, 2), np.float32(0.5))
    assert not same([third], np.array([float(near)], dtype=object))
    # float16, float32 and float64 are unchanged: exact values, the difference as a Python float
    assert not same(np.float32(0.1), 0.1)
    assert same(np.float32(0.1), 0.1, tol=1e-8)
    assert same(np.float16(0.5), np.float64(0.5)) and same(np.float32(0.5), 0.5)
    assert not same(np.array([0.1], dtype=np.float32), np.array([0.1]))
    assert same(np.array([0.1], dtype=np.float32), np.array([0.1]), tol=1e-8)


@pytest.mark.skipif(not hasattr(__import__("numpy"), "longdouble")
                    or __import__("numpy").finfo(__import__("numpy").longdouble).nmant <= 52,
                    reason="np.longdouble is a 64-bit float on this platform")
def test_long_double_floats_are_compared_without_rounding():
    import numpy as np

    one = np.longdouble(1)
    up = np.nextafter(one, np.longdouble(2))                    # rounds to 1.0 as a Python float
    assert not same(one, up) and same(one, one)
    assert not same(np.array([one]), np.array([up]))
    assert not same([one], np.array([up]))
    assert not same(np.array([1.0]), np.array([up]))
    assert not same(1, up) and same(1, one)
    assert same(one, up, tol=1e-15)


def test_datetimes_that_do_not_fit_the_common_unit_differ_and_never_raise():
    np = pytest.importorskip("numpy")
    late = np.datetime64("2500-01-01", "D")                     # beyond datetime64[ns] (year 2262)
    ns = np.datetime64("2000-01-01", "ns")
    days = int(late.astype(np.int64))
    wrapped = np.datetime64((days * 86400 * 10**9 + 2**63) % 2**64 - 2**63, "ns")   # what numpy 1 wraps it to
    assert not same(np.array([late]), np.array([ns]))
    assert not same(np.array([late]), np.array([wrapped]))
    assert not same(late, ns) and not same(late, wrapped)
    assert not same([late], np.array([wrapped]))
    assert not same([late, ns], np.array([wrapped, ns]))       # a list of two units: one by one
    assert not same(np.timedelta64(10**15, "D"), np.timedelta64(1, "ns"))
    assert not same(np.array([10**15], dtype="timedelta64[D]"), np.array([1], dtype="timedelta64[ns]"))
    assert same(np.array([late]), np.array([late]).astype("datetime64[s]"))   # fits: equal
    assert same([late, late.astype("datetime64[s]")], np.array([late, late]))
    assert same(np.datetime64("2000-01-01", "D"), ns)
    nat = np.datetime64("NaT", "s")
    assert not same(nat, nat) and not same(np.array([nat]), np.array([nat]))  # NaT equals nothing
    assert not same(np.datetime64("NaT", "D"), np.datetime64("NaT", "ns"))
    assert not same(np.timedelta64(1, "D"), np.datetime64(1, "D"))
    assert not same(np.array([1], dtype="timedelta64[Y]"), np.array([365], dtype="timedelta64[D]"))


def test_nat_without_a_unit_equals_nothing():
    np = pytest.importorskip("numpy")
    with warnings.catch_warnings():                   # numpy 2.5 deprecates the generic unit; only building warns
        warnings.simplefilter("ignore", DeprecationWarning)
        try:
            nat = np.datetime64("NaT")
            nats = np.array([nat, nat])
        except (TypeError, ValueError):
            pytest.skip("this numpy no longer builds NaT without a unit")
    assert not same(nat, nat) and not same(nats, nats.copy()) and not same([nat], [nat])
    assert not same(nat, np.datetime64("NaT", "s")) and not same(nats, np.array(["NaT", "NaT"], dtype="M8[s]"))


def test_infinities_agree_only_with_the_same_infinity_for_any_tol():
    np = pytest.importorskip("numpy")
    inf = math.inf
    for tol in (0.0, 1e300, inf):
        assert not same(inf, -inf, tol=tol) and not same(-inf, inf, tol=tol)
        assert not same(inf, 1.0, tol=tol) and not same(-1e308, -inf, tol=tol)
        assert not same(1, inf, tol=tol) and not same(inf, 10**400, tol=tol)
        assert same(inf, inf, tol=tol) and same(np.float32(-inf), -inf, tol=tol)
        assert not same(np.array([inf]), np.array([-inf]), tol=tol)
        assert not same(np.array([inf, 1.0]), np.array([1.0, 1.0]), tol=tol)
        assert not same([inf], np.array([-inf]), tol=tol)
        assert not same([1, inf], np.array([1.0, -inf]), tol=tol)       # mixed list, one by one
        assert same(np.array([inf, -inf]), np.array([inf, -inf]), tol=tol)
    assert same(1.0, 1e300, tol=inf) and same(1, 2.5, tol=inf)          # finite values within an infinite tol
    assert same(np.array([1.0, -1e308]), np.array([2.0, 1e308]), tol=inf)


def test_payload_tol_and_rule_numbers_must_be_real():
    from decimal import Decimal

    for bad in (-1.0, math.nan, True, 1j, Decimal("0.1"), "0.1"):
        with pytest.raises(ValueError, match="tol"):
            payload_diff({"x": 1.0}, {"x": 1.0}, ("x",), tol=bad)
    for bad in (Decimal("0.1"), 1j):
        with pytest.raises(ValueError, match="Rule.tol"):
            Rule(tol=bad)
    assert payload_diff({"x": 1.0}, {"x": 2.0}, ("x",), tol=math.inf) == {}
