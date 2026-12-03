"""retriever.sim.events: pairing a reference event list with a derived one, kind by kind."""

from __future__ import annotations

import math

import pytest

from retriever import Behavior
from retriever.flow.types import TimedBuffer
from retriever.sim import Events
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
    ref = [(1.0, {"q": 0.8}), (2.0, {"q": 0.0}), (3.0, {"q": 0.8})]
    pairs = pair_events(ref, list(ref), Rule(tol=0.0, fields=("q",)), kind="on")
    assert statuses(pairs) == [AGREE] * 3
    assert [p.k for p in pairs] == [0, 1, 2]
    assert [p.dt for p in pairs] == [0.0, 0.0, 0.0]
    assert pairs[0].reference == {"q": 0.8} and pairs[0].derived == {"q": 0.8}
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
    assert statuses(pair_events([1.14], [1.16], rule)) == [AGREE]          # 0.020000000000000018 within eps
    assert statuses(pair_events([1.14], [1.12], rule)) == [AGREE]          # early by tol
    assert statuses(pair_events([1.0], [1.02 + 1e-6], rule)) == [DIFFER]
    assert statuses(pair_events([1.0], [1.02 + 1e-6], Rule(tol=0.02, eps=1e-5))) == [AGREE]
    assert statuses(pair_events([1.14], [1.16], Rule(tol=0.02, eps=0.0))) == [DIFFER]
    assert statuses(pair_events([1.0], [1.0], Rule(tol=0.0))) == [AGREE]


def test_latency_is_the_expected_offset_and_dt_is_raw():
    rule = Rule(latency=0.2, tol=0.01)
    pairs = pair_events([1.0, 2.0], [1.2, 2.0], rule)
    assert statuses(pairs) == [AGREE, DIFFER]
    assert pairs[0].dt == pytest.approx(0.2) and pairs[1].dt == 0.0


def test_ties_at_equal_times_pair_in_given_order():
    ref = [(1.0, {"who": "door"}), (1.0, {"who": "tray"})]
    same = pair_events(ref, [(1.0, {"who": "door"}), (1.0, {"who": "tray"})], Rule(fields=("who",)))
    assert statuses(same) == [AGREE, AGREE]
    swapped = pair_events(ref, [(1.0, {"who": "tray"}), (1.0, {"who": "door"})], Rule(fields=("who",)))
    assert statuses(swapped) == [DIFFER, DIFFER]
    assert swapped[0].payload_diff == {"who": ["door", "tray"]}


def test_payload_fields_numbers_bools_nested_and_absent():
    assert payload_diff({"q": 0.8}, {"q": 0.8000001}, ("q",)) == {"q": [0.8, 0.8000001]}
    assert payload_diff({"q": 0.8}, {"q": 0.8000001}, ("q",), tol=1e-6) == {}
    assert payload_diff({"on": True}, {"on": 1}, ("on",)) == {"on": [True, 1]}     # a bool is not a number
    assert payload_diff({"on": True}, {"on": True}, ("on",)) == {}
    assert payload_diff({"a": {"b": 1}}, {"a": {"b": 2}}, ("a.b",)) == {"a.b": [1, 2]}
    assert payload_diff({"a": 1}, {}, ("a",)) == {"a": [1, ABSENT]}
    assert payload_diff(None, None, ("a",)) == {"a": [ABSENT, ABSENT]}             # absent on both sides differs
    assert payload_diff({"x": math.nan}, {"x": math.nan}, ("x",)) == {}
    assert list(payload_diff({"x": math.nan}, {"x": 1.0}, ("x",))) == ["x"]
    assert payload_diff({"s": "on"}, {"s": "on"}, ("s",)) == {}
    assert payload_diff({"s": "on"}, {"s": "off"}, ()) == {}                       # no field compared


def test_payload_difference_alone_makes_a_pair_differ():
    pairs = pair_events([(1.0, {"setpoint": 170.0})], [(1.0, {"setpoint": 180.0})], Rule(fields=("setpoint",)))
    assert statuses(pairs) == [DIFFER]
    assert pairs[0].payload_diff == {"setpoint": [170.0, 180.0]}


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
    table = summarize(pairs, kinds=["on", "off"], blocked={"cycle": "reference not recorded"})
    assert list(table) == ["on", "off", "cycle"]
    assert [table[k].status for k in table] == [AGREE, BLOCKED, BLOCKED]
    assert table["cycle"].reason == "reference not recorded"
    forced = summarize(pairs, blocked={"on": "reference not recorded"})
    assert forced["on"].status == BLOCKED and forced["on"].agree == 1
    assert overall(table) == BLOCKED
    assert overall(summarize(align({"a": [1.0]}, {"a": [2.0]}), kinds=["a", "b"])) == FAIL


def test_event_streams_events_lists_and_bare_times_are_accepted():
    up = Behavior.sampled([0.0, 1.0, 2.0, 3.0], [False, True, False, True]).rising()
    pairs = pair_events([1.0, 3.0], up)
    assert statuses(pairs) == [AGREE, AGREE]
    assert pairs[0].derived is True
    pairs = pair_events(Events([(1.0, {"q": 1})], "events/x/on"), [(1.0, {"q": 1})], Rule(fields=("q",)))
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
        Rule(fields="q")
