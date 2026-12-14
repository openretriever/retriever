from fractions import Fraction

import pytest

np = pytest.importorskip("numpy")

from retriever.sim import Binding, LogEvent
from retriever.sim.events import ABSENT, AGREE, DIFFER, KindSummary, Rule, align, pair_events, summarize


def test_align_compares_nested_fields_of_merged_log_payloads_in_order():
    reference = Binding.from_series([0.0], {"events/d/cycle": [
        (0.0, {"readout": {"value": 1}}), (0.0, {"readout": {"value": 2}}),
    ]}).events()
    derived = Binding.from_series([0.0], {"events/d/cycle": [
        (0.0, {"readout": {"value": 1}}), (0.0, {"readout": {"value": 3}}),
    ]}).events()
    rule = Rule(fields=("readout.value",), eps=0)
    equal, unequal = align({"cycle": reference}, {"cycle": derived}, rule)
    assert equal.status == AGREE and not equal.payload_diff
    assert equal.reference == LogEvent("d", "cycle", {"readout": {"value": 1}})
    assert unequal.status == DIFFER and unequal.payload_diff == {"readout.value": [2, 3]}
    assert summarize([equal, unequal])["cycle"] == KindSummary("cycle", 2, 2, 1, 1, 0, 0)

    absent, = pair_events(reference[:1], [(0.0, {"readout": {}})], rule)
    assert absent.payload_diff == {"readout.value": [1, ABSENT]}


def test_float32_rule_latency_does_not_round_a_python_float_delta():
    rule = Rule(latency=np.float32(1), tol=np.float32(0), eps=np.float32(0))
    shifted = 1.0 + 2**-30
    pair, = pair_events([0.0], [shifted], rule)
    assert pair.dt == shifted and pair.status == DIFFER
    assert pair_events([0.0], [1.0], rule)[0].status == AGREE


def test_float_rule_slack_keeps_the_sum_in_float64():
    rule = Rule(tol=np.float32(1), eps=np.float32(2**-25))
    assert pair_events([0.0], [1.0 + 2**-25], rule)[0].status == AGREE
    assert pair_events([0.0], [1.0 + 2**-24], rule)[0].status == DIFFER


def test_exact_event_times_keep_the_original_rule_operands():
    origin = Fraction(1_700_000_000)
    shift = Fraction(1) + Fraction(1, 2**100)
    rule = Rule(latency=shift, eps=0)
    result = pair_events([origin, origin + 2], [origin + shift, origin + 3], rule)
    assert [(pair.dt, pair.status) for pair in result] == [(shift, AGREE), (Fraction(1), DIFFER)]
