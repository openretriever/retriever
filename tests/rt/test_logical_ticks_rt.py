# SPDX-License-Identifier: Apache-2.0
"""Each Rate flow runs once at each of its ticks, for any start of the logical clock."""

import itertools
import math
from fractions import Fraction

import pytest

from retriever.flow import Flow, Hybrid, Latest, Pipeline, Rate, Tick, io
from retriever.ir.clock_algebra import CoveringClock
from retriever.registry.pipeline import build_pipeline_flow, register_pipeline

# Exact values as text, so that the expected ticks have no float error.
STARTS = ["0", "1000", "1700000000", "1700000000.1"]
RATES = ["1", "3", "7", "10", "30", "50", "100", "200", "1000"]
FRACTIONAL = ["0.1", "1/3", "2.5", "29.97", "33.333", "59.94"]


@io
class Value:
    value: int


class Source(Flow[None, Value]):
    def reset(self):
        self.i = 0

    def step(self, _):
        self.i += 1
        return Value(value=self.i)


class Relay(Flow[Value, Value]):
    def step(self, inputs):
        return Value(value=inputs.value)


def name(hz):
    return "hz" + hz.replace(".", "_").replace("/", "_")


def sources(rates, clock=Rate):
    with Pipeline() as pipe:
        for hz in rates:
            (Source() @ clock(float(Fraction(hz)))).named(name(hz))
    return pipe


def instants(rates, start, stop):
    """Exact tick times in [start, stop), each with the rates that tick there."""
    out = {}
    for hz in rates:
        rate = Fraction(hz)
        for k in range(math.ceil(start * rate), math.ceil(stop * rate)):
            out.setdefault(k / rate, set()).add(name(hz))
    return sorted(out.items())


def check(results, expected):
    assert [set(r.executed) for r in results] == [ran for _, ran in expected]
    for result, (t, _) in zip(results, expected, strict=True):
        assert abs(result.now - float(t)) <= 2 * math.ulp(float(t))


def check_run(rates, start, seconds, clock=Rate):
    start, stop = Fraction(start), Fraction(start) + seconds
    results = sources(rates, clock).run_logical(float(stop), start=float(start))
    check(results, instants(rates, start, stop))


@pytest.mark.parametrize("clock", [Rate, Tick])
@pytest.mark.parametrize("hz", RATES + FRACTIONAL)
@pytest.mark.parametrize("start", STARTS)
def test_one_rate_runs_at_each_tick(start, hz, clock):
    # The run ends on a tick of most rates. That tick is not part of the run.
    check_run([hz], start, 300 / Fraction(hz), clock)


@pytest.mark.parametrize(
    # Ticks of 33.333 Hz can be closer to other ticks than the floats at a Unix time.
    "pair", itertools.combinations(RATES + [hz for hz in FRACTIONAL if hz != "33.333"], 2), ids="-".join,
)
@pytest.mark.parametrize("start", STARTS)
def test_two_rates_share_their_common_ticks(start, pair):
    check_run(pair, start, min(4 / min(map(Fraction, pair)), 300 / max(map(Fraction, pair))))


@pytest.mark.parametrize("start", STARTS)
def test_all_rates_together(start):
    check_run(RATES, start, 2)


@pytest.mark.parametrize("start", STARTS)
def test_a_split_run_has_each_tick_once(start):
    start = Fraction(start)
    pipe = sources(["7", "10", "200"])
    results = []
    for k in range(20):
        results += pipe.run_logical(float(start + Fraction(k + 1, 10)), start=float(start + Fraction(k, 10)))
    check(results, instants(["7", "10", "200"], start, start + 2))


@pytest.mark.parametrize("start", STARTS)
def test_hybrid_runs_at_its_ticks_and_on_arrivals(start):
    start = Fraction(start)
    with Pipeline() as pipe:
        source = (Source() @ Rate(3)).named("hz3")
        hybrid = (Relay() @ Hybrid(50, trigger=["value"])).named("hz50")
        (Source() @ Rate(1000)).named("hz1000")
        source.then(hybrid, sync=Latest())
    expected = instants(["3", "50", "1000"], start, start + 2)
    for _, ran in expected:
        if "hz3" in ran:
            ran.add("hz50")
    check(pipe.run_logical(float(start + 2), start=float(start)), expected)


@pytest.mark.parametrize("start", STARTS)
def test_nested_flows_keep_their_rates(start):
    @register_pipeline("logical_ticks_inner", overwrite=True)
    def build():
        with Pipeline("inner") as inner:
            (Source() @ Rate(7)).named("hz7")
        return inner

    with Pipeline() as pipe:
        (build_pipeline_flow("logical_ticks_inner") @ Rate(1)).named("group")
        (Source() @ Rate(50)).named("hz50")
    start = Fraction(start)
    results = pipe.run_logical(float(start + 2), start=float(start))
    ran = [set(r.executed) - {"group"} | set(r.children["group"].executed) for r in results]
    assert ran == [names for _, names in instants(["7", "50"], start, start + 2)]


@pytest.mark.parametrize("hz", RATES + FRACTIONAL)
@pytest.mark.parametrize("start", STARTS)
def test_manual_steps_on_the_ticks_run_each_time(start, hz):
    rate = Fraction(hz)
    first = float(Fraction(math.ceil(Fraction(start) * rate)) / rate)
    by_time, by_length = sources([hz]), sources([hz])
    by_length.step(now=first - 0.25 / float(rate), honor_rates=True)
    by_length.step(dt=0.25 / float(rate), honor_rates=True)
    for k in range(300):
        assert by_time.step(now=first + k / float(rate), honor_rates=True).executed == [name(hz)]
        assert by_length.step(dt=1 / float(rate), honor_rates=True).executed == [name(hz)]


@pytest.mark.parametrize("start", STARTS)
def test_short_manual_steps_run_each_rate_at_its_ticks(start):
    start = Fraction(start)
    rates = ["1", "10", "50", "200"]
    by_time, by_length = sources(rates), sources(rates)
    expected = dict(instants(rates, start, start + 2))
    for k in range(2000):
        now = {"now": float(start)} if k == 0 else {"dt": 0.001}
        names = expected.get(start + Fraction(k, 1000), set())
        assert set(by_length.step(**now, honor_rates=True).executed) == names
        assert set(by_time.step(now=float(start) + k / 1000, honor_rates=True).executed) == names


@pytest.mark.parametrize("start", ["1700000000", "1700000000.1"])
@pytest.mark.parametrize("rates", [["1000", "1001"], ["999.9", "1000"], ["33.333", "1000"], ["100000"], ["1000000"]],
                         ids="-".join)
def test_ticks_near_the_float_spacing_are_not_lost(start, rates):
    # Two ticks can be one step here, but each flow still runs once for each of its ticks.
    start = Fraction(start)
    stop = start + min(2, 5000 / max(map(Fraction, rates)))
    results = sources(rates).run_logical(float(stop), start=float(start))
    assert all(r.executed for r in results)
    assert all(a.now < b.now for a, b in zip(results, results[1:], strict=False))
    for hz in rates:
        assert sum(name(hz) in r.executed for r in results) == len(instants([hz], start, stop))


@pytest.mark.parametrize("start", ["0", "1700000000.1"])
def test_a_long_run_loses_no_tick(start):
    start, stop = Fraction(start), Fraction(start) + 600
    results = sources(["7", "50"]).run_logical(float(stop), start=float(start))
    check(results, instants(["7", "50"], start, stop))


@pytest.mark.parametrize("start", ["0", "1700000000.1"])
def test_twenty_minutes_of_windows_have_each_tick_once(start):
    start = Fraction(start)
    cover = CoveringClock(rates_hz=(30.0, 1000.0))
    edges = [float(start + Fraction(k, 10)) for k in range(12_001)]
    count = sum(len(cover.ticks(a, b)) for a, b in zip(edges, edges[1:], strict=False))
    assert count == len(cover.ticks(edges[0], edges[-1])) == 1200 * (1000 + 30 - 10)


@pytest.mark.parametrize("rates", [(7.0,), (1000.0,), (10.0, 30.0), (3.0, 7.0, 29.97, 200.0)])
def test_the_times_of_a_run_from_zero_do_not_change(rates):
    # Recorded runs hold these exact floats.
    expected = []
    for t in sorted(k * (1.0 / hz) for hz in rates for k in range(math.ceil(20.05 * hz))):
        if not expected or t - expected[-1] > 1e-9:
            expected.append(t)
    results = sources([str(hz) for hz in rates]).run_logical(20.05)
    assert [r.now for r in results] == expected
