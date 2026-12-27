# SPDX-License-Identifier: Apache-2.0
"""A recording gives the same answer with and without filled ticks at its end."""

import numpy as np
import pytest

import retriever.temporal as rt
from retriever import Behavior

BACKENDS = ["numpy", "torch", "jax"]
nan = np.nan
x, y = rt.input_signal("x"), rt.input_signal("y")
p, q = rt.input_signal("p", dtype=bool), rt.input_signal("q", dtype=bool)
high, low = x > 0.5, y <= 0.5

UNTIL = {
    "until": rt.until(p, p.prev(False)),
    "bounded": rt.until(p, q, within=(1.0, 2.0)),
    "negated": ~rt.until(p, q),
    "nested": rt.always(q | rt.eventually(rt.until(p, q)).prev(False)),
    "inside until": rt.until(p, rt.until(q, p, within=1.0)),
}
RULES = {
    "number": x - 0.5,
    "always": rt.always(high),
    "always within": rt.always(high, within=0.4),
    "eventually": rt.eventually(high),
    "once_within": rt.once_within(p, 0.4),
    "implies": p >> low,
    "since": rt.since(p, high),
    "sustained_until": rt.sustained_until(p, high, within=0.6),
    "held_for": p.held_for(0.3),
    "sustained_for": high.sustained_for(0.3),
    "sequence": rt.sequence(p, high, q),
    "in_order": rt.in_order(p, high, q),
    "first_before": rt.first_before(p, high),
    "first": rt.first("q") < rt.first(low),
    "after first": ~rt.first_before(p, q).prev(False),
    "latch": p.latch(reset=q),
    "prev": p | p.prev(False),
    "running": x.running_max() - y.running_min() > 0.2,
    "window": x.window_max(0.5) - y.window_min(0.5),
    "band": x.band_margin(lo=-1.0, hi=1.0, tol=0.1),
    "clock": (Behavior.time() < 0.5) | (abs(x - x.prev()) <= 1.0),
    "presence": x.is_set() | p.is_missing(),
}
SAME = ("verdicts", "margin_lo", "margin_hi", "rule_first_violation_tick")
SAME += ("rule_first_violation_time", "unknown_count", "observed_margin", "worst_margin_tick")
SUMMARY = ("overall_verdict", "first_violation_tick", "first_violated_rule")
SUMMARY += ("overall_unknown_count", "overall_worst_tick", "overall_worst_rule")


def check(rules, signals, times, backend, **kwargs):
    return rt.evaluate_batch(rules, signals, times, backend=backend, **kwargs).to_host()


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("name", UNTIL)
def test_a_rule_with_until_takes_no_active_mask(name, backend):
    pytest.importorskip(backend)
    signals = {"p": [True, None], "q": [False, None]}
    rules = {"plain": rt.always(p), name: UNTIL[name]}
    for active in ([True, False], [True, True], True):
        with pytest.raises(ValueError, match=r"until\(\) takes no active mask.*own call"):
            check(rules, signals, [0.0, 1.0], backend, active=active)


@pytest.mark.parametrize("backend", BACKENDS)
def test_until_sees_no_goal_after_the_end_of_a_recording(backend):
    pytest.importorskip(backend)
    rule = UNTIL["until"]
    assert check(rule, {"p": [True]}, [0.0], backend).overall_verdict.tolist() == [False]
    # At the last sample only a delay of zero can still hold.
    for within, expected in ((None, True), (2.0, True), ((0.0, 2.0), True), ((1.0, 2.0), False)):
        out = check(rt.until(p, p, within=within), {"p": [True]}, [0.0], backend)
        assert out.overall_verdict.tolist() == [expected]


@pytest.mark.parametrize("filled", ["missing", "last", "random"])
@pytest.mark.parametrize("backend", BACKENDS)
def test_filled_ticks_do_not_change_an_answer(backend, filled):
    """The filled readings themselves must not matter either."""
    pytest.importorskip(backend)
    rng = np.random.default_rng([8, len(filled)])
    # JAX compiles again for each length.
    rounds, lanes = (1, 1) if backend == "jax" else (12, 5)
    for _ in range(rounds):
        n = int(rng.integers(4, 12))
        times = np.cumsum(rng.uniform(0.05, 0.4, n)) + rng.choice([0.0, 1.7e9])
        ends = np.append(rng.integers(1, n, lanes), n)
        numbers = {k: rng.choice([-2.0, 0.0, 0.5, 0.7, 3.0, nan], (lanes + 1, n)) for k in "xy"}
        states = np.array([True, False, None], object)
        flags = {k: rng.choice(states, (lanes + 1, n)) for k in "pq"}
        signals = numbers | flags
        active = np.arange(n) < ends[:, None]
        for rows in signals.values():
            for row, end in zip(rows, ends, strict=True):
                if filled != "random":
                    row[end:] = row[end - 1] if filled == "last" else None
        for aggregation in ("all", "final"):
            batch = check(RULES, signals, times, backend, active=active, aggregation=aggregation)
            for lane, end in enumerate(ends):
                own = {k: rows[lane, :end] for k, rows in signals.items()}
                one = check(RULES, own, times[:end], backend, aggregation=aggregation)
                for name in RULES:
                    np.testing.assert_array_equal(batch.truth[name][lane, :end], one.truth[name][0])
                    for key in SAME:
                        left, right = getattr(batch, key)[name][lane], getattr(one, key)[name][0]
                        np.testing.assert_equal(left, right, err_msg=f"{key} of {name}")
                for key in SUMMARY:
                    np.testing.assert_equal(getattr(batch, key)[lane], getattr(one, key)[0], key)


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_filled_integer_stays_an_integer(backend):
    """The guide says to fill integers with None or a mask."""
    pytest.importorskip(backend)
    rule, big = x * x + 1 > x * x, 94906267
    times, active = [0.0, 1.0, 2.0], [True, True, False]
    alone = check(rule, {"x": [big, big]}, times[:2], backend)
    assert alone.overall_verdict.tolist() == [None]
    for row in ([big, big, None], np.ma.array([big, big, 0], mask=[0, 0, 1])):
        batch = check(rule, {"x": row}, times, backend, active=active)
        assert batch.overall_verdict.tolist() == [None]
