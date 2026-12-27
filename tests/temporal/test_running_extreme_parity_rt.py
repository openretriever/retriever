# SPDX-License-Identifier: Apache-2.0
"""Live and batch running extremes agree wherever batch can decide."""

import operator

import numpy as np
import pytest

import retriever.temporal as rt
from retriever import Behavior

GAP = np.nan
T, F, U = 1, 0, -1

# Limit 5. The extreme is 7. "at" hides the extreme behind the gap.
TRACES = {
    "none": ([3.0, 4.0, 7.0, 4.0], [T, T, F, F], [T, T, F, F]),
    "before": ([3.0, GAP, 7.0, 4.0], [T, T, F, F], [T, U, F, F]),
    "at": ([3.0, 4.0, GAP, 4.0], [T, T, T, T], [T, T, U, U]),
    "after": ([3.0, 7.0, GAP, 4.0], [T, F, F, F], [T, F, F, F]),
    "first": ([GAP, 7.0, 4.0, 4.0], [U, F, F, F], [U, F, F, F]),
}


def both(rule, values, backend="numpy"):
    times = np.arange(len(values), dtype=float)
    live = rule(Behavior.sampled(times, values))
    codes = [U if (v := live.at(t)) is None else int(v) for t in times]
    result = rt.evaluate_batch(
        rule(rt.input_signal("x")), {"x": [values]}, times, backend=backend
    ).to_host()
    return codes, result.truth["rule"][0].tolist()


@pytest.mark.parametrize("backend", ["numpy", "torch", "jax"])
@pytest.mark.parametrize("name", TRACES)
def test_limit_on_a_running_extreme(name, backend):
    pytest.importorskip(backend)
    values, live, batch = TRACES[name]
    flipped = [-v for v in values]
    for rule, samples in (
        (lambda x: x.running_max() <= 5, values),
        (lambda x: x.running_max() < 5, values),
        (lambda x: ~(x.running_max() > 5), values),
        (lambda x: x.running_min() >= -5, flipped),
        (lambda x: x.running_min() > -5, flipped),
    ):
        assert both(rule, samples, backend) == (live, batch)


def test_a_reached_level_stays_reached_through_a_gap():
    rule = [3.0, GAP, 1.0]
    assert both(lambda x: x.running_max() >= 2, rule) == ([T, T, T], [T, T, T])
    assert both(lambda x: x.running_min() <= 4, rule) == ([T, T, T], [T, T, T])


def test_a_gap_never_certifies_a_limit():
    for values, _, _ in TRACES.values():
        live, batch = both(lambda x: x.running_max() <= 5, values)
        gaps = np.cumsum(np.isnan(values)) > 0
        assert T not in np.asarray(batch)[gaps]
        assert all(b in (U, v) for v, b in zip(live, batch, strict=True))


@pytest.mark.parametrize("op", ["lt", "le", "gt", "ge"])
@pytest.mark.parametrize("method", ["running_max", "running_min"])
def test_batch_decides_exactly_when_no_missing_reading_can_change_the_answer(
    op, method
):
    rng = np.random.default_rng(7)
    traces = rng.integers(3, 8, (60, 6)).astype(float)
    traces[rng.random(traces.shape) < 0.3] = GAP

    def truth(values):
        rule = getattr(operator, op)(getattr(rt.input_signal("x"), method)(), 5)
        result = rt.evaluate_batch(rule, {"x": values}, np.arange(6.0))
        return result.truth["rule"]

    # The rule is monotone in every reading, so two fills cover all the others.
    low, high = (truth(np.where(np.isnan(traces), v, traces)) for v in (-99.0, 99.0))
    np.testing.assert_array_equal(truth(traces), np.where(low == high, low, U))


def test_two_running_extremes_and_a_missing_limit():
    x, y = rt.input_signal("x"), rt.input_signal("y")
    rules = {"order": x.running_min() <= y.running_max(), "limit": x.running_max() <= y}
    signals = {"x": [[3.0, GAP, 7.0]], "y": [[4.0, GAP, 5.0]]}
    result = rt.evaluate_batch(rules, signals, [0, 1, 2]).to_host()
    assert result.truth["order"].tolist() == [[T, T, T]]
    assert result.truth["limit"].tolist() == [[T, U, F]]
