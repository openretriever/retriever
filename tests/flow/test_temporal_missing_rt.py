# SPDX-License-Identifier: Apache-2.0
"""An incomplete measurement cannot prove that a physical limit was met."""

import numpy as np
import pytest

import retriever.temporal as rt
from retriever import Behavior


def reductions(x):
    return {
        "window_min": x.window_min(1),
        "window_max": x.window_max(1),
        "sustained_for": x.sustained_for(1),
        "minimum": x.minimum(x.prev()),
        "maximum": x.maximum(x.prev()),
    }


@pytest.mark.parametrize("gap", [None, np.nan, np.ma.masked])
@pytest.mark.parametrize("gap_index", [0, 1])
@pytest.mark.parametrize("reading", [-5.0, 0.0, 3.0])
def test_a_bound_is_not_an_exact_measurement(gap, gap_index, reading):
    values = [reading, reading]
    if gap is np.ma.masked:
        values = np.ma.array(values, mask=np.arange(2) == gap_index)
    else:
        values[gap_index] = gap
    x = Behavior.sampled([0, 1], values)
    for name, rule in reductions(x).items():
        assert rule.at(1) is None, name
        assert (rule <= 5).at(1) is None, name
        assert (rule >= -10).at(1) is None, name


@pytest.mark.parametrize("backend", ["numpy", "torch", "jax"])
def test_a_gap_leaves_each_limit_open_in_a_batch_too(backend):
    pytest.importorskip(backend)
    x = rt.input_signal("x")
    rules = reductions(x)
    checks = {name: rule <= 5 for name, rule in rules.items()}
    checks.update({f"lower_{name}": rule >= -10 for name, rule in rules.items()})
    result = rt.evaluate_batch(
        checks, {"x": [[np.nan, 3.0], [np.nan, -5.0]]}, [0, 1], backend=backend
    ).to_host()
    for name in checks:
        assert result.truth[name][:, 1].tolist() == [-1, -1], name

    result = rt.evaluate_batch(
        rules, {"x": [[np.nan, 3.0], [np.nan, -5.0]]}, [0, 1], backend=backend
    ).to_host()
    for name in rules:
        assert result.truth[name].tolist() == [[-1, -1], [-1, -1]], name
        assert (result.values_lo[name] == -np.inf).all(), name
        assert (result.values_hi[name] == np.inf).all(), name


def test_boolean_predicates_decide_violations_and_gaps_expire():
    times = [0, 1, 2, 3, 4]
    force = Behavior.sampled(times, [3.0, np.nan, 8.0, 2.0, 3.0])
    safe = force <= 5
    hazard = force > 5
    for rule, expected in (
        (rt.always(safe), [True, None, False, False, False]),
        (rt.eventually(hazard), [False, None, True, True, True]),
        (safe.window_min(1), [True, None, False, False, True]),
        (hazard.window_max(1), [False, None, True, True, False]),
        (safe.sustained_for(1), [False, None, False, False, True]),
        (force.window_min(1), [3, None, None, 2, 2]),
        (force.window_max(1), [3, None, None, 8, 3]),
        (force.sustained_for(1), [-np.inf, None, None, 2, 2]),
    ):
        assert [rule.at(t) for t in times] == expected
    assert rt.always(force.margin_below(5) >= 0).at(2) is False
    # These older summaries explicitly skip gaps.
    assert force.running_max().at(1) == force.running_min().at(1) == 3


def test_numeric_masks_are_local_to_each_channel():
    x = Behavior.sampled(
        [0, 1], np.ma.masked_invalid([[np.nan, 2.0, np.nan], [3.0, 2.0, -5.0]])
    )
    for name, rule in reductions(x).items():
        result = rule.at(1)
        np.testing.assert_array_equal(
            np.ma.getmaskarray(result), [True, False, True], err_msg=name
        )
        assert result[1] == 2.0
    for rule in (rt.always(x <= 0), (x <= 0).window_min(1), (x <= 0).sustained_for(1)):
        assert rule.at(1).tolist() == [False, False, None]
    assert rt.eventually(x > 0).at(1).tolist() == [True, True, None]


def test_missing_sample_before_first_array_is_not_discarded():
    x = Behavior.sampled(
        [0, 1, 2], [None, np.array([3.0, -5.0]), np.array([2.0, 1.0])]
    )
    for rule in (x.window_min(1), x.window_max(1), x.sustained_for(1)):
        assert np.ma.getmaskarray(rule.at(1)).all()
        assert not np.ma.getmaskarray(rule.at(2)).any()


def test_irregular_dwell_keeps_the_boundary_sample_until_its_replacement():
    times = [0.0, 0.3, 1.2, 1.3, 2.3]
    force = Behavior.sampled(times, [None, 8.0, 2.0, 4.0, 3.0])
    # At 1.2 the trailing window starts at 0.2. The dwell still needs the
    # reading at 0.0 to establish what held at the start of that interval.
    assert force.window_min(1).at(1.2) == 2.0
    assert [force.sustained_for(1).at(t) for t in times] == [None, None, None, 2, 3]
    safe = (force <= 5).sustained_for(1)
    assert [safe.at(t) for t in times] == [False, False, False, False, True]
    for rule in (force.sustained_for(0), force.window_max(0), force.window_min(0)):
        assert [rule.at(t) for t in times] == [None, 8.0, 2.0, 4.0, 3.0]


def test_margin_masks_broadcast_across_every_operand():
    row = Behavior.sampled([0], np.array([[[3.0, np.nan]]]))
    col = Behavior.sampled([0], np.array([[[np.nan], [-5.0]]]))
    limit = Behavior.sampled([0], [1.0])
    for combine, expected in ((Behavior.minimum, -5.0), (Behavior.maximum, 3.0)):
        value = combine(combine(row, col), limit).at(0)
        assert value.tolist() == [[None, None], [expected, None]]
        assert combine(combine(row, col), limit.prev()).at(0) is None
