"""Temporal and mask operations agree during sampled and stepwise evaluation."""

import math

import pytest

np = pytest.importorskip("numpy")

from retriever.flow import always, sequence
from retriever.flow.step_program import step_program
from retriever.flow.types import Behavior


def compare(graph, times, expected):
    assert [graph.at(t) for t in times] == expected
    assert step_program(graph).replay(times)[1] == expected
    assert step_program(graph, schedule="tick").replay(times)[1] == expected


def test_always_holds_unknown_until_failure_and_latches_failure():
    times = list(range(5))
    signal = Behavior.sampled(times, [1., math.nan, 1., 0., 1.]) > 0
    compare(always(signal), times, [True, None, None, False, False])


def test_sequence_requires_later_samples_and_ignores_early_stages():
    times = list(range(6))
    a = Behavior.sampled(times, [False, True, False, False, False, False])
    b = Behavior.sampled(times, [True, True, None, True, False, False])
    c = Behavior.sampled(times, [True, True, True, True, True, False])
    compare(sequence(a, b, c), times, [False, False, False, False, True, True])
    compare(sequence(a), times, [False, True, True, True, True, True])
    with pytest.raises(ValueError, match="stage"):
        sequence()


def test_empty_schedule_has_no_temporal_observations():
    value = Behavior.sampled([], np.empty(0, dtype=bool))
    for graph in (always(value), sequence(value, value)):
        assert graph.at(0) is None
        compare(graph, [], [])


def test_empty_and_partial_selections_follow_native_mask_semantics():
    times = list(range(5))
    mask = Behavior.sampled(times, np.ma.array(
        [[False, False], [True, False], [False, True], [True, True], [True, False]],
        mask=[[0, 0], [0, 0], [0, 0], [0, 0], [0, 1]],
    ))
    expr = Behavior.sampled(times, [[0., math.nan], [1., math.nan], [0., math.nan],
                                    [0., math.nan], [1., 0.]]) > 0
    compare(mask.count(), times, [0, 1, 1, 2, None])
    compare(mask.each(expr), times, [True, True, None, False, None])


def test_numeric_mask_uses_truth_values_and_treats_nan_as_unknown():
    times = [0., 1., 2.]
    mask = Behavior.sampled(times, [[1., 2.], [math.nan, 1.], [0., 0.]])
    predicate = Behavior.sampled(times, [[True, False]] * 3)
    compare(mask.count(), times, [2, None, 0])
    compare(mask.each(predicate), times, [False, None, True])

@pytest.mark.parametrize("missing", [None, math.nan, np.ma.masked])
def test_empty_selection_is_true_even_with_wholly_missing_predicate(missing):
    times = [0., 1., 2., 3.]
    mask = Behavior.sampled(times, np.ma.array(
        [[False, False], [False, True], [False, False], [True, True]],
        mask=[[0, 0], [0, 0], [0, 1], [0, 1]],
    ))
    expr = Behavior.constant(missing)
    compare(mask.each(expr), times, [True, None, None, None])


def test_selected_predicates_keep_three_valued_reduction():
    times = [0., 1., 2.]
    mask = Behavior.sampled(times, [[True, True]] * 3)
    expr = Behavior.sampled(times, [[False, math.nan], [True, math.nan], [True, True]])
    compare(mask.each(expr), times, [False, None, True])
