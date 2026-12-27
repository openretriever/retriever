# SPDX-License-Identifier: Apache-2.0
"""A masked reading stays missing in every container that can hold it."""

from collections import deque

import numpy as np
import pytest

import retriever.temporal as rt
from retriever import Behavior
from retriever.temporal import _gate
from retriever.temporal._array import Arrays
from retriever.types import TriBool

TIMES = [0.0, 1.0, 2.0]
GAP = [False, True, False]
ROW = np.ma.array([1.0, 1.0, 1.0], mask=GAP)
COUNT = np.ma.array([1, 99, 1], mask=GAP)
FLAG = np.ma.array([True, True, True], mask=GAP)
PLAIN = np.array([1.0, 1.0, 1.0])
T, F, U = 1, 0, -1


def cells(*items):
    """An object array that keeps each item as it is, a masked scalar too."""
    out = np.empty(len(items), dtype=object)
    for i, item in enumerate(items):
        out[i] = item
    return out


def codes(rule, values, **options):
    result = rt.evaluate_batch(rule, {"x": values}, TIMES, **options)
    return result.truth["rule"].tolist()


@pytest.mark.parametrize(
    "values,expected",
    [
        (ROW[None, :], [[T, U, T]]),
        ([ROW], [[T, U, T]]),
        ((ROW,), [[T, U, T]]),
        (deque([ROW]), [[T, U, T]]),
        ([COUNT], [[T, U, T]]),
        ([ROW, PLAIN], [[T, U, T], [T, T, T]]),
        ([PLAIN, [1, 1, 1], COUNT], [[T, T, T], [T, T, T], [T, U, T]]),
        ([ROW, [None, 1.0, -1.0]], [[T, U, T], [U, T, F]]),
        ([ROW, [1.0, np.ma.masked, 1.0]], [[T, U, T], [T, U, T]]),
        ([[1.0, np.ma.masked, 1.0]], [[T, U, T]]),
        ([[1, np.ma.masked, None]], [[T, U, U]]),
        ([list(ROW), tuple(COUNT)], [[T, U, T], [T, U, T]]),
        ([[np.ma.array(1.0, mask=m) for m in GAP]], [[T, U, T]]),
        ([np.ma.array(PLAIN)], [[T, T, T]]),
        ([[1.0, None, 1.0]], [[T, U, T]]),
        (cells(1.0, np.ma.array(1.0, mask=True), -1.0)[None, :], [[T, U, F]]),
        ([cells(1, np.ma.array(99, mask=True), None), PLAIN], [[T, U, U], [T, T, T]]),
        (np.ma.array(cells(7, np.ma.array(7, mask=True), 1), mask=[1, 0, 0]), [[U, U, T]]),
    ],
)
def test_numeric_rows(values, expected):
    x = rt.input_signal("x")
    assert codes(x >= 0, values) == expected
    assert codes(x < 5, values) == [[T if c == F else c for c in r] for r in expected]


@pytest.mark.parametrize("gap", [np.ma.masked, np.ma.array(9.0, mask=True)])
def test_a_masked_scalar_beside_flags_has_no_type(gap):
    x, p = rt.input_signal("x"), rt.input_signal("x", dtype=bool)
    # A False flag is not the margin 0, also beside a masked float.
    for rule in (p, p.window_min(0.0), (p * 1).minimum(p * 1) >= 1):
        assert codes(rule, [gap, False, True]) == codes(rule, [None, False, True]) == [[U, F, T]]
    for mixed in ([gap, False, 2.0], [ROW, np.array([True, False, True])]):
        with pytest.raises(TypeError, match="holds flags"):
            codes(x >= 0, mixed)
    assert codes(p.ne(0), [[False, gap, False]]) == [[F, U, F]]
    assert codes(p >= 0, [[False, gap, True]]) == [[T, U, T]]
    rows = [[gap, True, True], [True, True, False]]
    assert codes(p <= 5, rows) == [[U, T, T], [T, T, T]]


def test_an_object_matrix_is_read_cell_by_cell():
    row = cells(1.0, np.ma.array(1.0, mask=True), -1.0)
    assert codes(rt.input_signal("x") >= 0, np.matrix(row)) == [[T, U, F]]


def test_hidden_values_never_decide_a_history():
    x = rt.input_signal("x")
    for values in (COUNT[None, :], [COUNT], [list(COUNT)], [[*COUNT]]):
        assert codes(rt.always(x <= 5), values) == [[T, U, U]]
        assert codes(rt.eventually(x > 5), values) == [[F, U, U]]


def test_flag_rows():
    typed = rt.input_signal("x", dtype=bool)
    for values in (FLAG[None, :], [FLAG], [list(FLAG)], [[True, np.ma.masked, True]]):
        assert codes(typed, values) == [[T, U, T]]
        assert codes(~typed, values) == [[F, U, F]]
    mixed = [FLAG, [True, float("nan"), False]]
    assert codes(~typed, mixed) == [[F, U, F], [F, U, T]]
    yes, no = TriBool.TRUE, TriBool.FALSE
    for rule, values, expected in (
        (typed, [True, None, np.ma.masked, False], [T, U, U, F]),
        (~typed, [True, None, np.ma.masked, False], [F, U, U, T]),
        (typed, [yes, None, np.ma.masked, no], [T, U, U, F]),
    ):
        result = rt.evaluate_batch(rule, {"x": [values]}, [0.0, 1.0, 2.0, 3.0])
        assert result.truth["rule"].tolist() == [expected]
    # The value under a mask has no type.
    hidden = np.ma.array([True, 7, True], mask=GAP, dtype=object)
    assert codes(~typed, [hidden]) == [[F, U, F]]


def test_bound_leaves_and_truth_arrays():
    x, limit = rt.input_signal("x"), Behavior.sampled(TIMES, PLAIN)
    bound = rt.evaluate_batch(x >= limit, {"x": 1.0, limit: [[v] * 3 for v in ROW]}, TIMES)
    assert bound.truth["rule"].tolist() == [[T] * 3, [U] * 3, [T] * 3]
    assert codes(x.prev(initial=None) >= 0, [PLAIN]) == [[U, T, T]]
    for values in ([FLAG], (FLAG,), [list(FLAG)], [[True, np.ma.masked, True]]):
        assert rt.TruthArray(values).codes.tolist() == [[T, U, T]]


@pytest.mark.parametrize(
    "values",
    [[ROW, ROW[:2]], [ROW, ROW[:1]], [ROW, PLAIN[:2]], [ROW, None], [ROW, [ROW]]],
)
def test_rows_of_unequal_length_are_rejected(values):
    with pytest.raises(ValueError, match="equal length"):
        codes(rt.input_signal("x") >= 0, values)


def test_masks_that_have_no_unknown_form_are_rejected():
    x = rt.input_signal("x")
    falling = [[1.0, -1.0, 1.0]]
    keep = np.ma.array([True, False, True], mask=GAP)
    cell = cells(True, np.ma.array(False, mask=True), True)
    for active in (
        keep,
        [keep],
        [[True, np.ma.masked, True]],
        cell,
        cell[None, :],
        [cell],
        np.ma.array(cell),
        np.matrix(cell),
        memoryview(cell),
        [memoryview(cell)],
    ):
        with pytest.raises(ValueError, match="masked"):
            codes(x >= 0, falling, active=active)
    assert codes(x >= 0, falling, active=np.ma.array([True] * 3)) == [[T, F, T]]

    for times in (np.ma.array(TIMES, mask=GAP), [0.0, np.ma.masked, 2.0]):
        with pytest.raises(ValueError, match="time"):
            rt.evaluate_batch(x >= 0, {"x": [PLAIN]}, times)
        with pytest.raises(ValueError, match="time"):
            rt.prepare_clock(times)
    with pytest.raises(TypeError, match="masked"):
        rt.TruthArray.from_masks(FLAG, np.zeros(3, bool))


def test_a_memoryview_is_an_array_and_not_a_list_of_rows():
    assert codes(rt.input_signal("x") >= 0, memoryview(PLAIN[None, :].copy())) == [[T, T, T]]


@pytest.mark.parametrize("kind", [float, np.float16, np.int32, np.int64])
def test_plain_rows_are_not_searched_one_number_at_a_time(monkeypatch, kind):
    calls = []
    real = _gate._is_row
    monkeypatch.setattr(_gate, "_is_row", lambda x: calls.append(1) or real(x))
    rows = [[kind(i % 100) for i in range(1000)] for _ in range(20)]
    result = rt.evaluate_batch(rt.input_signal("x") >= 0, {"x": rows}, np.arange(1000.0))
    assert result.verdicts["rule"].tolist() == [True] * 20
    assert len(calls) < 200


def test_the_device_boundary_rejects_masked_values():
    # Every backend stages raw input here, so none of them can drop a mask.
    for values in (ROW, np.ma.masked):
        with pytest.raises(TypeError, match="masked"):
            Arrays().stage(values)
    for values in ([ROW], [[ROW]], [1.0, np.ma.masked]):
        assert np.isnan(Arrays().stage(values)[..., 1]).all()
    assert Arrays().stage([np.ma.array(PLAIN)]).tolist() == [PLAIN.tolist()]


@pytest.mark.parametrize("backend", ["torch", "jax"])
def test_tensor_backends_read_a_masked_value_as_a_gap(backend):
    pytest.importorskip(backend)
    x = rt.input_signal("x")
    for values in (ROW[None, :], [ROW], (ROW,), [[1.0, np.ma.masked, 1.0]]):
        assert codes(x >= 0, values, backend=backend) == [[T, U, T]]


def test_a_sampled_behavior_rejects_masked_times():
    late = [0.0, np.ma.array(1.0, mask=True), 2.0]
    for times in (np.ma.array(TIMES, mask=GAP), late, tuple(late)):
        with pytest.raises(ValueError, match="masked"):
            Behavior.sampled(times, PLAIN)
    shown = Behavior.sampled(np.ma.array(TIMES), PLAIN)
    assert shown.at(1.5) == 1.0
