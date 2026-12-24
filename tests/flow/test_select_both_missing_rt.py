# SPDX-License-Identifier: Apache-2.0
"""An array control over two missing branches gives a missing value."""

import numpy as np
import pytest

from retriever.flow.types import Behavior
from retriever.rt.step import step_program

CONTROL = np.array([True, False, True])
RESULTS = {
    "alone": (lambda s: s, [2.0, 3.0, 2.0]),
    "sum": (lambda s: s + 1.0, [3.0, 4.0, 3.0]),
    "reflected": (lambda s: 1.0 - s, [-1.0, -2.0, -1.0]),
    "comparison": (lambda s: s <= 2.0, [True, False, True]),
    "reduction": (lambda s: (s <= 2.0).any(), True),
    "nested": (lambda s: Behavior.select(CONTROL[::-1], s, s) + 1.0, [3.0, 4.0, 3.0]),
    "one branch": (lambda s: Behavior.select(CONTROL, s, 5.0), [2.0, 5.0, 2.0]),
}


def two_missing_branches(name):
    v = Behavior.sampled([1.0], np.full((1, 3), 2.0))
    w = Behavior.sampled([1.0], np.full((1, 3), 3.0))
    return {"v": v, "w": w}, RESULTS[name][0](Behavior.select(CONTROL, v, w))


def is_missing(value):
    return value is None or bool(np.ma.getmaskarray(value).all())


@pytest.mark.parametrize("name", [n for n in RESULTS if n != "one branch"])
@pytest.mark.parametrize("path", ["at", "step"])
def test_two_missing_branches_give_a_missing_value(name, path):
    inputs, rule = two_missing_branches(name)
    if path == "at":
        before, after = rule.at(0.0), rule.at(1.0)
    else:
        before, after = step_program(rule, inputs=inputs).replay([0.0, 1.0])[1]
    assert is_missing(before)
    assert np.array_equal(after, RESULTS[name][1])


def test_a_default_fills_two_missing_branches():
    _, rule = two_missing_branches("alone")
    assert np.array_equal(rule.default(0.0).at(0.0), [0.0, 0.0, 0.0])


def test_a_known_branch_beside_two_missing_ones_stays_known():
    _, rule = two_missing_branches("one branch")
    assert rule.at(0.0).tolist() == [None, 5.0, None]


@pytest.mark.parametrize("name", RESULTS)
def test_a_batch_row_equals_one_step(name):
    inputs, rule = two_missing_branches(name)
    program = step_program(rule, inputs=inputs, schedule="tick")
    full = {"v": np.full((2, 3), 2.0), "w": np.full((2, 3), 3.0)}
    for columns in ({"v": None, "w": None}, full):
        _, batch = program.step_batch(None, 0.0, columns, row_ids=[0, 1])
        row = {k: None if v is None else v[0] for k, v in columns.items()}
        _, single = program.step(program.init(), 0.0, row)
        known = ~np.broadcast_to(is_missing(single) or np.ma.getmaskarray(single), batch.known[0].shape)
        assert np.array_equal(batch.known[0], known)
        if known.any():
            assert np.array_equal(batch.data[0][known], np.ma.getdata(single)[known])
