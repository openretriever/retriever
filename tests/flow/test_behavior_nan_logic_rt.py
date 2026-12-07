"""NaN is a missing value in three-valued logic: a NaN truth value is unknown, not True."""

from __future__ import annotations

import math

import pytest

np = pytest.importorskip("numpy")

from retriever.flow import _behavior_values as bv  # noqa: E402
from retriever.flow.types import Behavior  # noqa: E402

NAN = float("nan")


def test_truth_of_nan_is_unknown():
    value, known = bv.truth(NAN)
    assert not bool(value) and not bool(known)
    value, known = bv.truth(np.array([1.0, NAN, 0.0]))
    assert value.tolist() == [True, False, False]
    assert known.tolist() == [True, False, True]
    value, known = bv.truth(np.array([True, NAN, False], dtype=object))
    assert value.tolist() == [True, False, False]
    assert known.tolist() == [True, False, True]
    assert bv.is_missing(NAN) is True  # the same rule as is_missing


def test_kleene_operators_treat_nan_as_unknown():
    assert bv.and3(NAN, True) is None
    assert bv.and3(NAN, False) is False
    assert bv.or3(NAN, True) is True
    assert bv.or3(NAN, False) is None
    assert bv.not3(NAN) is None
    got = bv.and3(np.array([NAN, 1.0]), np.array([True, True]))
    assert np.ma.getmaskarray(got).tolist() == [True, False]


def test_all_and_any_treat_nan_as_unknown():
    assert bv.reduce_all(np.array([1.0, NAN]), None) is None
    assert bv.reduce_all(np.array([0.0, NAN]), None) is False
    assert bv.reduce_any(np.array([0.0, NAN]), None) is None
    assert bv.reduce_any(np.array([1.0, NAN]), None) is True


def test_nan_neither_holds_nor_sets_memory_ops():
    t = [round(0.1 * i, 10) for i in range(21)]
    ok = [1.0] * len(t)
    ok[3:6] = [NAN] * 3
    b = Behavior.sampled(t, ok)
    held = b.held_for(0.5)
    assert next(x for x in t if held.at(x)) == pytest.approx(1.1)  # the run restarts after the NaN gap
    assert (b | False).at(0.4) is None
    assert b.latch().at(0.0) is True
    flags = Behavior.sampled([0.0, 1.0, 2.0], [NAN, NAN, 1.0])
    latched = flags.latch()
    assert latched.at(1.0) is False and latched.at(2.0) is True
    gate = Behavior.sampled([0.0, 1.0, 2.0], [1.0, NAN, NAN])
    assert math.isclose(gate.accumulated_when().at(2.0), 0.0)  # NaN samples add no time
