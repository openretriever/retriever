# SPDX-License-Identifier: Apache-2.0
"""A margin keeps its sign for every numeric type, and a dwell needs its time."""

import numpy as np
import pytest

from retriever.flow.types import Behavior
from retriever.temporal import once_within

INTEGERS = [np.int8, np.uint8, np.int16, np.uint16, np.int32, np.uint32, np.int64, np.uint64]
EPOCH = 1.7e9


def constant(value):
    return Behavior.sampled([0.0], [value])


@pytest.mark.parametrize("dtype", INTEGERS)
def test_an_integer_margin_below_the_bound_is_negative(dtype):
    info = np.iinfo(dtype)
    low = constant(np.array([info.min], dtype=dtype))
    high = constant(np.array([info.max], dtype=dtype))
    bound = np.array([info.min + 1], dtype=dtype)
    for margin in (
        low.margin_above(info.min + 1),
        low.margin_above(bound),
        low.band_margin(info.min + 1, info.max),
        low.band_margin(bound),
        high.margin_below(info.max - 1),
        high.band_margin(hi=info.max - 1),
    ):
        value = margin.at(0.0)
        assert value[0] < 0
        assert value.dtype == np.float64
        assert not (margin >= 0).at(0.0)[0]


@pytest.mark.parametrize("dtype", [np.int64, np.uint64])
def test_the_sign_is_exact_for_large_integers(dtype):
    n = 2**53
    x = constant(np.array([n, n + 1, n + 2], dtype=dtype))
    np.testing.assert_array_equal(x.margin_above(n + 1).at(0.0), [-1, 0, 1])
    np.testing.assert_array_equal(x.margin_below(n + 1).at(0.0), [1, 0, -1])
    np.testing.assert_array_equal(x.band_margin(n + 1).at(0.0), [-1, 0, 1])
    scalar = constant(dtype(n))
    assert scalar.margin_above(n + 1).at(0.0) == -1


def test_a_band_tolerance_does_not_wrap():
    x = constant(np.array([0, 255], dtype=np.uint8))
    lo, hi, tol = (np.array([v], dtype=np.uint8) for v in (1, 254, 2))
    np.testing.assert_array_equal(x.band_margin(lo, hi, tol).at(0.0), [1, 1])


@pytest.mark.parametrize("value", [np.uint8(1), np.array([1, 2], dtype=np.uint8), 1.5])
def test_the_declared_type_of_a_margin_is_the_real_type(value):
    margin = constant(value).margin_above(1)
    assert margin.dtype == np.float64
    assert np.asarray(margin.at(0.0)).dtype == np.float64


def test_a_flag_is_the_number_one_or_zero():
    low, high = constant(np.array([0], dtype=np.uint8)), constant(np.array([True]))
    for margin in (
        low.margin_above(True),
        low.margin_above(high),
        low.band_margin(high),
        low.band_margin(True, 9),
        high.margin_below(low),
        constant(False).margin_above(True),
    ):
        assert np.all(np.asarray(margin.at(0.0)) == -1)
        assert not np.any((margin >= 0).at(0.0))


@pytest.mark.parametrize("array", [False, True])
def test_the_sign_is_exact_with_a_tolerance_or_a_float(array):
    n = 2**53

    def reading(value, dtype=None):
        return constant(np.array([value], dtype=dtype) if array else value)

    for margin in (
        reading(n - 1).band_margin(n + 2, tol=2),
        reading(n).band_margin(hi=n - 2, tol=1),
        reading(n).band_margin(n + 1, tol=0.0),
        reading(float(n)).margin_above(n + 1),
        reading(n + 1).margin_below(float(n)),
        reading(2.0**24, np.float32).margin_above(2**24 + 1),
        reading(2048.0, np.float16).margin_above(2049),
    ):
        assert np.all(np.asarray(margin.at(0.0)) == -1)
    assert np.all(np.asarray(reading(float("inf")).margin_above(n + 1).at(0.0)) > 0)


def test_a_small_integer_bound_keeps_the_float_type():
    value = constant(np.array([0.5], dtype=np.float32)).margin_above(1).at(0.0)
    assert value.dtype == np.float32
    assert value[0] == -0.5


def test_a_masked_integer_margin_stays_masked():
    x = constant(np.ma.array([0, 9], mask=[False, True], dtype=np.uint8))
    value = x.margin_above(1).at(0.0)
    assert value[0] == -1
    assert np.ma.getmaskarray(value).tolist() == [False, True]


@pytest.mark.parametrize("start", [0.0, EPOCH, -EPOCH])
@pytest.mark.parametrize("width", [1e-7, 1e-6, 3e-6, 1e-3])
def test_one_reading_is_never_a_dwell(start, width):
    assert Behavior.sampled([start], [True]).sustained_for(width).at(start) is False
    # Two readings at one timestamp do not make time pass.
    twice = Behavior.sampled([start, start], [True, True])
    assert twice.sustained_for(width).at(start) is False


@pytest.mark.parametrize("start", [0.0, EPOCH])
@pytest.mark.parametrize("width", [1e-6, 1e-3])
def test_evidence_older_than_the_window_does_not_count(start, width):
    times = [start, start + 3 * width]
    seen = Behavior.sampled(times, [True, False])
    assert once_within(seen, width).at(times[1]) is False


@pytest.mark.parametrize(
    ("limits", "value"),
    [
        ((None, 2**53 - 3, 1.5), 2**53 - 1),
        ((None, 2**53 - 1, 900.0), 2**53 - 1),
        ((2**53 - 1, None, 0.5), 2**53 - 2),
        ((2**53 - 1, None, 1.0), 2**53 - 2),
    ],
)
def test_a_tolerance_beside_a_large_integer_agrees_with_a_batch(limits, value):
    rt = pytest.importorskip("retriever.temporal")
    live = constant(value).band_margin(*limits) >= 0
    rule = rt.input_signal("x").band_margin(*limits) >= 0
    batch = rt.evaluate_batch(rule, {"x": np.array([value])}, [0.0])
    assert batch.truth["rule"].tolist() == [[int(live.at(0.0))]]
    with pytest.raises(ValueError, match="too large for a calculation"):
        rt.evaluate_batch(rule, {"x": np.array([value + 2])}, [0.0])
