"""NaN is missing everywhere: every operator reads a NaN scalar as missing (``None``) and a NaN
array element as a masked element, the same as ``is_missing`` does."""

import math

import numpy as np
import numpy.ma as MA
import pytest

from retriever import Behavior
from retriever.flow import _behavior_values as bv

NAN = float("nan")


def const(v):
    return Behavior.constant(v)


def series(values, times=None):
    times = [float(i) for i in range(len(values))] if times is None else times
    return Behavior.sampled(times, values)


def test_truth_of_nan_is_unknown():
    for v in (NAN, np.float64(NAN), np.float32(NAN), complex(NAN, 0.0)):
        val, known = bv.truth(v)
        assert not bool(known) and not bool(val)
    val, known = bv.truth(np.array([1.0, NAN, 0.0]))
    assert known.tolist() == [True, False, True]
    assert val.tolist() == [True, False, False]


def test_norm_masks_nan():
    assert bv.norm(NAN) is None
    assert bv.norm(np.float64(NAN)) is None
    assert bv.norm(np.asarray(NAN)) is None
    got = bv.norm(np.array([1.0, NAN]))
    assert isinstance(got, MA.MaskedArray) and got.mask.tolist() == [False, True]
    got = bv.norm([1.0, None, NAN])
    assert got.mask.tolist() == [False, True, True]
    keep = np.array([1.0, 2.0])
    assert bv.norm(keep) is keep          # no NaN: unchanged
    ints = np.array([1, 2])
    assert bv.norm(ints) is ints


def test_logic_reads_nan_as_missing():
    n, t, f = const(NAN), const(True), const(False)
    assert (n & t).at(0) is None
    assert (n & f).at(0) is False
    assert (n | t).at(0) is True
    assert (n | f).at(0) is None
    assert (~n).at(0) is None
    got = (const(np.array([NAN, 1.0, 0.0])) & True).at(0)
    assert got.mask.tolist() == [True, False, False] and got.data[1:].tolist() == [True, False]


def test_comparisons_and_arithmetic_on_nan_are_missing():
    n = const(NAN)
    for b in (n < 1.0, n >= 1.0, n.eq(NAN), n.ne(1.0), n + 1.0, n * 2.0, -n, abs(n), n.maximum(1.0)):
        assert b.at(0) is None
    got = (const(np.array([NAN, 2.0])) > 1.0).at(0)
    assert got.mask.tolist() == [True, False] and bool(got[1]) is True
    assert const(NAN).between(0.0, 1.0).at(0) is None
    assert const(1.0).between(NAN, 2.0).at(0) is None


def test_reductions_read_nan_as_missing():
    v = const(np.array([1.0, NAN]))
    assert v.all().at(0) is None
    assert v.any().at(0) is True
    assert const(np.array([0.0, NAN])).any().at(0) is None
    assert const(np.array([0.0, NAN])).all().at(0) is False
    assert v.sum().at(0) is None and v.max().at(0) is None and v.mean().at(0) is None


def test_memory_methods_read_nan_as_missing():
    times = [0.0, 1.0, 2.0, 3.0]
    gate = series([1.0, NAN, 1.0, 1.0], times)
    assert gate.held_for(0.5).at(1.0) is False          # NaN ends the run
    assert gate.held_time().at(3.0) == 1.0
    assert series([NAN, 0.0, 0.0, 0.0], times).latch().at(3.0) is False
    assert series([1.0, NAN, 1.0, 1.0], times).accumulated_when().at(3.0) == 2.0   # before the rule: 3.0
    x = series([1.0, 5.0, NAN, 2.0], times)
    assert x.running_max().at(3.0) == 5.0 and x.running_min().at(3.0) == 1.0
    assert series([NAN, 7.0, 8.0, 9.0], times).running_max().at(0.0) is None
    v = series([10.0, 20.0, 30.0, 40.0], times)
    assert v.last_when(series([1.0, NAN, 0.0, 0.0], times)).at(3.0) == 10.0


def test_stack_default_index_with_nan():
    got = Behavior.stack([const(1.0), const(NAN)]).at(0)
    assert got.mask.tolist() == [False, True]
    assert const(NAN).default(0.0).at(0) == 0.0
    got = const(np.array([NAN, 1.0])).default(5.0).at(0)
    assert got.tolist() == [5.0, 1.0]
    got = const(np.array([NAN, 1.0, 2.0]))[1:].at(0)
    assert got.tolist() == [1.0, 2.0]
    got = const(np.array([NAN, 1.0, 2.0]))[0:2].at(0)
    assert got.mask.tolist() == [True, False]


def test_apply_reads_nan_as_missing():
    calls = []

    def fn(v):
        calls.append(v)
        return 1

    assert const(NAN).apply(fn).at(0) is None and not calls
    assert const(NAN).apply(lambda v: v is None, pass_missing=True).at(0) is True
    got = const(np.array([NAN, 2.0])).apply(lambda a: (type(a).__name__, a.mask.tolist())).at(0)
    assert got == ("MaskedArray", [True, False])


def test_sampling_a_series_still_returns_its_values():
    # The NaN rule is how operators read values; .at(t) of the data is unchanged.
    v = series([NAN, 1.0])
    assert math.isnan(v.at(0.0))
    got = series(np.array([[NAN, 1.0]])).at(0.0)
    assert math.isnan(got[0]) and not isinstance(got, MA.MaskedArray)


def test_is_set_unchanged():
    assert const(NAN).is_set().at(0) is False
    assert const(np.array([NAN, 1.0])).is_missing().at(0).tolist() == [True, False]


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex128])
def test_nan_elements_of_each_float_dtype_are_masked(dtype):
    arr = np.array([1, 0], dtype=dtype)
    arr[1] = np.nan
    got = bv.norm(arr)
    assert got.mask.tolist() == [False, True] and got.dtype == np.dtype(dtype)
