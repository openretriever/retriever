"""Behavior.sampled (a behavior made from a sampled time series) and the
binary-search sampler of Behavior.hold."""

from __future__ import annotations

import random

import pytest

np = pytest.importorskip("numpy")

from retriever.flow.types import Behavior, TimedBuffer  # noqa: E402

MA = np.ma
T = [0.0, 1.0, 2.0, 3.5, 4.0, 7.0]


# ---------------------------------------------------------------------------
# Behavior.sampled
# ---------------------------------------------------------------------------


def test_sampled_value_is_last_sample_at_or_before_t():
    b = Behavior.sampled(T, [10, 11, 12, 13, 14, 15])
    assert [b.at(t) for t in T] == [10, 11, 12, 13, 14, 15]
    assert b.at(0.5) == 10
    assert b.at(3.99) == 13
    assert b.at(100.0) == 15


def test_sampled_before_the_first_time_is_initial():
    assert Behavior.sampled(T, list(range(6))).at(-0.1) is None
    assert Behavior.sampled(T, list(range(6)), initial=-1).at(-0.1) == -1
    assert Behavior.sampled([], [], initial="none").at(5.0) == "none"


def test_sampled_equal_times_last_sample_wins():
    b = Behavior.sampled([0.0, 1.0, 1.0, 2.0], ["a", "b", "c", "d"])
    assert b.at(1.0) == "c"
    assert b.at(1.5) == "c"


def test_sampled_numpy_scalars_become_python_scalars():
    b = Behavior.sampled(np.array(T), np.arange(6, dtype=np.int32))
    assert type(b.at(2.0)) is int
    f = Behavior.sampled(np.array(T), np.linspace(0.0, 1.0, 6, dtype=np.float32))
    assert type(f.at(2.0)) is float


def test_sampled_array_values_and_reductions():
    values = np.arange(18, dtype=float).reshape(6, 3)
    b = Behavior.sampled(T, values)
    np.testing.assert_array_equal(b.at(1.5), [3.0, 4.0, 5.0])
    assert b.sum().at(1.5) == 12.0
    mask = Behavior.sampled(T, values > 7.0)
    np.testing.assert_array_equal(b[mask].at(2.0), [8.0])
    assert b[mask].all().at(0.0) is True  # empty selection


def test_sampled_masked_values_are_missing():
    values = MA.array([[1.0, 2.0], [3.0, 4.0]], mask=[[False, True], [False, False]])
    b = Behavior.sampled([0.0, 1.0], values)
    first = b.at(0.5)
    assert isinstance(first, MA.MaskedArray)
    assert list(MA.getmaskarray(first)) == [False, True]
    assert (b > 0).all().at(0.5) is None
    assert (b > 0).all().at(1.0) is True
    np.testing.assert_array_equal(b.default(0.0).at(0.5), [1.0, 0.0])
    scalar = Behavior.sampled([0.0, 1.0], MA.array([5.0, 6.0], mask=[True, False]))
    assert scalar.at(0.0) is None
    assert scalar.at(1.0) == 6.0


def test_sampled_sequence_values_are_returned_as_given():
    b = Behavior.sampled([0.0, 1.0], [None, [1, 2]])
    assert b.at(0.0) is None
    assert b.at(1.0) == [1, 2]
    assert b.sum().at(1.0) == 3


def test_sampled_late_sample_equals_in_order_sample():
    rng = np.random.default_rng(0)
    times = np.cumsum(rng.uniform(0.0, 0.2, size=400))
    gates, levels = rng.uniform(size=400) > 0.3, rng.normal(size=400)

    def build(name):
        gate, level = Behavior.sampled(times, gates), Behavior.sampled(times, levels)
        return {
            "value": level,
            "held_for": gate.held_for(0.5),
            "accumulated": gate.accumulated_when(),
            "running_max": level.running_max(),
        }[name]

    probe = list(times[::7]) + [times[-1] + 1.0]
    for name in ("value", "held_for", "accumulated", "running_max"):
        expr = build(name)
        in_order = [expr.at(t) for t in probe]
        late = [build(name).at(t) for t in probe]  # a fresh behavior for each late sample
        assert in_order == late, name


def test_sampled_series_on_the_same_times_object_share_a_schedule():
    times = np.array(T)
    a = Behavior.sampled(times, [True, True, False, True, True, True])
    b = Behavior.sampled(times, [True, True, True, True, False, True])
    both = a & b
    assert both.schedule is not None
    assert list(both.schedule()) == T
    held = both.held_for(1.0)
    assert [held.at(t) for t in T] == [False, True, False, False, False, False]


def test_sampled_series_on_equal_but_different_times_objects_do_not_share():
    a = Behavior.sampled(np.array(T), [1] * 6)
    b = Behavior.sampled(np.array(T), [2] * 6)
    assert (a + b).schedule is None
    assert (a + b).on(a).schedule is a.schedule


def test_sampled_is_a_leaf_expression():
    times, values = np.array(T), np.zeros(6)
    b = Behavior.sampled(times, values, initial=0.0)
    assert b.expr.op == "sampled"
    assert b.expr.operands == ()
    assert b.expr.params["times"] is times
    assert b.expr.params["values"] is values
    assert b.expr.params["initial"] == 0.0


def test_sampled_rejects_bad_inputs():
    with pytest.raises(ValueError, match="sorted"):
        Behavior.sampled([0.0, 2.0, 1.0], [1, 2, 3])
    with pytest.raises(ValueError, match="length"):
        Behavior.sampled([0.0, 1.0], [1, 2, 3])
    with pytest.raises(ValueError, match="1-D"):
        Behavior.sampled([[0.0, 1.0]], [1])


def test_sampled_large_series():
    times = np.arange(100_000, dtype=float)
    b = Behavior.sampled(times, times * 2.0)
    assert b.at(99_998.5) == 199_996.0
    assert b.at(-1.0) is None


# ---------------------------------------------------------------------------
# Behavior.hold: binary search, same results as the linear scan
# ---------------------------------------------------------------------------


def linear_hold(initial, events, t):
    """The previous sampler of Behavior.hold (linear scan, events sorted)."""
    latest = initial
    for ts, v in events:
        if ts <= t:
            latest = v
        else:
            break
    return latest


HOLD_CASES = [
    [],
    [(0.0, 18.0), (1.0, 21.0), (2.0, 23.0), (4.0, 19.0)],
    [(0.5, True), (3.0, False)],
    [(1.0, 1), (1.0, 2), (2.0, 3)],
    [(0.0, "a"), (0.0, "b"), (0.0, "c")],
    [(-2.0, None), (5.0, 1.5)],
]


@pytest.mark.parametrize("events", HOLD_CASES)
def test_hold_matches_linear_scan_on_existing_cases(events):
    b = Behavior.hold("init", TimedBuffer(events))
    probes = sorted({ts for ts, _ in events} | {ts + d for ts, _ in events for d in (-1e-9, 1e-9, 0.25)} | {-10.0, 10.0})
    for t in probes:
        assert b.at(t) == linear_hold("init", events, t), t


def test_hold_equal_timestamps_last_one_wins():
    b = Behavior.hold(0, TimedBuffer([(1.0, 1), (1.0, 2), (1.0, 3), (2.0, 4)]))
    assert b.at(0.9) == 0
    assert b.at(1.0) == 3
    assert b.at(1.9) == 3
    assert b.at(2.0) == 4


def test_hold_matches_linear_scan_on_random_streams_with_ties():
    rng = random.Random(7)
    for _ in range(50):
        n = rng.randint(0, 40)
        stamps = sorted(rng.choice([0.0, 0.5, 1.0, 1.5, 2.0, 2.5]) for _ in range(n))
        events = [(ts, k) for k, ts in enumerate(stamps)]
        b = Behavior.hold(-1, TimedBuffer(events))
        for t in (-1.0, 0.0, 0.25, 0.5, 1.0, 1.25, 2.0, 2.5, 3.0):
            assert b.at(t) == linear_hold(-1, events, t)


def test_hold_sees_buffer_growth_and_lazy_streams():
    buf = TimedBuffer([(0.0, "a")])
    b = Behavior.hold(None, buf)
    assert b.at(5.0) == "a"
    buf.append((1.0, "b"))
    assert b.at(5.0) == "b"
    lazy = Behavior.hold(None, TimedBuffer([(0.0, 1), (2.0, 2)]).map(lambda v: v * 10))
    assert lazy.at(1.0) == 10
    assert lazy.at(2.0) == 20


def test_hold_reads_logarithmically_many_events():
    class CountingBuffer(TimedBuffer):
        reads = 0

        def __getitem__(self, i):
            CountingBuffer.reads += 1
            return super().__getitem__(i)

    buf = CountingBuffer([(float(k), k) for k in range(4096)])
    b = Behavior.hold(None, buf)
    CountingBuffer.reads = 0
    assert b.at(2047.5) == 2047
    assert CountingBuffer.reads <= 20
