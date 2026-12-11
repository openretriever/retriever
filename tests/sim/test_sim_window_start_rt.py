import operator

import pytest

np = pytest.importorskip("numpy")

from retriever import Behavior
from retriever.rt.step import step_parity
from retriever.sim import clock


@pytest.mark.parametrize("kind,origin", [("period", 0.0), ("period", 1.7e9), ("ticks", 0.0)])
def test_window_start_matches_fast_window_oracle(kind, origin):
    rng = np.random.default_rng(604)
    if kind == "period":
        period = 0.1
        slow = origin + np.arange(16) * period
        lower = origin - period
        opts = {"period": period, "origin": origin}
    else:
        slow = np.cumsum(rng.uniform(0.1, 0.4, size=16))
        lower = -np.inf
        opts = {"ticks": slow}
    rows = np.unique(np.r_[
        rng.uniform(slow[0] - 0.08, slow[-1], size=160),
        slow, np.nextafter(slow, -np.inf), np.nextafter(slow[:-1], np.inf),
    ])
    if kind == "ticks":
        rows = np.r_[rows, np.nextafter(slow[-1], np.inf), slow[-1] + 1]

    bits = rng.random(len(rows)) < 0.2
    missing = rng.random(len(rows)) < 0.25
    expected_starts = np.zeros(len(rows), dtype=bool)
    expected_any = []
    for i, right in enumerate(slow):
        positions = np.flatnonzero((lower < rows) & (rows <= right))
        first = positions[0]
        expected_starts[first] = True
        if i % 4 == 0:
            bits[first], missing[first] = True, False
        elif i % 4 == 1:
            missing[positions] = True
        expected_any.append(bool(np.any(bits[positions] & ~missing[positions])))
        lower = right

    fast = Behavior.sampled(rows, np.ma.array(bits, mask=missing))
    starts = clock.window_start(fast, **opts)
    latched = fast.latch(reset=starts)
    assert starts.schedule is fast.schedule and starts.dtype == np.dtype(bool) and starts.shape == ()
    np.testing.assert_array_equal([starts.at(t) for t in rows], expected_starts)
    assert [latched.at(t) for t in slow] == expected_any
    parity = step_parity({"starts": starts, "latched": latched}, rows, equal=operator.eq,
                         schedule="tick", backend="numpy")
    assert parity.status == "match" and parity.compared == 2 * len(rows)


def test_window_start_right_endpoint_and_latch_set_wins():
    rows = [0.0, 1.0, 1.25, 2.0, 3.0]
    fast = Behavior.sampled(rows, [False, True, None, False, True])
    reset = clock.window_start(fast, period=1.0)
    assert [reset.at(t) for t in rows] == [True, True, True, False, True]
    latched = fast.latch(reset=reset)
    assert [latched.at(t) for t in [1.0, 2.0, 3.0]] == [True, False, True]


@pytest.mark.parametrize("options", [{}, {"period": 1.0, "ticks": [0, 1]}])
def test_window_start_requires_exactly_one_clock(options):
    fast = Behavior.sampled([0.0], [True])
    with pytest.raises(ValueError, match="exactly one of period or ticks"):
        clock.window_start(fast, **options)


@pytest.mark.parametrize("options,match", [({"period": 0}, "period"), ({"ticks": [2, 1]}, "sorted")])
def test_window_start_checks_clock_values(options, match):
    fast = Behavior.sampled([0.0], [True])
    with pytest.raises(ValueError, match=match):
        clock.window_start(fast, **options)


def test_window_start_empty_ticks_has_no_windows():
    fast = Behavior.sampled([0.0, 1.0], [True, False])
    reset = clock.window_start(fast, ticks=[])
    assert [reset.at(t) for t in [-1.0, 0.0, 1.0]] == [False, False, False]


def test_window_start_explicit_ticks_reject_nonzero_origin():
    fast = Behavior.sampled([0.0], [True])
    with pytest.raises(ValueError, match="origin.*ticks"):
        clock.window_start(fast, ticks=[0, 1], origin=0.5)
