import math
import random

import pytest

from retriever import Behavior, sim
from retriever.rt.step import Masked, step_parity


@pytest.fixture(params=["numpy", "torch"])
def backend(request):
    if request.param == "torch":
        pytest.importorskip("torch")
    return request.param


@pytest.fixture
def samples():
    rng = random.Random(182)
    times = [0.]
    for _ in range(63):
        times.append(times[-1] + rng.choice((.125, .25, .375)))
    x = [True, None, True, True, True, False, None] + rng.choices(
        [False, True, None], weights=[3, 5, 2], k=57,
    )
    y = [True, None, False, True, None, False, True] + rng.choices(
        [False, True, None], weights=[5, 2, 3], k=57,
    )
    return times, x, y


def assert_recipe(result, times, expected, backend):
    assert [result.at(t) for t in times] == expected

    def equal(actual, expected):
        if isinstance(actual, Masked):
            actual = actual.data.item() if actual.known.item() else None
        return actual == expected

    parity = step_parity({"result": result}, times, equal=equal, schedule="tick", backend=backend)
    assert (parity.status, parity.ticks, parity.compared) == ("match", len(times), len(times)), parity


def test_reset_wins_latch(samples, backend):
    times, xs, ys = samples
    x, y = Behavior.sampled(times, xs), Behavior.sampled(times, ys)
    result = (x & ~y.default(False)).latch(y)
    expected = []
    latched = False
    for value, reset in zip(xs, ys):
        if reset is True:
            latched = False
        elif value is True:
            latched = True
        expected.append(latched)
    assert_recipe(result, times, expected, backend)


def test_dwell_restarts_on_start(samples, backend):
    if backend == "torch":
        pytest.skip("Torch does not compile last_when")
    times, xs, ys = samples
    active, start = Behavior.sampled(times, xs), Behavior.sampled(times, ys)
    d = .375
    clock = Behavior.time().on(active)
    dwell = active.held_time().minimum((clock - clock.last_when(start)).default(math.inf))
    armed = (active & (dwell >= d)).default(False)
    expected = []
    active_since = None
    last_start = -math.inf
    for t, enabled, started in zip(times, xs, ys):
        if started is True:
            last_start = t
        if enabled is not True:
            active_since = None
        elif active_since is None:
            active_since = t
        expected.append(active_since is not None and t - max(active_since, last_start) >= d)
    assert_recipe(armed, times, expected, backend)


def test_hold_last_known_sample_through_missing(samples, backend):
    if backend == "torch":
        pytest.skip("Torch does not compile last_when")
    times, xs, _ = samples
    fast = Behavior.sampled(times, xs)
    d = .375
    result = fast.last_when(fast.is_set()).held_for(d)
    expected = []
    known = None
    since = None
    for t, value in zip(times, xs):
        if value is not None:
            known = value
        if known is not True:
            since = None
        elif since is None:
            since = t
        expected.append(since is not None and t - since >= d)
    assert_recipe(result, times, expected, backend)


def test_time_of_first_true(samples, backend):
    if backend == "torch":
        pytest.skip("Torch does not compile last_when")
    times, _, ys = samples
    # Begin with missing/false so the first timestamp is initially unknown.
    values = [None, False, *ys[2:]]
    b = Behavior.sampled(times, values)
    L = b.latch()
    first = Behavior.time().on(b).last_when(L & ~L.prev(initial=False).default(False))
    first_true = next(t for t, value in zip(times, values) if value is True)
    expected = [first_true if t >= first_true else None for t in times]
    assert_recipe(first, times, expected, backend)


def test_any_true_in_slow_window(samples, backend):
    if backend == "torch":
        pytest.skip("Torch does not compile the scan and apply used by window_start")
    times, xs, _ = samples
    b = Behavior.sampled(times, xs)
    T = .5
    any_since = b.latch(reset=sim.clock.window_start(b, period=T))
    # Check every prefix, including the exact slow endpoints and windows
    # whose first sample is missing.
    boundaries = [k * T for k in range(math.ceil(times[-1] / T) + 1)]
    expected = []
    for t in times:
        end = next(end for end in boundaries if end >= t)
        expected.append(any(end - T < s <= t and value is True for s, value in zip(times, xs)))
    assert_recipe(any_since, times, expected, backend)


def test_rising_edge_as_bool(samples, backend):
    times, xs, _ = samples
    x = Behavior.sampled(times, xs)
    result = x & ~x.prev(initial=False).default(False)
    expected = []
    for previous, value in zip([False, *xs], xs):
        if previous is True or value is False:
            expected.append(False)
        else:
            expected.append(value)
    assert_recipe(result, times, expected, backend)
