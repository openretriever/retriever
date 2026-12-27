# SPDX-License-Identifier: Apache-2.0
"""An array that changes after a call cannot keep a stale check or a stale window."""

from itertools import product

import numpy as np
import pytest

import retriever.temporal as rt
from retriever import Behavior
from retriever.temporal import _clock
from retriever.temporal._array import Arrays

BACKENDS = ["numpy", "torch", "jax"]
x, p = rt.input_signal("x"), rt.input_signal("p", dtype=bool)


def final(rule, signals, times, backend):
    pytest.importorskip(backend)
    out = rt.evaluate_batch(rule, signals, times, aggregation="final", backend=backend)
    return out.to_host().overall_verdict.tolist()


@pytest.mark.parametrize("backend", BACKENDS)
def test_all_times_are_64_bit_floats(backend):
    xp = pytest.importorskip("jax.numpy" if backend == "jax" else backend)
    host, signals = np.array([0.0, 0.5], np.float32), {"p": [True, True]}
    grids = [host, host.tolist(), rt.prepare_clock(host, backend=backend)]
    for times in (*grids, xp.asarray(host)):
        assert final(p.held_for(0.50000001), signals, times, backend) == [False]
        assert final(p.held_for(0.5), signals, times, backend) == [True]


def test_only_prepare_clock_makes_a_clock():
    clock = rt.prepare_clock([0.0, 1.0])
    assert "Clock" not in rt.__all__ and not hasattr(rt, "Clock")
    # No public name gives an array of a clock, so nothing changes it by accident.
    assert [name for name in dir(clock) if not name.startswith("_")] == []


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_clock_cannot_hold_two_different_grids(backend):
    xp = pytest.importorskip("jax.numpy" if backend == "jax" else backend)
    kind, host = type(rt.prepare_clock([0.0])), np.array([0.0, 0.5])
    # In 32 bits a dwell of 0.50000001 is also true after 0.5 seconds.
    for other in (host.astype(np.float32), np.array([0.0, 0.9])):
        with pytest.raises(TypeError, match="positional arguments"):
            kind(xp.asarray(other), host)
    with pytest.raises(ValueError, match="occurs twice"):
        kind([0.0, 0.0])


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_clock_reads_32_bit_times_as_a_live_rule_does(backend):
    pytest.importorskip(backend)
    target, prepared = Arrays.target(backend=backend), rt.prepare_clock
    rules = [lambda r, d: r.held_for(d), lambda r, d: rt.eventually(~r, within=d)]
    # As a 64-bit float, the last time is 0.10000000149.
    times, row = np.array([0.0, 0.1], np.float32), [True, True]
    clocks = [
        prepared(times, backend=backend),
        type(prepared([0.0]))(times, target=target),
    ]
    if backend == "numpy":
        clocks.append(type(prepared([0.0]))(times))
    live = Behavior.sampled(times, row)
    for clock in clocks:
        assert "float64" in str(clock._times.dtype)
        assert np.asarray(clock._times).tolist() == times.astype(float).tolist()
        for rule, d in product(rules, (0.1, 0.100000001, 0.100000002)):
            want = rule(live, d).at(float(times[1]))
            assert final(rule(p, d), {"p": row}, clock, backend) == [want]


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_prepared_clock_is_read_only_once(backend, monkeypatch):
    pytest.importorskip(backend)
    clock = rt.prepare_clock([0.0, 1.0, 2.0], backend=backend)
    times, host = clock._times, clock._host
    monkeypatch.setattr(_clock, "host_times", None)
    for value, want in ((1.0, True), (-1.0, False), (2.0, True)):
        signals = {"x": [value] * 3}
        assert final(x.window_min(1.0) >= 0, signals, clock, backend) == [want]
        assert clock._times is times and clock._host is host
    if backend != "jax":  # a compiled JAX program makes its own clock
        assert _clock.resolve_clock(Arrays.target(backend=backend), clock) is clock
        assert len(clock._plans) == 1


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_prepared_clock_keeps_its_times(backend):
    pytest.importorskip(backend)
    times = np.array([0.0, 0.25, 2.0])
    clock = rt.prepare_clock(times, backend=backend)
    rules = {
        "window": p.window_min(1.0),
        "dwell": p.held_for(1.0),
        "time": Behavior.time(),
    }
    signals = {"p": [False, None, True]}

    def verdicts():
        out = rt.evaluate_batch(
            rules, signals, clock, aggregation="final", backend=backend
        )
        return out, [out.to_host().verdicts[name].tolist() for name in rules]

    out, expected = verdicts()
    assert expected == [[True], [None], [True]]
    times[2] = 0.5
    if backend == "torch":
        # A result has its own memory. It does not hand out the clock.
        for trace in (out.values_lo["time"], out.values_hi["time"], out.values["time"]):
            trace[0, 2] = -1.0
        assert not np.shares_memory(clock._host, clock._times.numpy())
    assert verdicts()[1] == expected
    with pytest.raises(ValueError):
        clock._host.setflags(write=True)


def test_a_transform_of_a_clock_cannot_split_its_times_from_its_windows():
    jax = pytest.importorskip("jax")
    clock = rt.prepare_clock([0.0, 1.0, 2.0], backend="jax")
    rules = {"window": x.window_min(1.0) >= 0, "dwell": (x >= 0).held_for(5.0)}
    signals = {"x": np.array([-1.0, 1.0, 1.0])}
    for grid in (clock, jax.tree.map(lambda t: t * 100, clock)):
        out = rt.evaluate_batch(rules, signals, grid, aggregation="final").to_host()
        assert [out.verdicts[name].tolist() for name in rules] == [[True], [False]]


TIMES = [0.0, 1.0, 2.0]
# Each rule holds an array, and gives another verdict if all numbers of it change.
HELD = {
    "sampled": lambda v: x <= v,
    "sampled list": lambda v: x <= v,
    "between": lambda v: x.between(0, v),
    "nested": lambda v: rt.always((x - v <= 0).on(x)).prev(True) & (x <= v),
}


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("name", HELD)
def test_a_rule_reads_its_own_arrays_at_each_call(name, backend):
    pytest.importorskip(backend)
    held = np.array([5.0, 5.0, 5.0])
    held = held.tolist() if name == "sampled list" else held
    signals = {"x": np.array([1.0, 1.0, 1.0])}

    def write():
        return HELD[name](Behavior.sampled(TIMES, held))

    def verdict(rule):
        out = rt.evaluate_batch(rule, signals, TIMES, backend=backend)
        return out.to_host().overall_verdict.tolist()

    rule = write()
    assert verdict(rule) == [True]
    for changed in (-7.0, np.nan, 5.0):
        held[:] = [changed] * 3
        expected = True if changed == 5.0 else None if changed != changed else False
        assert verdict(rule) == verdict(write()) == [expected]


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("name", ["d", "eps"])
def test_a_dwell_in_an_array_is_refused(name, backend):
    pytest.importorskip(backend)
    signals = {"p": [False, True, True]}
    for number in (0.5, np.float64(0.5), 1):
        rule = p.held_for(**{"d": 1.0, name: number})
        assert final(rule, signals, TIMES, backend) == [True]
    with pytest.raises(TypeError, match=f"{name} of held_for has the type ndarray"):
        final(p.held_for(**{"d": 1.0, name: np.array(0.5)}), signals, TIMES, backend)


@pytest.mark.skipif(np.dtype(np.longdouble).itemsize == 8, reason="64 bits here")
@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(
    ("d", "eps"),
    [(np.longdouble("0.3"), 0.0), (0.3, np.longdouble(-1e-18))],
    ids=["d", "eps"],
)
def test_a_dwell_that_64_bits_round_is_refused(d, eps, backend):
    # The dwell is a little longer than 0.3. A 64-bit float makes it 0.3.
    times, flags = [0.0, 0.3], [True, True]
    assert Behavior.sampled(times, flags).held_for(d, eps).at(0.3) is False
    with pytest.raises(TypeError, match="(d|eps) of held_for has the type"):
        final(p.held_for(d, eps), {"p": flags}, times, backend)


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_dwell_in_integers_is_subtracted_as_live(backend):
    pytest.importorskip(backend)
    times, flags = [0.0, 1.0, 300.0], [True] * 3
    # Live, uint64(1) - uint64(2) is 2**64 - 1, so a batch refuses these types.
    for kind in (np.int8, np.int64, np.uint64):
        for d, eps in ((0, kind(1)), (kind(1), 0), (kind(1), kind(2))):
            with pytest.raises(TypeError, match="of held_for has the type u?int"):
                final(p.held_for(d, eps), {"p": flags}, times, backend)
    for d, eps in ((0, 1), (1, 2), (2, 1), (1, 0), (2**53 - 1, 0)):
        for end in (1, 2, 3):
            live = Behavior.sampled(times, flags).held_for(d, eps).at(times[end - 1])
            batch = final(p.held_for(d, eps), {"p": flags[:end]}, times[:end], backend)
            assert batch == [live], (d, eps, end)


@pytest.mark.parametrize("backend", BACKENDS)
def test_changed_sample_times_no_longer_match_the_clock(backend):
    pytest.importorskip(backend)
    times = np.array(TIMES)
    limit = Behavior.sampled(times, np.array([5.0, 5.0, 5.0]))
    signals, clock = {"x": np.ones(3)}, rt.prepare_clock(TIMES, backend=backend)
    for rule in (x <= limit, (x >= 0).on(limit)):
        times[:] = TIMES
        assert final(rule, signals, clock, backend) == [True]
        times[1] = 1.5
        with pytest.raises(ValueError, match="must match the evaluation grid"):
            rt.evaluate_batch(rule, signals, clock, backend=backend)


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_result_does_not_follow_its_inputs(backend):
    pytest.importorskip(backend)
    n = 200_000
    values = np.ones((8, n))
    out = rt.evaluate_batch(x >= 0, {"x": values}, np.arange(float(n)), backend=backend)
    values[:] = -1.0
    assert out.to_host().overall_verdict.tolist() == [True] * 8
