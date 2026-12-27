# SPDX-License-Identifier: Apache-2.0
"""A live integer is exact and a batch calculates in floats, so a large result is open."""

from fractions import Fraction

import numpy as np
import pytest

import retriever.temporal as rt
from retriever import Behavior

BACKENDS = ["numpy", "torch", "jax"]
N = 94906267  # the first integer with a square above 2**53
x, p = rt.input_signal("x"), rt.input_signal("p", dtype=bool)
time = Behavior.time()

RULES = {
    "equal": lambda x, p: (x * x + 1).eq(x * x),
    "greater": lambda x, p: x * x + 1 > x * x,
    "cancelled": lambda x, p: (x * x + 1) - x * x >= 1,
    "zero": lambda x, p: x * x - x * x >= 0,
    "sum": lambda x, p: x * (N - 3) + x + x + x + x > x * (N + 1) - 1,
    "neg": lambda x, p: -(x * x) - 1 < -(x * x),
    "abs": lambda x, p: abs(-1 - x * x) - x * x >= 1,
    "minimum": lambda x, p: (x * x + 1).minimum(x * x + 3) > x * x,
    "maximum": lambda x, p: (x * x).maximum(x * x + 1) > x * x,
    "running": lambda x, p: (x * x + 1).running_max() > x * x,
    "prev": lambda x, p: (x.prev(N) * x + 1) > x.prev(N) * x,
    "window": lambda x, p: (x * x + 1).window_max(1.0) > x * x,
    "between": lambda x, p: (x * x + 1).between(None, x * x),
    "margin": lambda x, p: (x * x + 1).margin_above(x * x) >= 1,
    "band": lambda x, p: (x * x).band_margin(None, x * x - 1) >= 0,
    "quotient": lambda x, p: (x * x + 1) / 2 - x * x / 2 >= 0.25,
    "constant": lambda x, p: Behavior.constant(N) * N + p > Behavior.constant(N) * N,
    "flag": lambda x, p: x * x + p > x * x,
    "flags": lambda x, p: (p + p) * x * x - 1 < (p + p) * x * x,
    "float limit": lambda x, p: x * (x + 2) >= float((N + 1) ** 2),
    "time": lambda x, p: time * time + 1 > time * time,
    "latch": lambda x, p: (x * x + 1 > x * x).latch(),
}


def resident(backend, values):
    values = np.asarray(values)
    if backend == "numpy":
        return values
    return pytest.importorskip({"jax": "jax.numpy"}.get(backend, backend)).asarray(
        values
    )


def batch(rule, signals, times, backend="numpy"):
    pytest.importorskip(backend)
    out = rt.evaluate_batch(rule, signals, times, backend=backend).to_host()
    truth = {
        name: np.atleast_2d(codes)[0].tolist() for name, codes in out.truth.items()
    }
    return truth if isinstance(rule, dict) else truth["rule"]


def live(rule, times, values):
    columns = values, [True] * len(times)
    behavior = rule(*(Behavior.sampled(times, column) for column in columns))
    return [int(behavior.at(t)) for t in times]


SAMPLES = {
    "array": np.array([N]),
    "int32": np.array([N], np.int32),
    "other byte order": np.array([N], ">i8"),
    "other byte order, 32 bits": np.array([N], ">i4"),
    "list": [N],
    "objects": np.array([N], object),
    "masked": np.ma.array([N, 7], mask=[0, 1])[:1],
    "scalar": N,
}


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_large_integer_result_is_unknown(backend):
    rules = {name: rule(x, p) for name, rule in RULES.items()}
    for raw in (*SAMPLES.values(), resident(backend, [N])):
        got = batch(rules, {"x": raw, "p": [True]}, [N], backend)
        assert got == dict.fromkeys(RULES, [-1])
    # An integer in a list stays an integer beside a float or a gap.
    signals = {"x": [N, 0.5, None], "p": [True] * 3}
    got = batch(rules, signals, [N, N + 1, N + 2], backend)
    assert {name: codes[0] for name, codes in got.items()} == dict.fromkeys(RULES, -1)


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_large_float_result_is_decided(backend):
    times, values = [0.0, 1.0, 2.0], [N * 1.0, 3.0, 1e10]
    floats = {k: rule for k, rule in RULES.items() if k not in ("constant", "time")}
    rules = {name: rule(x, p) for name, rule in floats.items()}
    expected = {name: live(rule, times, values) for name, rule in floats.items()}
    for raw in (values, np.array(values), resident(backend, values)):
        assert batch(rules, {"x": raw, "p": [True] * 3}, times, backend) == expected


@pytest.mark.parametrize("backend", BACKENDS)
def test_an_integer_beside_a_float_calculates_in_floats(backend):
    values, times = [N, N - 1], [0.0, 1.0]
    for rule in (
        lambda x: (x * 1.0) * x + 1 > (x * 1.0) * x,
        lambda x: (x / 1) * x + 1 > (x / 1) * x,
        lambda x: x.window_max(0.0) * x + 1 > x.window_max(0.0) * x,
        lambda x: x.margin_above(0) * x + 1 > x.margin_above(0) * x,
        lambda x: x.minimum(1e9) * x + 1 > x.minimum(1e9) * x,
    ):
        expected = live(lambda x, p, rule=rule: rule(x), times, values)
        assert batch(rule(x), {"x": values}, times, backend) == expected


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_known_end_of_an_open_range_can_be_rounded(backend):
    def rule(x, p):
        top = x.running_max()
        return top * (top + 2) >= float((N + 1) ** 2)

    # The gap is skipped live, so the lower end of the range is the live value.
    row = Behavior.sampled([0.0, 1.0], [None, N])
    assert rule(row, None).at(1.0) is False
    signals = {"x": [None, N]}
    assert batch(rule(x, p), signals, [0.0, 1.0], backend) == [-1, -1]
    # A small end stays known, so this violation is certain.
    small = -x.running_max() * 2 >= -10
    assert batch(small, {"x": [None, 6]}, [0.0, 1.0], backend) == [-1, 0]


@pytest.mark.parametrize("backend", BACKENDS)
def test_an_integer_tolerance_can_round_a_limit(backend):
    high = 2.0**53 + 4
    for limit, tol, verdict in ((2**53 - 1, 4, -1), (2**53 - 1.0, 4, 1), (5, 2, 0)):
        rule = x.between(None, limit, tol=tol)
        assert batch(rule, {"x": [high]}, [0.0], backend) == [verdict]
    rule = (-x).between(-(2**53 - 1), None, tol=4)
    assert batch(rule, {"x": [high]}, [0.0], backend) == [-1]


@pytest.mark.parametrize("kind", ["i2", "u2", "u4", "u8"])
def test_a_small_integer_array_is_refused_in_each_byte_order(kind):
    for order in "<>":
        with pytest.raises(TypeError, match="wraps around"):
            rt.evaluate_batch(x >= 0, {"x": np.array([3], order + kind)}, [0.0])


@pytest.mark.parametrize("backend", BACKENDS)
def test_smooth_mode_uses_the_same_rule(backend):
    pytest.importorskip(backend)
    rule = (x * x + 1).margin_above(x * x).minimum(1.0) >= 1
    out = rt.evaluate_batch(rule, {"x": [N]}, [0.0], mode="smooth", backend=backend)
    assert np.asarray(out.to_host().truth["rule"]).tolist() == [[-1]]


def test_a_large_integer_time_is_refused():
    start = 1_700_000_000_000_000_001
    for times in ([start, start + 512], np.array([start, start + 512])):
        for run in (
            lambda times=times: rt.evaluate_batch(x >= 0, {"x": [1.0, 1.0]}, times),
            lambda times=times: rt.prepare_clock(times),
        ):
            with pytest.raises(ValueError, match="integer.*too large"):
                run()
    # An error for a resident clock would need a device read.
    jnp = pytest.importorskip("jax.numpy")
    signals = {"x": jnp.ones((1, 2))}
    for times, verdict in (([start, start + 512], None), ([1, 2], True)):
        out = rt.evaluate_batch(x >= 0, signals, jnp.asarray(times)).to_host()
        assert out.overall_verdict.tolist() == [verdict]


def test_a_number_that_64_bits_round_is_refused():
    third, long = Fraction(1, 3), np.longdouble(1) / 3
    row = np.array([0.5], np.float32)
    for signals, rule in (
        ({"x": [third]}, x >= 0),
        ({"x": np.array([third])}, x >= 0),
        ({"x": [1.0]}, x >= third),
        ({"x": [1.0]}, x.prev(third) >= 0),
        # A live calculation with an array stays in the type of the array.
        ({"x": [1.0]}, x * row >= 0),
        ({"x": [1.0]}, x * row.astype(np.int32) >= 0),
    ):
        with pytest.raises(
            TypeError, match="so use bool, int|has the type .*Write one number"
        ):
            rt.evaluate_batch(rule, signals, [0.0])
    if np.dtype(np.longdouble).itemsize > 8:
        for raw in ([long], np.array([long])):
            with pytest.raises(TypeError, match="so use bool, int"):
                rt.evaluate_batch(x >= 0, {"x": raw}, [0.0])


@pytest.mark.parametrize("number", [Fraction, np.longdouble])
def test_a_time_or_a_tolerance_that_64_bits_round_is_refused(number):
    if number is np.longdouble and np.dtype(number).itemsize == 8:
        pytest.skip("a long double has 64 bits here")
    # Live, this time is before 1.0, but a float makes it 1.0.
    near = 1 - number(1) / 10**18
    held = p.held_for(1.0)
    row = Behavior.sampled([number(0), near], [True, True])
    assert row.held_for(1.0).at(near) is False
    signals = {"p": [True, True]}
    for run in (
        lambda: rt.evaluate_batch(held, signals, [number(0), near]),
        lambda: rt.evaluate_batch(held, signals, np.array([number(0), near])),
        lambda: rt.prepare_clock([number(0), near]),
    ):
        with pytest.raises(TypeError, match="so use bool, int"):
            run()
    with pytest.raises(TypeError, match="tol of between has the type"):
        rt.evaluate_batch(x.between(0, 1, tol=near), {"x": [1.0]}, [0.0])
