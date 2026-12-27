# SPDX-License-Identifier: Apache-2.0
"""JAX makes numbers below 2.2e-308 zero, so a batch leaves the sign of them open."""

import os
import subprocess
import sys

import numpy as np
import pytest

import retriever.temporal as rt
from retriever import Behavior

BACKENDS = ["numpy", "torch", "jax"]
TINY = 2.2250738585072014e-308
NEXT = float(np.nextafter(3e-308, 1))
x, y = rt.input_signal("x"), rt.input_signal("y")

# A rule on x and y, and readings of them for which JAX calculates zero.
LOST = {
    "reading": (lambda x, y: x > 0, 1e-310, 0.0),
    "negative reading": (lambda x, y: x >= 0, -1e-310, 0.0),
    "reading and limit": (lambda x, y: x >= 1.1e-310, 1e-310, 0.0),
    "limit": (lambda x, y: x >= 1e-310, 0.0, 0.0),
    "constant": (lambda x, y: Behavior.constant(1e-310) + x <= 0, 0.0, 0.0),
    "initial value": (lambda x, y: x.prev(1e-310) <= 0, 0.0, 0.0),
    "sampled": (lambda x, y: x >= Behavior.sampled([0.0], [1e-310]), 0.0, 0.0),
    "square": (lambda x, y: x * x <= 0, 1e-155, 0.0),
    "product": (lambda x, y: x * y >= 0, 1e-155, -1e-155),
    "scale": (lambda x, y: x * 1e-155 <= 0, 1e-155, 0.0),
    "next to normal": (lambda x, y: x * y >= TINY, TINY, 1 - 2.0**-53),
    "sum": (lambda x, y: x + y <= 0, NEXT, -3e-308),
    "difference": (lambda x, y: x - y <= 0, NEXT, 3e-308),
    "comparison of a difference": (lambda x, y: (x - y).eq(0), 3e-308, 2.5e-308),
    "margin": (lambda x, y: x.margin_below(y) >= 0, NEXT, 3e-308),
    "band": (lambda x, y: x.band_margin(None, y) >= 0, NEXT, 3e-308),
    "quotient": (lambda x, y: x / y <= 0, 1e-200, 1e109),
    "scaled again": (lambda x, y: x * x * 1e300 <= 0, 1e-155, 0.0),
    "sum again": (lambda x, y: x * x + y * y <= 0, 1e-155, 1e-155),
    "minimum": (lambda x, y: (x * x).minimum(1.0) <= 0, 1e-155, 0.0),
    "running": (lambda x, y: (x * x).running_max() <= 0, 1e-155, 0.0),
    "window": (lambda x, y: (x * x).window_max(1.0) <= 0, 1e-155, 0.0),
    "latch": (lambda x, y: (x * x <= 0).latch(), 1e-155, 0.0),
    "negated": (lambda x, y: ~(x * x > 0), 1e-155, 0.0),
    "not equal": (lambda x, y: ~x.ne(0), 1e-310, 0.0),
    "divided": (lambda x, y: y / (x * x) <= 0, 1e-155, 1e-10),
}
# These results are exactly zero, or a possible zero does not change them.
DECIDED = {
    "equal": (lambda x, y: (x - y).eq(0), 3e-308, 3e-308),
    "opposite": (lambda x, y: x + y >= 0, 3e-308, -3e-308),
    "zero": (lambda x, y: (x * 0).eq(0), 3e-308, 0.0),
    "zero reading": (lambda x, y: x.eq(0) & (x * y).eq(0), 0.0, 1e-200),
    "negative zero": (lambda x, y: x.eq(0) & (x + y).eq(0), -0.0, 0.0),
    "zero quotient": (lambda x, y: (x / y).eq(0), 0.0, 3e-308),
    "smallest normal": (lambda x, y: x > y, TINY, 0.0),
    "far above": (lambda x, y: x * x + 1 >= 1, 1e-155, 0.0),
    "far below": (lambda x, y: x * x <= y, 1e-155, 1e-300),
    "present": (lambda x, y: x.is_set() & ~y.is_missing(), 1e-310, 1e-310),
    "small difference": (lambda x, y: x - y > 0, 1.1e-300, 1e-300),
    "real underflow": (lambda x, y: x * y + 1 <= 1, 1e-200, 1e-200),
}


def code(value):
    return -1 if value is None else int(bool(value))


def verdicts(rule, values, backend):
    """Give the verdict for each way into the evaluator."""
    names = dict(zip("xy", values, strict=False))
    rule = rule(x, y)
    signals = [{k: [v] for k, v in names.items()}]
    if backend != "jax":  # it would compile the rule again
        signals += [names, {k: [[v]] for k, v in names.items()}]
    if backend != "numpy":
        xp = pytest.importorskip("jax.numpy" if backend == "jax" else backend)
        signals.append({k: xp.asarray(np.array([v])) for k, v in names.items()})

    def run(signals):
        return rt.evaluate_batch(rule, signals, [0.0], backend=backend)

    got = [int(np.asarray(run(s).to_host().truth["rule"]).item()) for s in signals]
    if backend == "jax":
        import jax

        got.append(int(jax.jit(lambda s: run(s).truth["rule"])(signals[-1]).item()))
        with jax.disable_jit():
            got.append(int(run(signals[-1]).truth["rule"].item()))
    return got


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("name", LOST | DECIDED)
def test_a_tiny_number_never_gives_the_opposite_verdict(name, backend):
    pytest.importorskip(backend)
    rule, *values = (LOST | DECIDED)[name]
    live = code(rule(*(Behavior.sampled([0.0], [v]) for v in values)).at(0.0))
    open_on_jax = backend == "jax" and name in LOST
    assert set(verdicts(rule, values, backend)) == {-1 if open_on_jax else live}


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_calculation_of_constants_agrees(backend):
    pytest.importorskip(backend)
    # The JAX compiler calculates with constants, and it keeps tiny numbers.
    small = Behavior.constant(1e-155)
    for rule in (
        lambda x: (small * small + x <= 0),
        lambda x: small * small * 1e300 <= x * 0,
        lambda x: small * small > x * 0,
        lambda x: (small * 1e-155 - 1e-310).eq(x * 0),
        lambda x: (small * 0).eq(x * 0),
    ):
        live = code(rule(Behavior.sampled([0.0], [0.0])).at(0.0))
        got = verdicts(lambda x, y, rule=rule: rule(x), [0.0], backend)
        assert set(got) <= ({live} if backend != "jax" else {live, -1})
    assert set(got) == {1}


@pytest.mark.parametrize("name", ["float16", "float32"])
def test_a_tiny_number_of_a_smaller_type(name):
    jnp = pytest.importorskip("jax.numpy")
    value = np.finfo(name).smallest_subnormal
    raw = jnp.asarray(np.array([value, -value, 0.0, 1.0], name))
    times = [0.0, 1.0, 2.0, 3.0]
    for rule, live in ((x > 0, [1, 0, 0, 1]), (x < 1e-9, [int(value < 1e-9), 1, 1, 0])):
        got = rt.evaluate_batch(rule, {"x": raw}, times).to_host().truth["rule"][0]
        assert all(a in (-1, b) for a, b in zip(got, live, strict=True))
        assert got[2:].tolist() == live[2:]


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_tiny_truth_value_is_not_false(backend):
    xp = pytest.importorskip("jax.numpy" if backend == "jax" else backend)
    raw = xp.asarray(np.array([1e-310, 0.0]))
    p = rt.input_signal("p", dtype=bool)
    truth = rt.TruthArray(raw)
    out = rt.evaluate_batch(p, {"p": truth}, [0.0, 1.0]).to_host()
    assert out.truth["rule"].tolist() == [[-1, 0]]
    for values in (raw, [1e-310, 0.0]):
        codes = rt.TruthArray(values, backend=backend).codes
        assert np.asarray(codes).tolist() == [-1, 0]


def test_a_tiny_time_is_refused_or_unknown():
    p = rt.input_signal("p", dtype=bool)
    signals = {"p": [True, True]}
    for times in ([0.0, 1e-310], [-1e-300, 0.0]):
        with pytest.raises(ValueError, match="1e-200"):
            rt.evaluate_batch(p.held_for(0.0), signals, times)
        jnp = pytest.importorskip("jax.numpy")
        out = rt.evaluate_batch(p, {"p": jnp.ones(2, bool)}, jnp.asarray(times))
        assert out.to_host().overall_verdict.tolist() == [None]


def test_a_rule_puts_its_arrays_on_the_device_of_the_signals():
    pytest.importorskip("jax")
    code = """
import jax, jax.numpy as jnp, numpy as np
import retriever.temporal as rt
from retriever import Behavior
second = jax.devices()[1]
raw = jax.device_put(jnp.ones((1, 2)), second)
x = rt.input_signal("x")
rules = {"limit": x >= 1.0, "sampled": x >= Behavior.sampled([0.0, 1.0], [1, 1])}
out = rt.evaluate_batch(rules, {"x": raw}, [0.0, 1.0])
assert out.overall_verdict.devices() == {second}
assert out.to_host().overall_verdict.tolist() == [True]
"""
    env = os.environ | {
        "JAX_ENABLE_X64": "1",
        "XLA_FLAGS": "--xla_force_host_platform_device_count=2",
    }
    done = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True
    )
    assert done.returncode == 0, done.stderr[-2000:]


@pytest.mark.parametrize("mask", [None, [True, True, False]])
def test_invalid_resident_times_leave_each_value_unknown(mask):
    jnp = pytest.importorskip("jax.numpy")
    rules = {
        "rule": x >= 0,
        "margin": x.margin_above(0),
        "set": x.is_set(),
        "time": Behavior.time() >= 0,
    }
    signals = {"x": jnp.asarray([[1.0, 1.0, 1.0], [-1.0, 1.0, 1.0]])}
    for times in ([0.0, 1.0, 1.0], [0.0, jnp.nan, 2.0], [2.0, 1.0, 0.0]):
        out = rt.evaluate_batch(
            rules, signals, jnp.asarray(times), active=mask
        ).to_host()
        assert out.overall_verdict.tolist() == [None, None]
        for name in rules:
            assert out.truth[name].tolist() == [[-1] * 3] * 2
            assert out.unknown_count[name].tolist() == [3 if mask is None else 2] * 2
            assert np.isnan(out.values[name]).all()
        assert out.first_violation_tick.tolist() == [-1, -1]
