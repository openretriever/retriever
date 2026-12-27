# SPDX-License-Identifier: Apache-2.0
"""Resident and staged calls must agree, including under an enclosing jit."""

import gc
import weakref
from dataclasses import fields
from types import SimpleNamespace

import numpy as np
import pytest

import retriever.temporal as rt
from retriever.temporal import evaluate_batch as evaluate
from retriever.temporal import prepare_clock, until

jax = pytest.importorskip("jax")
jnp = jax.numpy


def test_static_equality_never_builds_a_symbolic_rule(monkeypatch):
    from retriever.flow.types import Behavior
    from retriever.temporal import _jax as runtime

    # Compare the actual arguments reaching jit, including a non-string binding.
    captures = []
    compiled = runtime._program

    def inspect(rules, keys, *args):
        captures.append((rules[0][1], keys[0]))
        return compiled(rules, keys, *args)

    monkeypatch.setattr(runtime, "_program", inspect)
    times = jnp.arange(2)
    a, b = (Behavior(lambda t: 0, dtype=float) for _ in range(2))
    rule = a > b
    high, low = jnp.ones((1, 2)), jnp.zeros((1, 2))
    for expr, values, expected in (
        (rule, {a: high, b: low}, 1),
        (rule, {a: low, b: high}, 0),
        (rule, {b: low, a: high}, 1),
        (b > a, {a: high, b: low}, 0),
    ):
        assert evaluate(expr, values, times).overall_verdict.tolist() == [expected]

    # Static metadata comparators may call == even for identical objects.
    for left, right in zip(captures[0], captures[1], strict=True):
        assert (left == left) is True
        assert (left == right) is True
        assert (left == a) is False
        assert hash(left) == hash(right)
    assert (captures[0][0] == captures[3][0]) is False
    assert (captures[0][1] == captures[2][1]) is False


def test_optional_runtime_version_floor():
    from retriever.temporal._jax import _check_version

    for v in [(0, 4, 29), (0, 10, 1), (0, 10, 2), (0, 12, 2), (1, 0, 0)]:
        version = ".".join(map(str, v))
        runtime = SimpleNamespace(__version__=version, __version_info__=v)
        if v < (0, 10, 2):
            with pytest.raises(ImportError, match="JAX >= 0.10.2"):
                _check_version(runtime)
        else:
            _check_version(runtime)


def test_a_clock_passes_through_an_outer_jit():
    rule = rt.input_signal("x") > 0
    t = np.array([0.0, 0.25, 0.5])
    x = jnp.ones((1, len(t)))

    @jax.jit
    def check(clock, values):
        return clock, evaluate(rule, {"x": values}, clock).overall_verdict

    for grid in (prepare_clock(t, backend="jax"), prepare_clock([], backend="jax")):
        seen, verdict = check(grid, x[:, : len(grid._host)])
        np.testing.assert_equal(seen._host, grid._host)
        assert verdict.tolist() == [1 if len(grid._host) else -1]
    # The times on a device are checked there.
    for grid, expected in ((t, 1), (t[::-1], -1), (t.astype(np.float32), 1)):
        assert check(jnp.asarray(grid), x)[1].tolist() == [expected]


@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize("prepared", [False, True])
def test_nested_jit_and_direct_calls_stay_resident(prepared, masked):
    t = np.array([0, 0.125, 0.25, 0.5, 0.9375, 1, 1.25, 1.5, 2])
    x, y = map(rt.input_signal, "xy")
    rules = {
        "window": x.window_max(0.5),
        "dwell": (x > 0).sustained_for(0.5),
        "held": (y > 0).held_for(0.25),
        "latch": (x > 0).latch(reset=y > 0),
        "since": rt.since(x > 0, y > 0),
        "reach": until(x >= 0, until(y > 0, ~(x >= 0), (0.25, 0.75)), 1.25),
        "always": rt.always(x >= 0),
        "eventually": rt.eventually(x >= 0),
    }
    rng = np.random.default_rng(701)
    signals = {k: rng.choice([-1.0, 0.0, 1.0, np.nan], (7, len(t))) for k in "xy"}
    active = None
    if masked:
        del rules["reach"]  # until takes no mask
        active = rng.random((7, len(t))) > 0.25
        active[0] = False
    ref = evaluate(rules, signals, t, active=active)
    with jax.enable_x64(True):
        values, mask = jax.device_put((signals, active))
        clock = prepare_clock(t, backend="jax") if prepared else jax.device_put(t)

        def call(v, c, mask):
            return evaluate(rules, v, c, active=mask, xp=jnp)

        for invoke in (call, jax.jit(call)):
            with jax.transfer_guard("disallow"):
                actual = jax.block_until_ready(invoke(values, clock, mask))
            assert all(isinstance(x, jax.Array) for x in jax.tree.leaves(actual))
            assert actual.values["window"].dtype == jnp.float64
            assert actual.verdict_counts() == ref.verdict_counts()
            host = actual.to_host()
            for item in fields(ref):
                if item.name in ("backend", "rule_names"):
                    continue
                left, right = getattr(host, item.name), getattr(ref, item.name)
                if isinstance(left, dict):
                    assert left.keys() == right.keys()
                    for k in left:
                        np.testing.assert_equal(left[k], right[k])
                else:
                    np.testing.assert_equal(left, right)


def test_prepared_decimal_clock_preserves_order_and_held_boundaries():
    with jax.enable_x64(True):
        t = np.arange(12) * 0.1
        x = rt.input_signal("x")
        rules = {"held": (x > 0).held_for(0.3), "window": x.window_min(0.3)}
        signals = {"x": np.array([[1, 1, 1, 1, 0, 1, 1, 1, 1, 0, 1, 1.0]])}
        ref = evaluate(rules, signals, t)
        clock = prepare_clock(t, device="jax")
        inputs = jax.device_put(signals)
        with jax.transfer_guard("disallow"):
            result = evaluate(rules, inputs, clock)
        for k in rules:
            np.testing.assert_equal(result.to_host().truth[k], ref.truth[k])


def test_a_mapped_quotient_is_rounded_as_a_live_one():
    # The compiler turned x / 10.0 into x * 0.1 if jax.vmap mapped only x.
    values = np.round(np.random.default_rng(3).uniform(0, 100, 400), 1)
    x, z = rt.input_signal("x"), rt.input_signal("z")
    with jax.enable_x64(True):
        for divisor in (3.0, 10.0, 49):
            rule, limits = x / divisor <= z, values / divisor
            below = np.nextafter(limits, -1)
            lanes = {"x": values[:, None], "z": limits[:, None]}

            def run(signals, rule=rule):
                return evaluate(rule, signals, [0.0]).overall_verdict

            mapped = jax.vmap(run)
            for vmap in (mapped, jax.jit(mapped), jax.vmap(jax.jit(run))):
                assert np.asarray(vmap(jax.device_put(lanes))).all()
                worse = jax.device_put(lanes | {"z": below[:, None]})
                assert not np.asarray(vmap(worse)).any()
            grid = {k: jnp.asarray(v.reshape(20, 20, 1)) for k, v in lanes.items()}
            assert np.asarray(jax.vmap(mapped)(grid)).all()
        # The divisor or the dividend is the same for each row.
        one = {"x": jnp.asarray([63.7]), "z": jnp.asarray([10.0])}
        for name in one:
            signals = one | {name: jnp.tile(one[name], (8, 1))}
            axes = {k: 0 if k == name else None for k in one}
            got = jax.vmap(
                lambda s: evaluate(x / z > 6.37, s, [0.0]).overall_verdict, (axes,)
            )(signals)
            assert not np.asarray(got).any()


def test_32_bit_floats_are_refused():
    # In 32 bits these time stamps are equal, so the rule would pass.
    start = 1.7e9
    x = rt.input_signal("x")
    rule = (x - x.prev(start)) <= 0.5
    host = np.array([[start, start + 30, start + 60]])
    times = [0.0, 1.0, 2.0]
    assert evaluate(rule, {"x": host}, times).overall_verdict.tolist() == [False]
    with jax.enable_x64(False):
        for run in (
            lambda: evaluate(rule, {"x": jnp.asarray(host)}, jnp.asarray(times)),
            lambda: evaluate(rule, {"x": host}, times, backend="jax"),
            lambda: prepare_clock(times, backend="jax"),
        ):
            with pytest.raises(ValueError, match="64-bit floats.*jax_enable_x64"):
                run()


def test_smooth_gradient_and_exact_decisions():
    x = rt.input_signal("x")
    specs = {"smooth": x.window_min(0.5), "all": x.running_max()}
    with jax.enable_x64(True):
        t = np.arange(15) * 0.125
        clock = prepare_clock(t, device="jax")
        v = jnp.linspace(-0.5, 0.5, len(t))[None, :]

        def call(values):
            return evaluate(specs, {"x": values}, clock, mode="smooth", temperature=0.2)

        def loss(values):
            return call(values).values["smooth"].sum()

        with jax.transfer_guard("disallow"):
            actual = call(v)
            gradient = jax.jit(jax.grad(loss))(v)
        assert np.isfinite(np.asarray(gradient)).all()
        ref = evaluate(specs, {"x": np.asarray(v)}, t, mode="smooth", temperature=0.2)
        for k, y in actual.values.items():
            np.testing.assert_allclose(np.asarray(y), ref.values[k], atol=1e-14)
            np.testing.assert_equal(np.asarray(actual.truth[k]), ref.truth[k])


def test_explicit_names_and_backend_mismatches():
    x = rt.input_signal("x")
    for kw in (
        {"xp": jax},
        {"xp": jnp},
        {"device": "jax"},
        {"backend": "jax"},
        {"backend": "jax", "device": "cpu"},
    ):
        y = evaluate(x, {"x": np.ones((3, 2))}, [0, 1], **kw)
        assert isinstance(y.overall_verdict, jax.Array)
    with pytest.raises(TypeError):
        evaluate(x, {"x": jnp.ones((3, 2))}, [0, 1], xp=np)
    with pytest.raises(TypeError):
        evaluate(x, {"x": np.ones((3, 2))}, [0, 1], xp=jnp, backend="numpy")


def test_a_caller_may_build_new_rules_for_each_call():
    """The programs of old rules are dropped. A program that a caller compiled still runs."""
    first = rt.input_signal("x") > 0.5

    @jax.jit
    def outer(values):
        times = jnp.arange(float(values.shape[1]))
        return evaluate(first, {"x": values}, times).overall_verdict

    assert outer(jnp.ones((1, 2))).tolist() == [1]
    alive = []
    for limit in range(40):
        rule = rt.input_signal("x") > limit
        alive.append(weakref.ref(rule))
        verdict = evaluate(rule, {"x": [20.0]}, [0.0], backend="jax").overall_verdict
        assert verdict.tolist() == [int(limit < 20)]
    del rule
    gc.collect()
    assert sum(ref() is not None for ref in alive) <= 32
    # One length is compiled already, the other one is new.
    assert outer(jnp.zeros((1, 2))).tolist() == [0]
    assert outer(jnp.ones((1, 3))).tolist() == [1]


@pytest.mark.skipif(np.dtype(np.longdouble).itemsize == 8, reason="64 bits here")
@pytest.mark.parametrize("long_first", [True, False])
def test_an_equal_temperature_of_another_type_has_its_own_program(long_first):
    rule = rt.input_signal("x").running_max()

    def run(temperature):
        data = {"x": [1.0, 2.0]}
        kw = {"backend": "jax", "mode": "smooth", "temperature": temperature}
        return evaluate(rule, data, [0.0, 1.0], **kw).values["rule"]

    def refused():
        with pytest.raises(ValueError, match="float128"):
            run(np.longdouble(1))

    if long_first:
        refused()
    np.testing.assert_allclose(run(1.0), [[1.0, 2 + np.log1p(np.exp(-1.0))]])
    if not long_first:
        refused()
