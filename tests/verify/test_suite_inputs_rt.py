# SPDX-License-Identifier: Apache-2.0
"""A suite, a stage table and a trace read numbers as a batch of rules does."""

from fractions import Fraction

import numpy as np
import pytest

import retriever.temporal as rt
import retriever.verify as rv
from retriever.verify import Checks, StageAutomaton
from retriever.verify.adapters import TraceBatch, from_npz, from_steps, stack

BACKENDS = ["numpy", "torch", "jax"]
N = 94906267  # the first integer with a square above 2**53


def resident(backend, values):
    values = np.asarray(values)
    if backend == "numpy":
        return values
    return pytest.importorskip({"jax": "jax.numpy"}.get(backend, backend)).asarray(
        values
    )


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_stage_limit_does_not_read_a_rounded_integer(backend):
    checks = Checks("c")
    s = checks.signal("s")
    machine = StageAutomaton("m").safety("a", s * s + 1 - s * s, lo=1.0)
    machine.stage("s", accept=True)
    pytest.importorskip(backend)
    suite = checks.suite(machine, backend=backend)
    assert suite.evaluate({"s": [N]}, [0.0]).lane_verdicts == (None,)
    assert suite.evaluate({"s": [N * 1.0]}, [0.0]).lane_verdicts == (False,)


@pytest.mark.parametrize("backend", BACKENDS)
def test_adapters_and_suites_keep_an_integer(backend, tmp_path):
    pytest.importorskip(backend)
    checks = Checks("c")
    s = checks.signal("s")
    checks.require("r", (s * s + 1).eq(s * s))
    suite = checks.suite(backend=backend)
    rows = [{"time": 0.0, "s": N}, {"time": 1.0, "s": 5e9}]
    trace = from_steps(rows, ["s"])
    np.savez(tmp_path / "a.npz", time=[0.0], s=np.array([N], ">i8"))
    for batch in (
        from_npz(tmp_path / "a.npz", ["s"]),
        trace,
        stack([trace, trace]),
        TraceBatch([0.0], {"s": np.array([N])}),
    ):
        assert set(batch.evaluate(suite).lane_verdicts) == {None}
        assert batch.signals["s"].dtype == np.float64
    for raw in ([N], np.array([N]), resident(backend, [N])):
        assert suite.evaluate({"s": raw}, [0.0]).lane_verdicts == (None,)
    floats = [{"time": 0.0, "s": N * 1.0}]
    assert from_steps(floats, ["s"]).evaluate(suite).lane_verdicts == (True,)


def test_a_trace_keeps_an_infinite_reading():
    checks = Checks("c")
    s = checks.signal("s")
    checks.require("present", s.is_set())
    trace = TraceBatch([0.0], {"s": [np.inf]})
    assert trace.evaluate(checks.suite()).lane_verdicts == (True,)
    checks.require("limit", s >= 0)
    assert trace.evaluate(checks.suite()).lane_verdicts == (None,)


def test_a_large_integer_time_is_refused_in_a_suite_and_a_trace():
    start = 1_700_000_000_000_000_001
    checks = Checks("c")
    checks.require("r", checks.signal("x") >= 0)
    for times in ([start, start + 512], np.array([start, start + 512])):
        for run in (
            lambda times=times: checks.evaluate({"x": [1.0, 1.0]}, times),
            lambda times=times: TraceBatch(times, {"x": [1.0, 1.0]}),
        ):
            with pytest.raises(ValueError, match="integer.*too large"):
                run()


@pytest.mark.parametrize("number", [Fraction, np.longdouble])
def test_a_trace_or_a_stage_limit_that_64_bits_round_is_refused(number):
    if number is np.longdouble and np.dtype(number).itemsize == 8:
        pytest.skip("a long double has 64 bits here")
    near = 1 - number(1) / 10**18
    checks = Checks("c")
    s = checks.signal("s")
    machine = StageAutomaton("m").safety("a", s, lo=near).stage("s", accept=True)
    for run in (
        lambda: TraceBatch([number(0), near], {"s": [1.0, 1.0]}),
        lambda: TraceBatch([0.0], {"s": [near]}),
        lambda: from_steps([{"time": 0.0, "s": near}], ["s"]),
    ):
        with pytest.raises(TypeError, match="so use bool, int"):
            run()
    with pytest.raises(TypeError, match="a limit of 'a' has the type"):
        checks.suite(machine).evaluate({"s": [1.0]}, [0.0])


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_changed_stage_table_is_read_again(backend):
    pytest.importorskip(backend)
    checks = Checks("c")
    machine = StageAutomaton("m").safety("a", checks.signal("x"), lo=0.0)
    suite = checks.suite(machine.stage("s", accept=True))
    rule, signals = suite.specs["protocol"], {"x": np.ones((1, 3))}

    def verdict():
        out = rt.evaluate_batch(rule, signals, [0.0, 1.0, 2.0], backend=backend)
        return out.to_host().overall_verdict.tolist()

    assert verdict() == [True]
    rule.expr.params["table"].params[..., 0] = 2.0
    assert verdict() == [False]


def test_the_package_has_no_public_clock():
    assert "Clock" not in rv.__all__ and not hasattr(rv, "Clock")
