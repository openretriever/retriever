# SPDX-License-Identifier: Apache-2.0
"""Trace adapters give the recorded reading or refuse it."""

import io
import json

import numpy as np
import pytest

import retriever.temporal as rt
from retriever import Behavior
from retriever.sim import Binding
from retriever.types import TriBool
from retriever.verify import Checks
from retriever.verify.adapters import (
    TraceBatch,
    from_jsonl,
    from_npz,
    from_sim,
    from_steps,
    stack,
)
from retriever.verify.table import Predicate


def archive(**arrays):
    file = io.BytesIO()
    np.savez(file, **arrays)
    file.seek(0)
    return file


def test_npz_keys_that_look_like_file_names_stay_apart():
    file = archive(
        time=[0.0, 1.0], x=[1, 1], **{"x.npy": [0, 0], "time.npy": [5.0, 6.0]}
    )
    batch = from_npz(file, {"plain": "x", "suffixed": "x.npy"})
    assert batch.signals["plain"].tolist() == [[1.0, 1.0]]
    assert batch.signals["suffixed"].tolist() == [[0.0, 0.0]]
    assert batch.times.tolist() == [0.0, 1.0]
    file.seek(0)
    assert from_npz(file, {"x": "x"}, time_key="time.npy").times.tolist() == [5.0, 6.0]


def test_npz_does_not_guess_a_missing_key():
    with pytest.raises(ValueError, match="missing"):
        from_npz(archive(time=[0.0], **{"x.npy": [0]}), {"x": "x"})
    with pytest.raises(ValueError, match="missing"):
        from_npz(archive(time=[0.0], x=[0]), {"x": "x.npy"})


@pytest.mark.parametrize("n", [2**53, 2**53 + 1, -(2**53) - 1])
def test_adapters_refuse_an_integer_that_a_calculation_can_round(n, tmp_path):
    rows = [{"time": 0.0, "x": n}, {"time": 1.0, "x": 0.5}]
    path = tmp_path / "trace.jsonl"
    path.write_text("\n".join(map(json.dumps, rows)))
    for read in (
        lambda: TraceBatch([0.0, 1.0], {"x": np.array([n, 0])}),
        lambda: TraceBatch([0.0, 1.0], {"x": [n, 0.5]}),
        lambda: from_npz(archive(time=[0.0, 1.0], x=[n, 0]), {"x": "x"}),
        lambda: from_steps(rows, {"x": "x"}),
        lambda: from_jsonl(path, {"x": "x"}),
    ):
        with pytest.raises(ValueError, match="integer"):
            read()


def test_a_stage_limit_is_exact():
    n = 2**53 - 1
    assert Predicate("count", "above", lower=n).limits() == (float(n), float("inf"))
    for limits in ({"kind": "above", "lower": n + 1}, {"kind": "below", "upper": n + 1}):
        with pytest.raises(ValueError, match="integer"):
            Predicate("count", **limits).limits()


RULES = {
    "and": lambda p, y: p & (y >= 0),
    "implies": lambda p, y: rt.implies(p, y >= 9),
    "always": lambda p, y: rt.always(p | (y < 0)),
    "between": lambda p, y: p.between(1, 1),
    "count": lambda p, y: p * 2 + y >= 6,
}


def flag_suite(rule, dtype=bool, **options):
    checks = Checks("c")
    checks.require("r", rule(checks.signal("x", dtype=dtype), checks.signal("y")))
    return checks.suite(**options)


@pytest.mark.parametrize("rule", RULES.values(), ids=RULES)
@pytest.mark.parametrize("readings", [[False], [True], [True, False], [None, False], [True, None]])
def test_a_flag_stays_a_flag_on_each_route(rule, readings):
    n, five = len(readings), [5.0] * len(readings)
    times, suite = [float(i) for i in range(n)], flag_suite(rule)
    expected = suite.evaluate({"x": readings, "y": five}, times).verdicts
    rows = [{"time": t, "x": v, "y": 5.0} for t, v in zip(times, readings, strict=True)]
    trace = from_steps(rows, ("x", "y"))
    assert trace.evaluate(suite).verdicts == expected
    assert stack([trace, trace]).evaluate(suite).verdicts == expected * 2
    if None not in readings:
        batch = TraceBatch(times, {"x": np.array(readings), "y": five})
        assert batch.evaluate(suite).verdicts == expected


def test_each_route_refuses_flags_in_a_number_signal():
    checks = Checks("c")
    checks.require("r", checks.signal("x") >= 0)
    signals, times = {"x": [True, float("nan")]}, [0.0, 1.0]
    trace = TraceBatch(times, signals)
    numbers = TraceBatch(times, {"x": [1.0, 2.0]})
    for check in (
        lambda: checks.evaluate(signals, times),
        lambda: trace.evaluate(checks.suite()),
        lambda: stack([numbers, trace]).evaluate_counts(checks.suite()),
    ):
        with pytest.raises(TypeError, match=r"signal 'x' holds flags.*dtype=bool"):
            check()


@pytest.mark.parametrize("backend", ["torch", "jax"])
def test_a_flag_stays_a_flag_on_an_array_backend(backend):
    pytest.importorskip(backend)
    suite = flag_suite(RULES["and"], backend=backend)
    for flag, passed in ((False, "false"), (True, "true")):
        for x in ([flag], np.array([flag])):
            assert suite.evaluate({"x": x, "y": [5.0]}, [0.0]).verdicts == (TriBool(passed),)
    signals = {"x": [False, None], "y": [5.0, 5.0]}
    assert suite.evaluate(signals, [0.0, 1.0]).verdicts == (TriBool.FALSE,)
    numbers = flag_suite(lambda x, y: x < y, float, backend=backend)
    with pytest.raises(TypeError, match="dtype=bool"):
        numbers.evaluate(signals, [0.0, 1.0])


@pytest.mark.parametrize("backend", ["numpy", "torch", "jax"])
def test_no_route_reads_the_numbers_0_and_1_as_flags(backend, tmp_path):
    pytest.importorskip(backend)
    times, one = [0.0, 0.5], np.array([1, 1], np.uint8)
    checks, stored = Checks("flag"), Checks("number")
    checks.require("r", ~checks.signal("x", dtype=bool).sustained_for(1.0))
    stored.require("r", ~(stored.signal("x") != 0).sustained_for(1.0))
    np.savez(tmp_path / "numbers.npz", time=times, x=one)
    np.savez(tmp_path / "flags.npz", time=times, x=one.astype(bool))

    def routes(row, name):
        steps = [{"time": t, "x": v} for t, v in zip(times, row, strict=True)]
        (tmp_path / "a.jsonl").write_text("\n".join(map(json.dumps, steps)))
        return (
            TraceBatch(times, {"x": row}),
            from_steps(steps, ["x"]),
            from_jsonl(tmp_path / "a.jsonl", ["x"]),
            from_npz(tmp_path / name, ["x"]),
            from_sim(Binding.from_series(times, {"device/a/x": np.array(row)}), {"x": "device/a/x"}),
        )

    # Live, a dwell of 1 is -inf before it is complete, and ~ counts this as true.
    raw = Behavior.sampled(times, one)
    assert [(~raw.sustained_for(1.0)).at(t) for t in times] == [False, False]
    suite, numbers = checks.suite(backend=backend), stored.suite(backend=backend)
    for trace in routes(one.tolist(), "numbers.npz"):
        for batch in (trace, stack([trace, trace])):
            with pytest.raises(TypeError, match="'x' holds numbers.*x != 0"):
                batch.evaluate(suite)
            assert set(batch.evaluate(numbers).lane_verdicts) == {True}
    for trace in routes([True, True], "flags.npz"):
        gaps = TraceBatch(times, {"x": [np.nan, np.nan]})  # a dwell is still not complete
        assert stack([trace, gaps]).evaluate(suite).lane_verdicts == (True, True)
        assert trace.evaluate(suite).lane_verdicts == (True,)
        # A new batch holds floats, so a flag signal refuses it.
        with pytest.raises(TypeError, match="holds numbers"):
            TraceBatch(times, dict(trace.signals)).evaluate(suite)
