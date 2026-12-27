# SPDX-License-Identifier: Apache-2.0
"""Independent checks of temporal order, event compilation and mixed tables."""

from itertools import product

import numpy as np
import pytest

import retriever.temporal as rt
from retriever import Behavior
from retriever.temporal import always, eventually, first, until
from retriever.verify import (
    Checks,
    CheckSuite,
    StageAutomaton,
    Transition,
    compile_spec_table,
)
from retriever.verify.table import CompiledSpecTable


def flags(values):
    """Read 1 and 0 as flags, and NaN as a gap."""
    return np.ma.masked_invalid(values).astype(bool)


def possible_first(row, times):
    options = set()
    for flag, t in zip(row, times, strict=True):
        if flag != 0:
            options.add(t)
        if flag == 1:
            break
    else:
        options.add(None)
    return options


@pytest.mark.parametrize("device", [None, "cpu"])
@pytest.mark.parametrize("clock", [[0, 0.1, 0.25], [0, 1e-6, 0.5]])
def test_first_matches_every_completion_of_missing_ticks(device, clock):
    if device:
        pytest.importorskip("torch")
    pairs = list(product((0, 1, np.nan), repeat=6))
    sim = Checks("order")
    sim.goal("earlier", first(sim.events("a")) < first(sim.events("b")))
    suite = sim.suite(device=device)
    result = suite.evaluate(
        {"a": flags(np.array(pairs)[:, :3]), "b": flags(np.array(pairs)[:, 3:])}, clock
    )
    for pair, actual in zip(pairs, result.lane_verdicts, strict=True):
        outcomes = {
            a is not None and b is not None and a < b
            for a in possible_first(pair[:3], clock)
            for b in possible_first(pair[3:], clock)
        }
        assert actual is (outcomes.pop() if len(outcomes) == 1 else None), pair


def test_an_event_is_a_flag_and_a_goal_needs_one():
    sim = Checks("events")
    assert sim.events("pulse").pulse is sim.signal("pulse", dtype=bool)
    with pytest.raises(TypeError):
        sim.signal("pulse")
    with pytest.raises(TypeError):
        sim.goal("number", sim.signal("count"))


@pytest.mark.parametrize("device", [None, "cpu"])
def test_bounds_windows_and_nested_until(device):
    if device:
        pytest.importorskip("torch")
    sim = Checks("guards")
    x = sim.signal("x")
    ok = x.between(0, 2, tol=0.25)
    start, end = (sim.events(k).pulse for k in ("start", "end"))
    sim.require("within", always(ok))
    sim.goal("min", x.window_min(0.5) >= 1)
    sim.goal("max", x.window_max(0.5) <= 2)
    sim.goal("dwell", ok.sustained_for(1))
    nested = until(ok, until(ok, end, within=(0.25, 0.5)), within=0.25)
    sim.goal("route", eventually(start & nested))
    suite = sim.suite(device=device)
    signals = {
        "x": [[-0.25, 2.25, 1, 2, 1], [0, 1, 0.5, 2, 1]],
        "start": flags([[1, 0, 0, 0, 0]] * 2),
        "end": flags([[0, 0, 1, 0, 0], [0, 0, 0, 0, 1]]),
    }
    r = suite.evaluate(signals, np.arange(5) * 0.25, include_traces=True)
    assert r.lane_verdicts == (True, False)
    assert r.result.margin_lo["within"].tolist() == [np.inf, np.inf]
    assert tuple(r.result.verdicts["route"]) == (True, False)
    assert tuple(r.result.verdicts["min"]) == (True, False)
    assert tuple(r.result.verdicts["max"]) == (True, True)
    assert tuple(r.result.truth_for("dwell").to_optional()[0]) == (
        False,
        False,
        False,
        False,
        True,
    )


def mixed():
    sim = Checks("mixed")
    done = sim.events("done").pulse
    gap, selected = sim.signal("gap"), sim.signal("task")
    machines = []
    for k in range(32):
        m = StageAutomaton(f"task_{k}")
        m.watch(done=done)
        m.predicate("clearance", gap, lo=k)
        m.stage(
            "wait", robot_id=f"arm_{k}", safety=("clearance",), on={"done": "placed"}
        )
        m.stage("placed", accept=True)
        machines.append(m)
    return sim, selected, machines


@pytest.mark.parametrize("device", [None, "cpu"])
def test_heterogeneous_authoring_4096_lanes(device):
    if device:
        pytest.importorskip("torch")
    sim, selected, machines = mixed()
    assert isinstance(compile_spec_table(machines), CompiledSpecTable)
    suite = sim.suite(machines, task_id=selected, device=device)
    assert isinstance(suite, CheckSuite)
    ids = np.arange(4096) % 32
    data = {
        "gap": np.full((4096, 3), 15.0),
        "task": np.repeat(ids[:, None], 3, axis=1),
        "done": np.tile([False, True, False], (4096, 1)),
    }
    data["gap"][::13, 0] = np.nan
    expected = [
        (False if k > 15 else None if i % 13 == 0 else True) for i, k in enumerate(ids)
    ]
    actual = suite.evaluate(data, [0, 1, 2])
    assert actual.lane_verdicts == tuple(expected)
    assert actual.lane_first_violation_stage[20] == "wait"
    assert actual.lane_first_violation_robot_id[20] == "arm_20"
    assert actual.lane_first_violated_rule[20] == "clearance"
    assert actual.result.overall_margin_hi[20] == -5
    assert actual.result.overall_unknown_count[0] == 1
    perm = np.random.default_rng(351).permutation(len(ids))
    other = suite.evaluate({k: v[perm] for k, v in data.items()}, [0, 1, 2])
    for field in (
        "lane_verdicts",
        "lane_first_violation_tick",
        "lane_first_violated_rule",
        "lane_first_violation_stage",
        "lane_first_violation_robot_id",
    ):
        assert getattr(other, field) == tuple(getattr(actual, field)[i] for i in perm)
    for field in ("overall_margin_hi", "overall_margin_lo", "overall_unknown_count"):
        np.testing.assert_equal(
            getattr(actual.result, field)[perm], getattr(other.result, field)
        )
    for value in (17.0, 0.5, np.nan, 32.0):
        data["task"] = data["task"].astype(float)
        data["task"][0, 2] = value
        with pytest.raises(ValueError, match="constant"):
            suite.evaluate_counts(data, [0, 1, 2])


def test_suite_snapshot_and_conflicting_bindings():
    sim, selector, machines = mixed()
    with pytest.raises(ValueError, match="task ID"):
        sim.suite(machines)
    with pytest.raises(ValueError, match="same streams"):
        machines[1] = StageAutomaton("alternate").watch(done=sim.events("other").pulse)
        machines[1].predicate("clearance", sim.signal("gap"), lo=1)
        machines[1].stage("complete", accept=True)
        sim.suite(machines, task_id=selector)
    with pytest.raises(ValueError, match="duplicate"):
        machines[0].watch(done=sim.events("done").pulse)
    sim.goal("clearance", sim.signal("gap") > 0)
    with pytest.raises(ValueError, match="distinct"):
        sim.suite(machines[0])


def test_unresolved_priority_cannot_release_or_override_known_failure():
    sim = Checks("priority")
    machine = StageAutomaton("handoff")
    machine.watch(clear=sim.events("clear").pulse, release=sim.events("release").pulse)
    machine.safety("force", sim.signal("load"), hi=3)
    machine.stage(
        "carry",
        on=(
            Transition("reject", ("release",), ("clear",)),
            Transition("done", ("release",)),
        ),
    )
    machine.stage("done", accept=True).stage("reject", fail=True)
    suite = sim.suite(machine, fused=False)
    data = {
        "release": [[True]] * 3,
        "clear": [[None], [False], [None]],
        "load": [[1.0], [1.0], [4.0]],
    }
    result = suite.evaluate(data, [0.0])
    assert result.lane_verdicts == (None, False, False)
    assert result.lane_first_violated_rule == (None, "reject", "force")
    assert result.lane_first_violation_stage == (None, "carry", "carry")
    assert suite.evaluate_counts(data, [0.0]) == {"pass": 0, "fail": 2, "unknown": 1}
    with pytest.raises(ValueError, match="allow_unknown"):
        suite.evaluate(data, [0.0], allow_unknown=True)
    with pytest.raises(ValueError, match="exact"):
        suite.evaluate(data, [0.0], mode="smooth")
    with pytest.raises(ValueError, match="unmasked"):
        suite.evaluate_counts(data, [0.0], active=False)


@pytest.mark.parametrize("device", [None, "cpu"])
def test_masked_samples_and_no_cross_lane_blame(device):
    if device:
        pytest.importorskip("torch")
    sim = Checks("limit")
    sim.require("limit", sim.signal("f").between(0, 2), robot_id="hand", stage="hold")
    suite = sim.suite(device=device)
    f = np.ma.array([[1, 2], [1, 1], [5, 1]], mask=[[0, 0], [1, 0], [0, 1]])
    result = suite.evaluate({"f": f}, [0, 1])
    assert result.lane_verdicts == (True, None, False)
    assert result.lane_first_violation_robot_id == (None, None, "hand")
    assert result.lane_first_violation_stage == (None, None, "hold")


def test_a_stage_limit_reads_a_flag_as_1_or_0():
    checks = Checks("c")
    v, s = checks.signal("v", dtype=bool), checks.signal("x")
    machine = StageAutomaton("m").predicate(
        "a", v.minimum(s.between(0, 1)) * 1, lo=-5.0, hi=1.0
    )
    machine.stage("s", on=(Transition("done", (), ("a",)),)).stage("done", accept=True)
    signals = {"v": np.array([True]), "x": np.array([7.0])}
    assert checks.suite(machine).evaluate(signals, [0.0]).lane_verdicts == (False,)


@pytest.mark.parametrize("backend", ["torch", "jax"])
def test_checks_refuse_another_number_before_they_move_it(backend):
    pytest.importorskip(backend)
    checks = Checks("c")
    checks.goal("g", rt.sequence(checks.signal("p", dtype=bool)))
    with pytest.raises(TypeError, match="'p' holds numbers"):
        checks.suite(backend=backend).evaluate(
            {"p": np.array([0, 255], np.uint8)}, [0.0, 1.0]
        )
    numbers = Checks("n")
    numbers.require("r", numbers.signal("x") >= 0)
    with pytest.raises(TypeError, match="holds flags.*dtype=bool"):
        numbers.suite(backend=backend).evaluate({"x": [False, 2.0]}, [0.0, 1.0])


def test_checks_accept_each_comparison():
    checks = Checks("c")
    s = checks.signal("s")
    step = s - s.prev(0) <= 1
    assert step.dtype is None
    checks.require("step", step)
    checks.require("time", s <= Behavior.time())
    checks.goal("last", (s - s.prev(0)).running_max() >= 1)
    checks.suite(StageAutomaton("m").watch(small=step).stage("s", accept=True))
    rows = {"s": [[0.0, 1.0, 2.0], [0.0, 1.0, 2.5]]}
    assert checks.evaluate(rows, [0.0, 1.0, 2.0]).lane_verdicts == (True, False)


def test_checks_need_a_stream_that_is_known_to_be_boolean():
    untyped = Behavior(lambda t: True).on([0.0])
    with pytest.raises(TypeError, match="Boolean stream"):
        Checks("c").require("r", untyped)
