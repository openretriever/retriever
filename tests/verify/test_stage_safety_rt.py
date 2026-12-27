# SPDX-License-Identifier: Apache-2.0
"""Regression cases for ambiguous stages, empty traces and exact acceptance."""

import shutil
from importlib.util import find_spec
from itertools import product

import numpy as np
import pytest

from retriever.temporal import evaluate_batch, prepare_clock, since, until
from retriever.temporal._array import Arrays, to_host
from retriever.verify import Checks, StageAutomaton, compile_spec_table


def devices():
    yield "numpy"
    if find_spec("torch") is not None:
        import torch

        yield "cpu"
        if torch.cuda.is_available():
            yield "cuda"
    if find_spec("jax") is not None:
        yield "jax"


DEVICES = tuple(devices())
SCANS = [
    (device, fused)
    for device in DEVICES
    for fused in ([None] if device == "jax" else [False, True])
    if not fused or device == "cuda" or shutil.which("c++")
]


def flags(values):
    """Read 1 and 0 as flags, and NaN as a gap."""
    return np.ma.masked_invalid(values).astype(bool)


def line(sim, name):
    m = StageAutomaton(name)
    m.watch(move=sim.events("move").pulse, stop=sim.events("stop").pulse)
    m.predicate("near", sim.signal("gap"), lo=1)
    m.safety("load", sim.signal("load"), hi=5)
    m.stage(
        "start", robot_id="arm", on={"move": "end", "stop": "early"}, safety=("near",)
    )
    m.stage("end", accept=True)
    m.stage("early", fail=True)
    return m


@pytest.mark.parametrize(("device", "fused"), SCANS)
def test_uncertain_exit_cannot_create_a_stage_local_failure(device, fused):
    sim = Checks("line")
    machine = line(sim, "test")
    suite = sim.suite(machine, device=device, fused=fused)
    # Complete the unknown event both ways. The final gap and stop matter
    # only on one path. Load remains a requirement on both paths.
    data = {
        "move": flags([[0, x, 0] for x in (1, 0, *[np.nan] * 5)]),
        "stop": flags([[0, 0, 0]] * 3 + [[0, 0, 1]] * 4),
        "gap": [[2, 2, 0]] * 3 + [[2, 2, 2], [0, 2, 2], [2, 0, 2], [2, 2, 2]],
        "load": [[1, 1, 1]] * 6 + [[1, 1, 6]],
    }
    report = suite.evaluate(data, [0, 1, 2])
    assert report.lane_verdicts == (True, False, None, None, False, False, False)
    assert report.lane_first_violation_tick == (None, 2, None, None, 0, 1, 2)
    assert report.lane_first_violation_stage[2:4] == (None, None)
    assert report.lane_first_violated_rule[-3:] == ("near", "near", "load")
    assert all(x == -np.inf for x in report.result.overall_margin_lo[2:4])
    assert all(x >= 0 for x in report.result.overall_margin_hi[2:4])
    assert suite.evaluate_counts(data, [0, 1, 2]) == {
        "pass": 1,
        "fail": 4,
        "unknown": 2,
    }


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("ticks", [0, 1, 3, 7, 8])
def test_empty_batch_preserves_the_time_axis(device, ticks):
    sim = Checks("empty")
    x = sim.signal("x")
    p = x >= 0
    rules = {
        "since": since(p, p),
        "until": until(p, p),
        "bounded": until(p, p, 1),
        "held": p.held_for(1),
        "dwell": p.sustained_for(1),
        "high": x.window_max(1),
        "low": x.window_min(1),
    }
    times = np.arange(ticks)
    values = np.empty((0, ticks))
    arrays = Arrays.target(device)
    actual = evaluate_batch(
        rules,
        {"x": arrays.stage(values)},
        prepare_clock(times, device=device),
        mode="smooth",
    ).to_host()
    assert actual.overall_verdict.shape == (0,)
    for name in rules:
        assert actual.truth[name].shape == (0, ticks)
        assert actual.values[name].shape == (0, ticks)
    sim.require("dwell", rules["dwell"])
    assert sim.suite(device=device).evaluate_counts({"x": values}, times) == {
        "pass": 0,
        "fail": 0,
        "unknown": 0,
    }


@pytest.mark.parametrize(("device", "fused"), SCANS)
def test_invalid_selector_is_local_and_a_valid_batch_can_follow(device, fused):
    sim = Checks("select")
    tasks = [line(sim, label) for label in ("a", "b")]
    suite = sim.suite(tasks, task_id=sim.signal("which"), device=device, fused=fused)
    ids = [
        [0, 0],
        [1, 1],
        [0, 1],
        [0.5, 0.5],
        [np.nan, 1],
        [-1, -1],
        [2, 2],
        [np.inf, np.inf],
    ]
    data = {
        "which": np.asarray(ids),
        "gap": np.full((len(ids), 2), 2.0),
        "load": np.ones((len(ids), 2)),
        "move": np.ones((len(ids), 2), bool),
        "stop": np.zeros((len(ids), 2), bool),
    }
    a = Arrays.target(device)
    if not (a.accelerator or a.jax):
        with pytest.raises(ValueError, match="task ID"):
            suite.evaluate_counts(data, [0, 1])
    else:
        assert suite.evaluate_counts(data, [0, 1]) == {
            "pass": 2,
            "fail": 0,
            "unknown": 6,
        }
    with pytest.raises(ValueError, match="task ID"):
        suite.evaluate(data, [0, 1])

    bank = compile_spec_table(*tasks, device=device)
    rows = a.stage(np.tile([[[1.0, 0.0, 2.0, 1.0]]], (3, 1, 1)))
    bad = a.stage(np.array([-1, 1, 2]), a.index)
    if not (a.accelerator or a.jax):
        with pytest.raises(ValueError, match="task ID"):
            bank.evaluate(rows, bad, fused=fused)
    else:
        report = bank.evaluate(rows, bad, fused=fused).to_host()
        assert report.verdict.tolist() == [-1, 1, -1]
        assert report.final_stage.tolist() == [-1, 1, -1]
        assert report.first_violated_rule.tolist() == [-1, -1, -1]
        pred = bank.predicates(rows, bad)
        assert not to_host((pred.lo >= 0) | (pred.hi < 0))[[0, 2]].any()
    good = a.stage(np.zeros(3), a.index)
    assert bank.evaluate(rows, good, fused=fused).verdict_counts()["pass"] == 3
    assert (
        suite.evaluate_counts({k: v[:2] for k, v in data.items()}, [0, 1])["pass"] == 2
    )


@pytest.mark.parametrize(("device", "fused"), SCANS)
def test_every_known_verdict_survives_all_completions(device, fused):
    """No completion of a missing guard can refute a reported pass or fail."""
    sim = Checks("all_paths")
    table = compile_spec_table(line(sim, "start"), device=device)
    a = Arrays.target(device)
    rows = np.array(list(product((0.0, 1.0, np.nan), repeat=6))).reshape(-1, 3, 2)
    gap = np.broadcast_to([2.0, 2.0, 0.0], rows.shape[:2])
    samples = np.concatenate(
        (rows, gap[..., None], np.ones_like(gap[..., None])), axis=2
    )
    ids = a.stage(np.zeros(len(rows)), a.index)
    result = table.evaluate(a.stage(samples), ids, fused=fused).to_host()

    # Enumerate the 64 concrete event sequences independently. At the
    # third tick, being in start already violates clearance on entry.
    concrete = np.array(list(product((0.0, 1.0), repeat=6))).reshape(-1, 3, 2)
    move, stop = concrete.transpose(2, 0, 1)
    passed = (move[:, 0] == 1) | ((stop[:, 0] == 0) & (move[:, 1] == 1))
    matches = (np.isnan(rows[:, None]) | (rows[:, None] == concrete)).all(axis=(2, 3))
    assert np.all(~matches[result.verdict == 1] | passed)
    assert np.all(~matches[result.verdict == 0] | ~passed)
    resolved = ~np.isnan(rows).any(axis=(1, 2))
    np.testing.assert_equal(result.verdict[resolved], passed.astype(np.int8))
    ambiguous = (matches & passed).any(axis=1) & (matches & ~passed).any(axis=1)
    assert ambiguous.any()
    assert np.all(result.first_violation_tick[ambiguous] == -1)
    assert np.all(result.first_violated_rule[ambiguous] == -1)


def test_resident_torch_validation_never_traps(monkeypatch):
    """Exercise the device validation policy on eager Torch without a GPU."""
    torch = pytest.importorskip("torch")

    def trap(*args, **kwargs):
        raise AssertionError("validation must not issue a device assertion")

    monkeypatch.setattr(torch, "_assert_async", trap, raising=False)
    monkeypatch.setattr(Arrays, "accelerator", property(lambda a: a.torch))
    test_invalid_selector_is_local_and_a_valid_batch_can_follow("cpu", False)


@pytest.mark.skipif(not shutil.which("c++"), reason="optional host compiler")
def test_fused_lane_function_masks_indices_before_any_read():
    """Call the shared lane kernel below the CPU host's early ValueError."""
    from retriever.verify._native import launch_cpu

    table = compile_spec_table(line(Checks("belt"), "item"))
    rows = np.tile([[[1.0, 0.0, 2.0, 1.0]]], (3, 1, 1))
    for ids in ([-1, 0, 1], [np.iinfo(np.int64).min, 0, np.iinfo(np.int64).max]):
        res = launch_cpu(table, rows, np.asarray(ids, dtype=np.int64), np)
        assert res.verdict.tolist() == [-1, 1, -1]
        assert res.final_stage.tolist() == [-1, 1, -1]
        assert res.first_violation_tick.tolist() == [-1, -1, -1]
        assert res.unknown_count.tolist() == [1, 0, 1]
    good = launch_cpu(table, rows, np.zeros(3, dtype=np.int64), np)
    assert good.verdict.tolist() == [1, 1, 1]


@pytest.mark.parametrize("device", DEVICES)
def test_checks_reject_unsafe_options_before_reading_the_trace(device):
    checks = Checks("pressure")
    checks.require("positive", checks.signal("pressure") > 0)
    suite = checks.suite(device=device)
    for evaluate in (suite.run, suite.evaluate, suite.evaluate_counts):
        with pytest.raises(ValueError, match="allow_unknown"):
            evaluate({}, [], allow_unknown=True)
        with pytest.raises(ValueError, match="exact"):
            evaluate({}, [], mode="smooth")
        with pytest.raises(ValueError, match="unmasked"):
            evaluate({"pressure": [[0]]}, [0], active=[[False]])
