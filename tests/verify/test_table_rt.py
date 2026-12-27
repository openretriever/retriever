# SPDX-License-Identifier: Apache-2.0
"""Small concrete traces for priority, recovery, margins and terminal rules."""

import shutil
from dataclasses import replace

import numpy as np
import pytest

from retriever.verify.table import CompiledSpecTable, Predicate, Stage, Task, Transition


def example():
    return Task(
        "recover",
        (
            Predicate("height", "above", lower=1),
            Predicate("load", "band", lower=0, upper=3),
            Predicate("lift", "boolean"),
            Predicate("slip", "boolean"),
            Predicate("place", "boolean"),
        ),
        (
            Stage("start", (Transition("carry", ("lift",)),), ("load",)),
            Stage(
                "carry",
                (Transition("retry", ("slip",)), Transition("done", ("place",))),
                ("height", "load"),
            ),
            Stage(
                "retry",
                (Transition("early", ("place",)), Transition("carry", ("lift",))),
                ("load",),
            ),
            Stage("done", safety=("load",), accept=True),
            Stage("early", fail=True),
        ),
    )


def test_slip_must_be_repaired_and_priority_order_is_stable():
    table = CompiledSpecTable.compile([example()])
    row = np.array(
        [
            [0, 1, 1, 0, 0],  # height becomes active only in carry
            [1, 1, 0, 1, 1],  # slip takes priority over place
            [0, 1, 1, 0, 0],
            [3, 1, 0, 0, 1],
            [0, 1, 0, 0, 0],
        ],
        dtype=np.float64,
    )
    batch = np.repeat(row[None], 8, axis=0)
    batch[1, 2, 4] = 1
    batch[2, 1, 0] = np.nan
    batch[3, 1, :2] = (np.nan, 4)
    batch[4, 1, :2] = (-1, 10)
    batch[5, 4, 1] = 6
    batch[6, 1, 3] = np.nan
    batch[6, 2, 0] = 2  # still in carry, so height remains a live invariant
    batch[7, 3, 4] = 0
    batch[7, 4, 0] = 2  # isolate the missing terminal transition
    ids = np.zeros(len(batch), dtype=np.int64)
    r = table.evaluate(batch, ids)
    np.testing.assert_array_equal(r.verdict, [1, 0, -1, 0, 0, 0, -1, 0])
    np.testing.assert_array_equal(r.first_violation_tick, [-1, 2, -1, 1, 1, 4, -1, 4])
    labels = [None if k < 0 else table.rule_names[k] for k in r.first_violated_rule]
    assert labels == [None, "early", None, "load", "height", "load", None, "completion"]
    np.testing.assert_array_equal(r.unknown_count, [0, 0, 1, 1, 0, 0, 1, 0])
    assert r.margin_lo[0] == r.margin_hi[0] == 0.0
    assert r.margin_lo[2] == -np.inf and r.margin_hi[2] == 1
    assert r.margin_lo[3] == -np.inf and r.margin_hi[3] == -1
    assert r.final_stage[1] == 4
    assert r.first_violation_stage.tolist() == [-1, 2, -1, 1, 1, 3, -1, 1]
    assert table.evaluate_counts(batch, ids) == {"pass": 1, "fail": 5, "unknown": 2}


@pytest.mark.parametrize("device", [None, "cpu"])
def test_padded_rows_bands_and_missing_literals(device):
    base = example()
    other = Task(
        "simple",
        (Predicate("height", "below", upper=0), *base.predicates[1:]),
        (
            Stage(
                "start",
                (
                    Transition("finish", ("height", "lift")),
                    Transition("finish", ("place",)),
                ),
            ),
            Stage("finish", accept=True),
        ),
    )
    if device is not None:
        torch = pytest.importorskip("torch")
    t = CompiledSpecTable.compile([base, other], device=device)
    assert t.trans_next.shape == (2, 5, 2)
    assert t.safety_mask.shape == (2, 5, 5)
    assert t.accept_mask.shape == t.fail_mask.shape == (2, 5)
    samples = np.array(
        [[[1, 3, np.nan, 0, 1]], [[0, 3, np.nan, 0, 1]], [[0, 4, 1, 0, 0]]], np.float32
    )
    ids = np.array([1, 1, 0], np.int64)
    if device is not None:
        samples, ids = torch.from_numpy(samples), torch.from_numpy(ids)
    result = t.evaluate(samples, ids).to_host()
    # Known false in the first guard defeats a missing literal. Unknown
    # priority in the second trace must inhibit the unconditional release.
    assert result.verdict.tolist() == [1, -1, 0]
    assert result.unknown_count.tolist() == [0, 1, 0]
    p = t.predicates(samples, ids)
    assert p.lo.shape == (3, 1, 5)
    assert p.lo[:, 0, 0].tolist() == [-1, 0, -1]
    assert p.hi[:, 0, 1].tolist() == [0, 0, -1]
    assert (p.lo[:, 0, 2] >= 0).tolist() == [False, False, True]
    assert (p.hi[:, 0, 2] < 0).tolist() == [False, False, False]


def test_invalid_bank_or_state_never_aliases_another_task():
    task = example()
    for bad in (
        replace(task, stages=()),
        replace(task, stages=(Stage("a", accept=True, fail=True),)),
        replace(task, stages=(Stage("a"),)),
        replace(
            task, stages=(Stage("a", (Transition("absent"),)), Stage("b", accept=True))
        ),
        replace(
            task,
            stages=(
                Stage("a", (Transition("a", ("lift",), ("lift",)),)),
                Stage("b", accept=True),
            ),
        ),
        replace(task, predicates=(Predicate("x", "band", 2, 1),)),
        replace(task, predicates=(Predicate("x", "below", upper=np.inf),)),
        replace(task, predicates=(Predicate("x", "unrecognized"),)),
    ):
        with pytest.raises(ValueError):
            CompiledSpecTable.compile([bad])
    table = CompiledSpecTable.compile([task])
    with pytest.raises(ValueError):
        table.evaluate(np.zeros((1, 1, 5)), np.array([-1]))
    with pytest.raises(ValueError):
        table.evaluate(np.zeros((1, 0, 5)), np.array([0]))
    with pytest.raises(TypeError):
        table.evaluate(np.zeros((1, 1, 5)), np.array([0.0]))
    with pytest.raises(ValueError, match="robot ID"):
        CompiledSpecTable.compile(
            [replace(task, stages=(Stage("end", accept=True, robot_id=" "),))]
        )


@pytest.mark.skipif(not shutil.which("c++"), reason="optional host compiler")
@pytest.mark.parametrize("device", [None, "cpu"])
def test_compiled_blame_is_the_stage_before_transition(device):
    task = example()
    task = replace(
        task,
        stages=tuple(
            replace(stage, robot_id=f"arm-{i}") for i, stage in enumerate(task.stages)
        ),
    )
    data = np.array([[[0, 1, 1, 0, 0], [0, 1, 0, 0, 1]]], np.float64)
    ids = np.zeros(1, dtype=np.int64)
    if device:
        torch = pytest.importorskip("torch")
        data, ids = torch.from_numpy(data), torch.from_numpy(ids)
    table = CompiledSpecTable.compile([task], device=device)
    report = table.evaluate(data, ids, fused=True).to_host()
    assert report.first_violation_stage.tolist() == [1]
    assert report.final_stage.tolist() == [3]
    assert table.robot_names[0][report.first_violation_stage[0]] == "arm-1"
    assert table.rule_names[report.first_violated_rule[0]] == "height"
