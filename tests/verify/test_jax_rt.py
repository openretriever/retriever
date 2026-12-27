# SPDX-License-Identifier: Apache-2.0
"""Resident and staged calls must agree, including under an enclosing jit."""

from dataclasses import fields

import numpy as np
import pytest

from retriever.temporal import first, prepare_clock
from retriever.verify import Checks, StageAutomaton
from retriever.verify.table import (
    CompiledSpecTable,
    Predicate,
    Stage,
    Task,
    Transition,
)


def make_tasks(k=32):
    tasks = []
    safety = ("clearance", "force", "temperature")
    release = Transition("premature_release", ("release",))
    grasp = Transition("carry", ("grasp",))
    for i in range(k):
        atoms = (
            Predicate("clearance", "above", lower=i / 64),
            Predicate("force", "below", upper=8 + i / 32),
            Predicate("temperature", "band", lower=16 + i / 64, upper=24 + i / 64),
            Predicate("grasp", "boolean"),
            Predicate("slip", "boolean"),
            Predicate("release", "boolean"),
        )
        carry = (Transition("placed", ("release",)),)
        if i % 2:
            carry += (Transition("retry", ("slip",), ("grasp",)),)
        stages = [
            Stage("wait", (release, grasp), safety),
            Stage("carry", carry, safety),
            Stage("placed", safety=safety, accept=True),
            Stage("premature_release", safety=safety, fail=True),
        ]
        if i % 2:
            stages.append(Stage("retry", (release, grasp), safety))
        tasks.append(Task(f"transfer_{i:02d}", atoms, tuple(stages)))
    return tuple(tasks)


def sample_batch(b, n, seed=6702, *, k=32, dtype=np.float64, offset=0):
    """One release at most. Odd tasks require recovery after a slip."""
    if n < 6 or b < k:
        raise ValueError("use at least six ticks and one lane per task")
    rng = np.random.default_rng(seed)
    idx = np.arange(offset, offset + b, dtype=np.int64)
    ids = idx % k
    samples = np.zeros((b, n, 6), dtype=dtype)
    for j, base in enumerate((1.0, 6.0, 20.0)):
        samples[:, :, j] = rng.random((b, n), dtype=dtype) + base
    samples[:, 1, 3] = 1
    samples[idx % 5 != 0, 2, 4] = 1
    samples[idx % 3 != 0, 3, 3] = 1
    samples[idx % 11 != 0, n - 1, 5] = 1
    # Exercise the closed threshold, early failures and simultaneous violations.
    samples[idx % 7 == 0, 0, 0] = ids[idx % 7 == 0] / 64
    samples[idx % 13 == 0, 0, 1] = 10.0
    samples[idx % 17 == 0, n // 2, 0] = -1.0
    samples[idx % 19 == 0, n - 1, 2] = 30.0
    samples[idx % 23 == 0, n - 1, :2] = (-1.0, 12.0)
    return samples, ids


def drop_sensors(samples, seed=6703, *, all_columns=False):
    """Drop a random 5% of measured cells, with intact event commands by default."""
    rng = np.random.default_rng(seed)
    columns = samples.shape[-1] if all_columns else 3
    total = 0
    for col in range(columns):
        mask = rng.random(samples.shape[:2], dtype=np.float32) < 0.05
        samples[:, :, col][mask] = np.nan
        total += int(mask.sum())
    return total


jax = pytest.importorskip("jax")
jnp = jax.numpy


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_table_vmap_masked_ids_and_permutation(dtype):
    x, ids = sample_batch(4096, 9, dtype=dtype)
    drop_sensors(x, all_columns=True)
    table = CompiledSpecTable.compile(make_tasks())
    expected = table.evaluate(x, ids)
    perm = np.random.default_rng(71).permutation(len(ids))
    with jax.enable_x64(True):
        resident = table.to("jax")
        samples, index = jax.device_put((x[perm], ids[perm]))
        with jax.transfer_guard("disallow"):
            actual = jax.block_until_ready(resident.evaluate(samples, index))
        assert actual.verdict_counts() == expected.verdict_counts()
        got = actual.to_host()
        for field in fields(got):
            np.testing.assert_equal(
                getattr(got, field.name), getattr(expected, field.name)[perm]
            )
        bad = jnp.array([-1, 32])
        result = resident.evaluate(samples[:2], bad).to_host()
        assert result.verdict.tolist() == [-1, -1]
        assert result.first_violated_rule.tolist() == [-1, -1]
        assert result.final_stage.tolist() == [-1, -1]
        short = samples[:2]
        with jax.transfer_guard("disallow"):
            bank = jax.block_until_ready(resident.predicates(short, bad))
        assert not np.any(np.asarray((bank.lo >= 0) | (bank.hi < 0)))
        with pytest.raises(TypeError, match="share a backend"):
            resident.evaluate(x, ids)


def test_invalid_dynamic_clock_and_selector_cannot_pass():
    sim = Checks("two")
    done = sim.events("done").pulse
    selector = sim.signal("row")
    machines = []
    for i in range(2):
        m = StageAutomaton(str(i)).watch(finish=done)
        m.stage("begin", on={"finish": "end"}).stage("end", accept=True)
        machines.append(m)
    suite = sim.suite(machines, task_id=selector, device="jax")
    x = jax.device_put(
        {
            "row": np.array(
                [[0, 0], [1, 1], [0, 1], [1.5, 1.5], [-1, -1], [2, 2], [np.nan, 0]]
            ),
            "done": np.ones((7, 2), bool),
        }
    )
    assert suite.evaluate_counts(x, jnp.array([0.0, 1.0])) == {
        "pass": 2,
        "fail": 0,
        "unknown": 5,
    }
    for t in ([1.0, 0.0], [0.0, np.nan], [0.0, np.inf]):
        assert suite.evaluate_counts(x, jnp.array(t)) == {
            "pass": 0,
            "fail": 0,
            "unknown": 7,
        }
        with pytest.raises(ValueError):
            prepare_clock(t, backend="jax")


def test_first_occurrences_on_a_decimal_clock():
    with jax.enable_x64(True):
        sim = Checks("pulses")
        sim.goal("precedence", first(sim.events("a")) < first(sim.events("b")))
        data = {"a": [[True, False]], "b": [[False, True]]}
        suite = sim.suite(backend="jax")
        assert suite.evaluate(data, [1.7e9, 1.7e9 + 0.1]).lane_verdicts == (True,)
        both = {"a": [[True, False]], "b": [[True, False]]}
        assert suite.evaluate(both, [1.7e9, 1.7e9 + 0.1]).lane_verdicts == (False,)


def test_32_bit_floats_are_refused():
    start, times = 1.7e9, [0.0, 1.0, 2.0]
    host = np.array([[start, start + 30, start + 60]])
    checks = Checks("rate")
    signal = checks.signal("x")
    checks.require("step", signal - signal.prev(start) <= 0.5)
    with jax.enable_x64(False):
        for run in (
            lambda: checks.suite(backend="jax").evaluate({"x": host}, times),
            lambda: CompiledSpecTable.compile(make_tasks()).to("jax"),
        ):
            with pytest.raises(ValueError, match="64-bit floats.*jax_enable_x64"):
                run()
