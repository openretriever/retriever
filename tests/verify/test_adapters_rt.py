# SPDX-License-Identifier: Apache-2.0
"""Recompute outcomes from measurements even if all stored labels disagree."""

import json

import numpy as np
import pytest

import retriever.sim as sim
import retriever.verify as rv
from retriever.types import TriBool
from retriever.verify import adapters

TIMES = [0.0, 0.25, 0.5]
FIELDS = {"force": "load", "ready": "contact"}


def process(backend="numpy"):
    checks = rv.Checks("transfer")
    checks.require(
        "force_limit", checks.signal("force") <= 5, robot_id="arm", stage="hold"
    )
    checks.goal("contact", checks.events("ready").pulse)
    return checks.suite(backend=backend)


def rows(loads, forged):
    return [
        {
            "epoch": 1,
            "tick": i + 7,
            "time": time,
            "sensors": {"contact": i == 2, "load": force, "label": forged},
            "success": forged,
            "reward": int(forged),
            "first_violation_tick": i if forged else None,
            "blame": "other" if forged else None,
        }
        for i, (time, force) in enumerate(zip(TIMES, loads, strict=True))
    ]


def recording(kind, path, loads, forged):
    steps = rows(loads, forged)
    if kind == "steps":
        return adapters.from_steps(steps, FIELDS, values_key="sensors")
    if kind == "jsonl":
        path.write_text("".join(json.dumps(s) + "\n" for s in steps))
        return adapters.from_jsonl(path, FIELDS, values_key="sensors")
    if kind == "samples":
        return adapters.from_sim(
            (
                sim.SimSample(s["epoch"], s["tick"], s["time"], s["sensors"])
                for s in steps
            ),
            FIELDS,
        )
    data = {
        "load": np.array(loads, dtype=float),
        "contact": np.array([False, False, True]),
        "success": np.full(3, forged),
        "reward": np.full(3, int(forged)),
    }
    if kind == "binding":
        mapping = {"force": "device/arm/load", "ready": "device/arm/contact"}
        binding = sim.Binding.from_series(
            TIMES, {"device/arm/" + k: v for k, v in data.items()}
        )
        return adapters.from_sim(binding, mapping)
    assert kind == "npz"
    np.savez(
        path, time=TIMES, **data, blame=np.array([{"rule": "other"}], dtype=object)
    )
    return adapters.from_npz(path, FIELDS)


@pytest.mark.parametrize("kind", ["binding", "samples", "steps", "jsonl", "npz"])
def test_outcome_labels_do_not_change_selected_readings(kind, tmp_path):
    reports = []
    for label in (True, False):
        batch = adapters.stack(
            recording(kind, tmp_path / "window.npz", loads, label)
            for loads in ([1, 2, 3], [1, 8, 3], [1, None, 3])
        )
        result = batch.evaluate(process())
        assert result.verdicts == (
            TriBool.TRUE,
            TriBool.FALSE,
            TriBool.UNKNOWN,
        )
        assert result.violations == (
            None,
            rv.Violation(1, 0.25, "force_limit", "arm", "hold"),
            None,
        )
        assert tuple(batch.signals) == tuple(FIELDS)
        reports.append(result)
    assert reports[0].verdicts == reports[1].verdicts
    assert reports[0].violations == reports[1].violations


@pytest.mark.parametrize("backend", ["numpy", "torch", "jax"])
def test_window_batch_agrees_across_providers(backend, tmp_path):
    pytest.importorskip(backend)
    path = tmp_path / "window.npz"
    np.savez(
        path,
        time=TIMES,
        load=[[1, 0, 2], [1, 7, 3], [2, np.nan, 1], [1, np.nan, 10]],
        contact=np.ones((4, 3), bool),
        reward=np.ones(4),
    )
    batch = adapters.from_npz(path, FIELDS)
    suite = process(backend)
    assert batch.evaluate_counts(suite) == {"pass": 1, "fail": 2, "unknown": 1}
    report = batch.evaluate(suite)
    assert report.lane_verdicts == (True, False, None, False)
    assert report.lane_first_violation_tick == (None, 1, None, 2)
    assert report.lane_first_violated_rule == (None, "force_limit", None, "force_limit")


@pytest.mark.parametrize(
    "times",
    [
        [0, 0, 1],
        [0, 2, 1],
        [0, np.nan, 1],
        [0, np.inf, 2],
        [True, 2, 3],
        ["0", 1, 2],
        [],
    ],
)
def test_clock_is_finite_and_strict(times):
    with pytest.raises(TypeError if "0" in times else ValueError):
        adapters.from_steps([{"time": t, "reading": 1} for t in times], ["reading"])


@pytest.mark.parametrize(
    "key",
    [
        "label",
        "reward",
        "success",
        "isSuccess",
        "first_violation_tick",
        "solved",
        "done",
        "terminated",
        "correct",
        "completed",
        "ok",
        "is_ok",
        "gt",
        "episode_win",
        "ground_truth",
        "is_groundtruth",
        "robot/ground-truth/distance",
        "episode.groundTruth",
        "last.score",
        "episode/blame",
        "verdict",
    ],
)
def test_outcomes_cannot_supply_sensor_or_clock(key):
    example = [{"time": 0, key: 1}]
    with pytest.raises(ValueError, match="metadata"):
        adapters.from_steps(example, {"force": key})
    with pytest.raises(ValueError, match="metadata"):
        adapters.from_steps(example, [key])
    with pytest.raises(ValueError, match="metadata"):
        adapters.from_steps(example, ["force"], time_key=key)


def test_absent_readings_are_never_filled_or_turned_into_false():
    sample = rows([1, 2, 1], True)
    del sample[1]["sensors"]["load"]
    sample[1]["load"] = 3
    batch = adapters.from_steps(sample, FIELDS, values_key="sensors")
    assert np.isnan(batch.signals["force"][0, 1])
    assert batch.evaluate(process()).lane_verdicts == (None,)
    binding = sim.Binding.from_series(
        TIMES,
        {
            "device/arm/load": sim.Sparse([0, 2], np.array([1.0, 1.0])),
            "device/arm/contact": np.ones(3, bool),
        },
    )
    saved = adapters.from_sim(
        binding, {"force": "device/arm/load", "ready": "device/arm/contact"}
    )
    np.testing.assert_equal(saved.signals["force"], batch.signals["force"])
    assert saved.evaluate(process()).lane_verdicts == (None,)


def test_incomplete_episodes_are_rejected():
    for change in ({"epoch": 2}, {"tick": 10}, {"tick": False}, {"tick": 7}):
        steps = rows([1, 2, 3], True)
        steps[1].update(change)
        with pytest.raises(ValueError):
            adapters.from_steps(steps, FIELDS, values_key="sensors")
    with pytest.raises(ValueError, match="duplicate"):
        adapters.from_steps([], ["x", "x"])
    with pytest.raises(TypeError, match="'contact' holds a value of the type str"):
        adapters.from_steps([{"time": 0, "contact": "False"}], ["contact"])


def test_safe_file_formats(tmp_path):
    path = tmp_path / "readings.jsonl"
    path.write_text('{"time":0,"load":8,"load":0}\n')
    with pytest.raises(ValueError, match="duplicate"):
        adapters.from_jsonl(path, ["load"])
    windows = tmp_path / "window.npz"
    np.savez(windows, time=TIMES, load=np.array([True, None, False], dtype=object))
    with pytest.raises(ValueError, match="allow_pickle=False"):
        adapters.from_npz(windows, ["load"])
    with pytest.raises(ValueError, match="missing"):
        adapters.from_npz(windows, ["other"])


def test_copies_and_masks_preserve_origin_and_never_broadcast_lanes():
    readings = np.ma.array([1, 2, 3], mask=[False, True, False])
    batch = adapters.TraceBatch(TIMES, {"force": readings})
    readings[0] = 42
    assert batch.signals["force"][0, 0] == 1
    assert np.isnan(batch.signals["force"][0, 1])
    with pytest.raises(ValueError):
        batch.signals["force"][0, 0] = 5
    with pytest.raises(ValueError, match="same batch"):
        adapters.TraceBatch(TIMES, {"a": np.zeros((2, 3)), "b": np.zeros(3)})
    with pytest.raises(ValueError, match="same channels"):
        adapters.stack([batch, adapters.TraceBatch([0, 1, 2], {"force": np.zeros(3)})])


def test_cannot_splice_two_episodes_even_with_increasing_times():
    trace = [
        {"time": 0, "episode_id": "a", "pressure": 0},
        {"time": 1, "episode_id": "b", "pressure": 5},
    ]
    with pytest.raises(ValueError, match="one episode"):
        adapters.from_steps(trace, ["pressure"])


@pytest.mark.parametrize("dtype", [float, int, bool])
def test_a_masked_scalar_in_a_step_is_a_missing_reading(dtype):
    force = np.ma.array([1, 1, 1], mask=[0, 1, 0], dtype=dtype)
    rows = [{"time": float(i), "force": force[i, ...]} for i in range(3)]
    trace = adapters.from_steps(rows, ["force"])
    np.testing.assert_array_equal(trace.signals["force"], [[1.0, np.nan, 1.0]])


def test_flat_steps_distinguish_zero_from_missing():
    batch = adapters.from_steps(
        [{"t": 0, "flag": False}, {"t": 1}, {"t": 2, "flag": True}],
        ["flag"],
        time_key="t",
    )
    np.testing.assert_equal(batch.signals["flag"], [[0, np.nan, 1]])
    check = rv.Checks("safety")
    check.require("observed", ~check.events("flag").pulse)
    assert batch.evaluate(check.suite()).violations[0].tick == 2


def test_binding_keyless_and_unavailable_inputs():
    binding = sim.Binding.from_series(
        TIMES,
        {"sensor/arm/load": np.ones(3)},
        keyless=["sensor"],
        unavailable=["device"],
    )
    trace = adapters.from_sim(
        binding, {"force": "sensor/arm/load", "ready": "device/arm/ready"}
    )
    assert trace.evaluate(process()).verdicts == (TriBool.UNKNOWN,)


def test_unexpected_file_and_duplicate_timestamps(tmp_path):
    path = tmp_path / "readings.npy"
    np.save(path, np.ones((2, 2)))
    with pytest.raises(ValueError, match="named NPZ"):
        adapters.from_npz(path, ["reading"])
    windows = tmp_path / "readings.npz"
    np.savez(windows, time=[0, 0], reading=[0, 1])
    with pytest.raises(ValueError, match="strictly increasing"):
        adapters.from_npz(windows, ["reading"])


def test_binding_owns_path_rules_and_observation_schedule():
    values = np.array([1.0, 2.0, 3.0])
    sample = sim.Binding.from_series(
        TIMES,
        {"sensor.arm.load": values, "sensor.arm": values + 1},
        sep=".",
        keyless=["sensor"],
    )
    assert sample.signal("sensor.arm.load").at(0.25) == 2.0
    trace = adapters.from_sim(sample, {"force": "sensor.arm.load"})
    np.testing.assert_equal(trace.signals["force"], [values])
    with pytest.raises(ValueError, match="event logs"):
        sample.signal("events.arm.release")
