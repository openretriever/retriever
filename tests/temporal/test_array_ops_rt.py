# SPDX-License-Identifier: Apache-2.0
"""Cross-backend contract tests. NumPy defines the exact reference results."""

from __future__ import annotations

import ast
import inspect
import subprocess
import sys

import numpy as np
import pytest

import retriever.temporal as rt
from retriever.temporal import TruthArray, prepare_clock
from retriever.temporal import evaluate_batch as evaluate
from retriever.temporal._ops import held


def same(reference, got, skip_values=False):
    actual = got.to_host()
    for key, expected in vars(reference).items():
        if key == "backend" or (skip_values and key == "values"):
            continue
        value = getattr(actual, key)
        if isinstance(expected, dict):
            assert expected.keys() == value.keys()
            for name in expected:
                np.testing.assert_array_equal(
                    value[name], expected[name], err_msg=f"{key}.{name}"
                )
        else:
            np.testing.assert_array_equal(value, expected, err_msg=key)


def test_no_optional_import_at_startup():
    subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; import retriever.temporal; "
                "assert not {'torch', 'jax', 'jaxlib', 'retriever.temporal._jax'} & sys.modules.keys()"
            ),
        ],
        check=True,
    )


def test_no_tick_loop_in_held():
    tree = ast.parse(inspect.getsource(held))
    assert not any(
        isinstance(node, (ast.For, ast.While, ast.comprehension))
        for node in ast.walk(tree)
    )


@pytest.mark.parametrize("grid", ["regular", "jitter", "uneven", "empty", "single"])
@pytest.mark.parametrize("backend", ["cpu", "resident"])
def test_operators_and_summary_fields(grid, backend):
    rng = np.random.default_rng(672)
    n = {"empty": 0, "single": 1}.get(grid, 57)
    t = np.arange(n) * 0.1
    if grid == "jitter":
        t = np.cumsum(rng.uniform(0.02, 0.1, n))
    if grid == "uneven":
        t = np.cumsum(rng.choice([1e-6, 0.1, 0.2], n))
    data = {
        k: rng.choice([-2.0, -0.0, 1.0, 0.35, np.nan, np.inf], (7, n)) for k in "xy"
    }
    z = rng.choice([0.0, 1.0, np.nan], (7, n))
    data["z"] = np.ma.masked_invalid(z).astype(bool)
    active = rng.random((7, n)) > 0.4
    active[0] = False
    x, y = map(rt.input_signal, "xy")
    flag = rt.input_signal("z", dtype=bool)
    rules = {
        "arith": (x * y) + (x / y) - 0.1,
        "scale": -2 * (-x / 0.5),
        "band": x.band_margin(lo=-1.0, hi=2.0, tol=0.1),
        "bound": rt.always(x >= 0, within=0.33),
        "ever": rt.eventually(x >= 0, within=0.3, eps=1e-9),
        "dwell": (~(x >= 0)).sustained_for(0.3),
        "held": ~flag.held_for(0.3),
        "latched": (x >= 0).latch(reset=flag),
        "prior": flag.prev(False),
        "since": rt.since(x >= 0, y >= 0),
        "goal": rt.sustained_until(x >= 0, y >= 0, within=0.4),
        "unbounded": rt.sustained_until(x >= 0, y >= 0),
        "seq": rt.sequence(x >= 0, flag, y >= 0),
        "negated": ~rt.in_order(x >= 0, flag, y >= 0),
        "known": x.is_missing() | y.is_set(),
        "safe": rt.implies(flag, x <= y),
        "comp": (x < y) & (x >= 0),
        "abs": abs(x),
    }
    agg = {"goal": "final", "held": "final", "seq": "final"}
    core = evaluate(rules, data, t, active=active, aggregation=agg)
    if backend != "numpy":
        torch = pytest.importorskip("torch")
        data = {k: torch.from_numpy(data[k]) for k in "xy"}
        data["z"] = TruthArray(torch.from_numpy(z))
        active = torch.from_numpy(active)
        t = prepare_clock(t, device="cpu") if backend == "cpu" else torch.from_numpy(t)
    out = evaluate(rules, data, t, active=active, aggregation=agg)
    assert out.backend == ("numpy" if backend == "numpy" else "torch:cpu")
    same(core, out)


def test_torch_evaluation_has_no_trajectory_conversion(monkeypatch):
    torch = pytest.importorskip("torch")
    x = rt.input_signal("x")
    v = torch.arange(26, dtype=torch.float64).reshape(2, 13)[:, ::2]
    clock = prepare_clock(np.arange(7) * 0.1, device="cpu")

    def reject(*args, **kwargs):
        raise AssertionError("host conversion")

    with monkeypatch.context() as m:
        for attr in ("item", "numpy", "cpu", "tolist", "__bool__", "__array__"):
            m.setattr(torch.Tensor, attr, reject)
        result = evaluate(
            {"w": x.window_min(0.2), "h": (x >= 0).held_for(0.3)},
            {"x": v},
            clock,
            xp=torch,
            aggregation="final",
        )
    assert result.overall_verdict.tolist() == [1, 1]
    assert result.truth["w"].device == v.device


def test_masked_arrays_aggregate_and_malformed_inputs():
    x = rt.input_signal("x")
    data = {"x": np.ma.array([[0, 2, -3], [1, 2, 3]], mask=[[0, 0, 0], [0, 1, 0]])}
    t = [0, 1, 2]
    result = evaluate(x, data, t)
    assert result.overall_verdict.tolist() == [False, None]
    assert result.truth["rule"].tolist() == [[1, 1, 0], [1, -1, 1]]
    for bad in ([0, 2, 1], [0, 1, np.inf], [0, np.nan, 1], [[0, 1, 2]]):
        with pytest.raises(ValueError):
            evaluate(x, data, bad)
    for options in (
        {"aggregation": {"other": "all"}},
        {"aggregation": "max"},
        {"mode": "soft"},
        {"mode": "smooth", "temperature": 0},
    ):
        with pytest.raises(ValueError):
            evaluate(x, data, t, **options)


@pytest.mark.parametrize("device", [None, "cpu"])
@pytest.mark.parametrize("irregular", [False, True])
def test_smooth_exactly_once_per_sample(device, irregular):
    x = rt.input_signal("x")
    t = np.arange(31) * 0.1
    if irregular:
        t[1::2] += 0.01
    v = np.random.default_rng(99).normal(size=(5, len(t)))
    v[0] = 0.0
    rules = {"lo": x.window_min(0.4), "hi": x.window_max(0.4), "all": x.running_min()}
    ref = evaluate(rules, {"x": v}, t)
    data = v
    if device:
        torch = pytest.importorskip("torch")
        data = torch.tensor(v, requires_grad=True)
    temp = 0.05
    got = evaluate(rules, {"x": data}, t, mode="smooth", temperature=temp)
    same(ref, got, skip_values=True)
    host = got.to_host()
    for name, sign in (("lo", -1), ("hi", 1), ("all", -1)):
        for j in range(len(t)):
            start = 0 if name == "all" else np.searchsorted(t, t[j] - 0.4 - 1e-13)
            logits = sign * v[:, start : j + 1] / temp
            expected = sign * temp * np.logaddexp.reduce(logits, axis=1)
            np.testing.assert_allclose(host.values[name][:, j], expected, atol=2e-14)
    if device:
        sum(v.sum() for v in got.values.values()).backward()
        assert torch.isfinite(data.grad).all()


def test_smooth_empty_segment_and_overflow():
    x = rt.input_signal("x")
    v = [[np.nan, np.nan, 1e200, 1e199]]
    rules = {"r": x.running_max()}
    smooth = evaluate(rules, {"x": v}, [0, 1, 2, 3], mode="smooth", temperature=1e-150)
    np.testing.assert_array_equal(smooth.values["r"], [[np.nan, np.nan, 1e200, 1e200]])
