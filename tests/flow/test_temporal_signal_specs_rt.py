# SPDX-License-Identifier: Apache-2.0
"""Tests for quantitative signal-margin and bounded temporal specification operators."""

from __future__ import annotations

import math
import subprocess
import sys
import tracemalloc

import numpy as np
import pytest

from retriever.flow._op_kinds import _op_kind
from retriever.flow.types import Behavior
from retriever.temporal import (
    TemporalBatchResult,
    always,
    evaluate_batch,
    eventually,
    implies,
    in_order,
    input_signal,
    once_within,
    sequence,
    since,
    sustained_until,
)

# ---------------------------------------------------------------------------
# Lazy-NumPy import isolation & op registration
# ---------------------------------------------------------------------------


def test_import_retriever_without_numpy():
    code = (
        "import sys; "
        "sys.modules['numpy'] = None; "
        "import retriever; "
        "import retriever.flow; "
        "print('OK')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert proc.returncode == 0, f"stderr: {proc.stderr}\nstdout: {proc.stdout}"
    assert "OK" in proc.stdout


def test_op_kinds_registered():
    for op in (
        "margin_above",
        "margin_below",
    ):
        assert _op_kind(op) == "pointwise", op
    for op in (
        "window_min",
        "window_max",
        "eventually",
        "always",
        "since",
        "sustained_for",
    ):
        assert _op_kind(op) == "memory", op


# ---------------------------------------------------------------------------
# Signed margins & three-valued combinators
# ---------------------------------------------------------------------------


def test_signed_margins_and_missing():
    times = [0.0, 0.5, 1.0, 1.5]
    x = Behavior.sampled(times, [1.0, float("nan"), 3.0, 5.0])

    above = x.margin_above(2.0)
    assert [above.at(t) for t in times] == [-1.0, None, 1.0, 3.0]

    below = x.margin_below(4.0)
    assert [below.at(t) for t in times] == [3.0, None, 1.0, -1.0]

    band = x.band_margin(lo=1.5, hi=3.5, tol=0.5)  # effective [1.0, 4.0]
    assert [band.at(t) for t in times] == [0.0, None, 1.0, -1.0]

    lo_only = x.band_margin(lo=2.0)
    assert [lo_only.at(t) for t in times] == [-1.0, None, 1.0, 3.0]

    hi_only = x.band_margin(hi=3.0)
    assert [hi_only.at(t) for t in times] == [2.0, None, 0.0, -2.0]

    with pytest.raises(ValueError):
        x.band_margin()


def test_three_valued_minimum_maximum_and_implies():
    times = [0.0, 1.0, 2.0, 3.0, 4.0]
    a = Behavior.sampled(times, [1.0, -0.5, None, 2.0, -2.0])
    b = Behavior.sampled(times, [2.0, None, 1.5, None, 0.5])

    mand = a.minimum(b)
    assert [mand.at(t) for t in times] == [1.0, None, None, None, -2.0]

    mor = a.maximum(b)
    assert [mor.at(t) for t in times] == [2.0, None, None, None, 0.5]

    # implies is the three-valued ~a | b
    pa = Behavior.sampled(times, [True, False, None, True, True])
    pb = Behavior.sampled(times, [False, None, True, None, True])
    pimp = implies(pa, pb)
    assert [pimp.at(t) for t in times] == [False, True, True, None, True]


# ---------------------------------------------------------------------------
# Causal bounded temporal operators
# ---------------------------------------------------------------------------


def test_window_min_max_and_unbounded_backward_compat():
    times = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5]
    # Backward-compatible boolean unbounded always
    b = Behavior.sampled(times, [True, True, None, True, False, True])
    alw_b = always(b)
    assert [alw_b.at(t) for t in times] == [True, True, None, None, False, False]

    # Unbounded boolean eventually (three-valued latch)
    c = Behavior.sampled(times, [False, None, False, True, False, False])
    ev_c = eventually(c)
    assert [ev_c.at(t) for t in times] == [False, None, None, True, True, True]

    # Both live extrema stay missing until the gap leaves the closed window.
    m = Behavior.sampled(times, [1.0, -0.4, None, 0.8, 1.2, 0.5])
    wmin = m.window_min(1.0)
    wmax = m.window_max(1.0)
    assert [wmin.at(t) for t in times] == [1.0, -0.4, None, None, None, 0.5]
    assert [wmax.at(t) for t in times] == [1.0, 1.0, None, None, None, 1.2]


@pytest.mark.parametrize("backend", ["numpy", "torch", "jax"])
@pytest.mark.parametrize("within", [None, 1.0])
def test_sustained_until_guard_and_goal(backend, within):
    pytest.importorskip(backend)
    times = [0.0, 1.0, 2.0]
    grip = Behavior.sampled(times, [True, True, False])
    height = Behavior.sampled(times, [0.05, 0.08, 0.2])
    # The guard must hold strictly before the goal, including on a release.
    for guard, goal in (
        (grip, height.margin_above(0.1) >= 0),
        (height.margin_below(0.1) >= 0, ~grip),
    ):
        rule = sustained_until(guard, goal, within=within)
        assert [rule.at(t) for t in times] == [False, False, True]
        batch = evaluate_batch(rule, {}, times, backend=backend).to_host()
        assert batch.truth["rule"].tolist() == [[0, 0, 1]]


def test_sustained_until_three_valued():
    times = [0.0, 1.0, 2.0, 3.0]
    guard = Behavior.sampled(times, [True, None, False, True])
    goal = Behavior.sampled(times, [False, False, True, True])
    # The guard before tick 2 has a gap, so neither goal is certain.
    rule = sustained_until(guard, goal)
    assert [rule.at(t) for t in times] == [False, False, None, None]
    # The guard can end at the time of the goal.
    guard = Behavior.sampled(times, [True, True, False, False])
    goal = Behavior.sampled(times, [False, False, True, False])
    rule = sustained_until(guard, goal)
    assert [rule.at(t) for t in times] == [False, False, True, True]


# ---------------------------------------------------------------------------
# Sample-by-sample parity across B=17 lanes, irregular dt, dropouts, perms
# ---------------------------------------------------------------------------


def _assert_parity(
    actual_bt: np.ndarray, expected_bt: list[list[float | bool | None]], label: str
) -> None:
    B, T = actual_bt.shape
    for b in range(B):
        for t in range(T):
            got = actual_bt[b, t]
            exp = expected_bt[b][t]
            if exp is None or (isinstance(exp, float) and math.isnan(exp)):
                assert math.isnan(got), f"{label}[{b},{t}]: expected NaN, got {got!r}"
            elif isinstance(exp, bool):
                if exp:
                    assert got == math.inf, (
                        f"{label}[{b},{t}]: expected True (+inf), got {got!r}"
                    )
                else:
                    assert got == -math.inf, (
                        f"{label}[{b},{t}]: expected False (-inf), got {got!r}"
                    )
            else:
                assert math.isclose(
                    float(got), float(exp), rel_tol=1e-9, abs_tol=1e-9
                ), f"{label}[{b},{t}]: expected {exp!r}, got {got!r}"


def test_parity_b17_irregular_dt_dropouts_and_permutations():
    rng = np.random.default_rng(12345)
    B = 17
    T = 40
    # Irregular non-uniform timestamps
    dts = rng.uniform(0.05, 0.4, size=T - 1)
    times = np.concatenate(([0.0], np.cumsum(dts)))

    raw_x = rng.normal(0.0, 1.5, size=(B, T))
    raw_y = rng.normal(0.0, 1.5, size=(B, T))
    # Inject ~15% NaN sensor dropouts
    raw_x[rng.random((B, T)) < 0.15] = np.nan
    raw_y[rng.random((B, T)) < 0.15] = np.nan

    def rules(sx, sy):
        return {
            "band": sx.band_margin(lo=-1.0, hi=1.0, tol=0.2),
            "win_min": sx.margin_above(-0.5).window_min(0.6),
            "win_max": sy.margin_below(0.8).window_max(0.5),
            "alw_bounded": always(sx.margin_above(-0.3) >= 0, within=0.7),
            "ev_bounded": eventually(sy.margin_above(0.3) >= 0, within=0.6),
            "alw_unb": always(sx.margin_above(-1.5) >= 0),
            "ev_unb": eventually(sy.margin_above(1.5) >= 0),
            "imp": implies(sx >= 0.0, sy >= -0.2),
            "until": sustained_until(sx >= -1.0, sy >= 1.0),
        }

    spec_map = rules(input_signal("x"), input_signal("y"))
    res = evaluate_batch(spec_map, {"x": raw_x, "y": raw_y}, times)
    assert isinstance(res, TemporalBatchResult)

    # Compare every single lane & tick against causal Behavior.sample(t)
    for name in spec_map:
        expected = []
        for b in range(B):
            bx = Behavior.sampled(times, raw_x[b])
            by = Behavior.sampled(times, raw_y[b])
            expr = rules(bx, by)[name]
            expected.append([expr.at(float(t)) for t in times])
        # Only singleton intervals are exact live measurements.
        missing = res.values_lo[name] != res.values_hi[name]
        _assert_parity(np.where(missing, np.nan, res.values[name]), expected, name)

    # Lane permutation invariance (0 mismatches)
    perm = rng.permutation(B)
    res_p = evaluate_batch(
        spec_map, {"x": raw_x[perm], "y": raw_y[perm]}, times
    )
    for name in spec_map:
        np.testing.assert_allclose(
            res_p.values[name], res.values[name][perm], equal_nan=True
        )
    np.testing.assert_array_equal(
        res_p.first_violation_tick, res.first_violation_tick[perm]
    )
    np.testing.assert_allclose(
        res_p.first_violation_time, res.first_violation_time[perm], equal_nan=True
    )
    assert list(res_p.first_violated_rule) == list(res.first_violated_rule[perm])


def test_parity_uniform_grid_van_herk():
    rng = np.random.default_rng(7)
    B = 17
    T = 50
    times = np.linspace(0.0, 4.9, T)  # uniform dt = 0.1
    raw_x = rng.normal(0.0, 1.0, size=(B, T))
    raw_x[rng.random((B, T)) < 0.1] = np.nan

    sx = input_signal("x")
    specs = {
        "wmin": sx.window_min(0.4),
        "wmax": sx.window_max(0.5),
    }
    res = evaluate_batch(specs, {"x": raw_x}, times)
    for name, fn in [
        ("wmin", lambda b: b.window_min(0.4)),
        ("wmax", lambda b: b.window_max(0.5)),
    ]:
        expected = [
            [fn(Behavior.sampled(times, raw_x[b])).at(float(t)) for t in times]
            for b in range(B)
        ]
        width = 4 if name == "wmin" else 5
        missing = np.column_stack(
            [
                np.isnan(raw_x[:, max(0, i - width) : i + 1]).any(axis=1)
                for i in range(T)
            ]
        )
        np.testing.assert_array_equal(
            res.values_lo[name] != res.values_hi[name], missing
        )
        _assert_parity(np.where(missing, np.nan, res.values[name]), expected, name)


def test_held_for_subwindow_floor_counterexample():
    # +0.01 then +2.0 for >= d:
    # window_min(d) stays pinned to +0.01 until +0.01 leaves the window,
    # then rises to +2.0; latched running_max(window_min(d)) records +2.0.
    times = np.array([0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2])
    sig = np.array([[0.01, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0]])
    d = 0.5

    sx = input_signal("s")
    specs = {
        "wmin": sx.window_min(d),
        "sustained": sx.window_min(d).running_max(),
        "held": (sx > 1.0).held_for(d),
    }
    res = evaluate_batch(specs, {"s": sig}, times)
    # At t=0.4, window [0.0, 0.4] still contains 0.01 -> wmin=0.01.
    assert math.isclose(res.values["wmin"][0, 2], 0.01)
    # At t=0.6, window [0.1, 0.6] contains only [0.2, 0.4, 0.6] -> wmin=2.0.
    assert math.isclose(res.values["wmin"][0, 3], 2.0)
    assert math.isclose(res.values["sustained"][0, 2], 0.01)
    assert math.isclose(res.values["sustained"][0, 3], 2.0)
    # held_for(0.5) on (s > 1.0): False at t=0.0, 0.2, 0.4 (elapsed 0.2 < 0.5),
    # True at t=0.8 (0.8 - 0.2 = 0.6 >= 0.5).
    b_sig = Behavior.sampled(times, sig[0])
    held_expected = [(b_sig > 1.0).held_for(d).at(float(t)) for t in times]
    _assert_parity(res.values["held"], [held_expected], "held")

    # eventually(held_for(d)) must NOT latch a 0-second spike at t=0.
    spike = np.array([[2.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0]])
    res_spike = evaluate_batch(
        {"ev_held": eventually((sx > 1.0).held_for(d))},
        {"s": spike},
        times,
    )
    assert list(res_spike.verdicts["ev_held"]) == [False]
    assert np.all(res_spike.values["ev_held"] < 0.0)


def test_first_violation_metadata_and_active_mask():
    times = np.array([0.0, 1.0, 2.0, 3.0])
    x = np.array(
        [
            [1.0, -0.2, 0.5, 1.0],  # violates r1 at tick 1
            [1.0, 1.0, 1.0, 1.0],  # no violation
            [1.0, np.nan, 1.0, 1.0],  # unknown
        ]
    )
    y = np.array(
        [
            [1.0, 1.0, -0.5, 1.0],  # violates r2 at tick 2 (later than r1)
            [1.0, 1.0, -0.1, 1.0],  # violates r2 at tick 2
            [1.0, 1.0, 1.0, 1.0],  # ok
        ]
    )
    specs = {
        "r1": input_signal("x"),
        "r2": input_signal("y"),
    }
    res = evaluate_batch(specs, {"x": x, "y": y}, times)
    assert list(res.first_violation_tick) == [1, 2, -1]
    assert math.isclose(res.first_violation_time[0], 1.0)
    assert math.isclose(res.first_violation_time[1], 2.0)
    assert math.isnan(res.first_violation_time[2])
    assert list(res.first_violated_rule) == ["r1", "r2", None]
    assert list(res.overall_verdict) == [False, False, None]
    assert list(res.worst_margin_tick["r1"]) == [1, 0, 0]
    assert list(res.unknown_count["r1"]) == [0, 0, 1]
    assert math.isclose(res.observed_margin["r1"][0], -0.2)
    assert math.isclose(res.observed_margin["r1"][2], 1.0)

    # Masking out tick 2 clears lane 1's violation
    active = np.ones((3, 4), dtype=bool)
    active[1, 2] = False
    res_m = evaluate_batch(specs, {"x": x, "y": y}, times, active=active)
    assert res_m.first_violation_tick[1] == -1
    assert res_m.overall_verdict[1] is True


def test_final_verdict_uses_the_last_active_tick():
    times = np.array([0.0, 0.5, 1.0, 1.5])
    x = np.array(
        [
            [-0.3, -0.1, 0.25, 0.1],  # starts negative, reaches +0.25 -> True
            [-0.5, -0.2, -0.1, -0.3],  # never reaches >= 0 -> False
        ]
    )
    ev = input_signal("x").running_max()
    dwell = input_signal("x").sustained_for(0.5)
    safe = always(input_signal("safe", dtype=bool))
    reached = ev >= 0
    specs = {"ev": ev, "composite": reached & safe, "double_not": ~~reached, "dwell": dwell}
    signals = {"x": x, "safe": [True] * 4}
    res = evaluate_batch(specs, signals, times, aggregation="final")
    assert list(res.verdicts["ev"]) == [True, False]
    assert list(res.verdicts["composite"]) == [True, False]
    assert list(res.verdicts["double_not"]) == [True, False]
    assert list(res.verdicts["dwell"]) == [True, False]
    all_ticks = evaluate_batch(
        specs, signals, times, aggregation={"ev": "final"}
    )
    assert list(all_ticks.verdicts["ev"]) == [True, False]
    assert list(all_ticks.verdicts["composite"]) == [False, False]
    assert math.isclose(res.margin_lo["ev"][0], 0.25)
    assert math.isclose(res.margin_hi["ev"][1], -0.1)
    assert list(res.first_violation_tick) == [-1, 3]
    assert list(res.first_violated_rule) == [None, "ev"]


def test_half_bounded_interval_margin_propagation():
    times = np.array([0.0, 1.0, 2.0])
    # running_min() produces (-inf, -0.5) at t=2 (NaN at t=0, -0.5 at t=1, +1.0 at t=2).
    x = np.array([[np.nan, -0.5, 1.0]])
    ax = input_signal("x").running_min()
    specs = {
        "above": ax.margin_above(1.0),  # (-inf, -1.5) -> definitely False
        "below": ax.margin_below(1.0),  # (+1.5, +inf) -> definitely True
    }
    res = evaluate_batch(specs, {"x": x}, times)
    assert math.isclose(res.values["above"][0, 2], -1.5)
    assert res.verdicts["above"][0] is False
    assert math.isclose(res.values["below"][0, 2], 1.5)
    assert res.values["below"][0, 2] >= 0.0


def test_bool_ingestion_and_nonfinite_numeric_unknown():
    times = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0])
    # On dtype=bool: True->+inf, False->-inf, a gap->Unknown(nan)
    flag_vals = [[True, False, False] + [np.nan] * 5]
    num_vals = np.array([[1.0, np.nan, np.inf, -np.inf, 0.5, 0.0, -0.5, 2.0]])
    f_sig = input_signal("f", dtype=bool)
    n_sig = input_signal("n")
    res = evaluate_batch(
        {"flag": f_sig, "num": n_sig},
        {"f": flag_vals, "n": num_vals},
        times,
    )
    fv = res.values["flag"][0]
    assert fv[0] == math.inf
    assert fv[1] == -math.inf
    assert fv[2] == -math.inf
    assert all(math.isnan(fv[i]) for i in range(3, 8))
    assert int(res.unknown_count["flag"][0]) == 5

    nv = res.values["num"][0]
    assert nv[0] == 1.0
    assert all(math.isnan(nv[i]) for i in (1, 2, 3))
    assert int(res.unknown_count["num"][0]) == 3

    # A live rule reads a number as a margin, so a batch refuses it.
    for other in (0.0, 1.0, 0.5, -1.0, 2.0, np.inf):
        with pytest.raises(TypeError, match=r"x != 0.*astype\(bool\)"):
            evaluate_batch(f_sig, {"f": [1.0, other]}, times[:2])


def test_overall_suite_summary_and_tie_breaks():
    times = np.array([0.0, 1.0, 2.0, 3.0])
    a = np.array(
        [
            [1.0, 0.2, 0.2, 1.0],  # tie at ticks 1 and 2 -> earliest tick 1
            [1.0, -0.5, 0.5, 1.0],  # fails at tick 1
            [np.nan, np.nan, np.nan, np.nan],  # all unknown
        ]
    )
    b = np.array(
        [
            [1.0, 0.2, 0.1, 1.0],  # smaller margin 0.1 at tick 2 -> beats rule a
            [
                1.0,
                -0.5,
                -0.5,
                1.0,
            ],  # tie on -0.5 at tick 1 -> first declared rule 'a' wins
            [np.nan, np.nan, np.nan, np.nan],
        ]
    )
    specs = {"a": input_signal("a"), "b": input_signal("b")}
    res = evaluate_batch(specs, {"a": a, "b": b}, times)

    assert math.isclose(res.overall_observed_margin[0], 0.1)
    assert res.overall_worst_tick[0] == 2
    assert res.overall_worst_rule[0] == "b"

    assert math.isclose(res.overall_observed_margin[1], -0.5)
    assert res.overall_worst_tick[1] == 1
    assert res.overall_worst_rule[1] == "a"
    assert res.first_violation_tick[1] == 1
    assert res.first_violated_rule[1] == "a"

    assert (
        math.isinf(res.overall_observed_margin[2])
        and res.overall_observed_margin[2] > 0
    )
    assert res.overall_worst_tick[2] == -1
    assert res.overall_worst_rule[2] is None
    assert res.overall_verdict[2] is None
    assert res.overall_unknown_count[2] == 8


def test_values_lo_hi_and_prev_and_sequence_parity():
    times = np.array([0.0, 0.2, 0.5, 0.9, 1.3])
    x = np.array(
        [
            [0.0, 1.5, 0.5, 0.2, 0.0],
            [1.2, 0.0, 0.0, 0.0, 0.0],
            [np.nan, 1.5, 0.0, 0.0, 0.0],
        ]
    )
    y = np.array(
        [
            [0.0, 1.5, 1.5, 0.0, 0.0],
            [1.5, 1.5, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.5, 0.0, 0.0],
        ]
    )
    z = np.array(
        [
            [0.0, 0.0, 0.0, 1.5, 0.0],
            [0.0, 0.0, 1.5, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.5, 0.0],
        ]
    )
    sx = input_signal("x")
    sy = input_signal("y")
    sz = input_signal("z")
    specs = {
        "prev_none": sx.prev(),
        "prev_zero": sx.prev(0.0),
        "prev_bool": (sx > 1.0).prev(False),
        "seq3": sequence(sx > 1.0, sy > 1.0, sz > 1.0),
    }
    res = evaluate_batch(specs, {"x": x, "y": y, "z": z}, times)

    # values_lo / values_hi present with matching (B, T) shape
    for name in specs:
        assert res.values_lo[name].shape == (3, 5)
        assert res.values_hi[name].shape == (3, 5)
    # NaN at (2, 0) shifts to (2, 1) in prev_none
    assert (
        math.isinf(res.values_lo["prev_none"][2, 1])
        and res.values_lo["prev_none"][2, 1] < 0
    )
    assert (
        math.isinf(res.values_hi["prev_none"][2, 1])
        and res.values_hi["prev_none"][2, 1] > 0
    )

    for b in range(3):
        bx = Behavior.sampled(times, x[b])
        by = Behavior.sampled(times, y[b])
        bz = Behavior.sampled(times, z[b])
        _assert_parity(
            res.values["prev_none"][b : b + 1],
            [[bx.prev().at(float(t)) for t in times]],
            "prev_none",
        )
        _assert_parity(
            res.values["prev_zero"][b : b + 1],
            [[bx.prev(0.0).at(float(t)) for t in times]],
            "prev_zero",
        )
        _assert_parity(
            res.values["prev_bool"][b : b + 1],
            [[(bx > 1.0).prev(False).at(float(t)) for t in times]],
            "prev_bool",
        )
        seq_b = sequence(bx > 1.0, by > 1.0, bz > 1.0)
        _assert_parity(
            res.values["seq3"][b : b + 1], [[seq_b.at(float(t)) for t in times]], "seq3"
        )


def test_sustained_for_in_order_and_two_valued_guard():
    times = np.array([0.0, 0.2, 0.3, 0.6, 0.9, 1.2])
    # Lane 0: clean pass (0.5 >= 0 throughout)
    # Lane 1: unknown at t=0.6 (0.3 -> 0.6 -> 0.9 -> 1.2 spans 1.0s)
    # Lane 2: genuine failure at t=0.6 (-0.2)
    x = np.array(
        [
            [0.5, 0.5, 0.5, 0.5, 0.5, 0.5],
            [0.5, 0.5, 0.5, np.nan, 0.5, 0.5],
            [0.5, 0.5, 0.5, -0.2, 0.5, 0.5],
        ]
    )
    sx = input_signal("x")
    specs = {
        "sus_1": sx.sustained_for(0.5, eps=1e-9),
        "sus_0": sx.sustained_for(0.0, eps=1e-9),
        "never_sus": always(~(sx.sustained_for(0.5, eps=1e-9) >= 0)),
        "never_held_2val": always(~(sx >= 0).held_for(0.5, eps=1e-9)),
    }
    res = evaluate_batch(specs, {"x": x}, times)

    # Parity with scalar Behavior.sustained_for(d, eps).at(t)
    for b in range(3):
        bx = Behavior.sampled(times, x[b])
        _assert_parity(
            res.values["sus_1"][b : b + 1],
            [[bx.sustained_for(0.5, eps=1e-9).at(float(t)) for t in times]],
            "sus_1",
        )
        _assert_parity(
            res.values["sus_0"][b : b + 1],
            [[bx.sustained_for(0.0, eps=1e-9).at(float(t)) for t in times]],
            "sus_0",
        )

    # never_sus: lane 0 fails (held 0.5s), lane 1 is Unknown (never false pass!), lane 2 passes (broken by -0.2)
    assert res.verdicts["never_sus"][0] is False
    assert res.verdicts["never_sus"][1] is None
    assert res.verdicts["never_sus"][2] is True

    # Two-valued soundness guard clamps tainted True pass on lane 1 to None.
    assert res.verdicts["never_held_2val"][0] is False
    assert res.verdicts["never_held_2val"][1] is None
    assert res.verdicts["never_held_2val"][2] is True

    # in_order vs guarded sequence under negation
    a = np.array([[np.nan, 1.5, 0.0, 0.0], [1.5, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]])
    b_arr = np.array([[0.0, 0.0, 1.5, 0.0], [0.0, 1.5, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]])
    sa, sb = input_signal("a"), input_signal("b")
    res_s = evaluate_batch(
        {
            "kseq": in_order(sa >= 1.0, sb >= 1.0),
            "never_kseq": always(~in_order(sa >= 1.0, sb >= 1.0)),
            "never_seq_2val": always(~sequence(sa >= 1.0, sb >= 1.0)),
        },
        {"a": a, "b": b_arr},
        np.array([0.0, 0.1, 0.2, 0.3]),
    )
    assert list(res_s.verdicts["never_kseq"]) == [False, False, True]
    assert list(res_s.verdicts["never_seq_2val"]) == [False, False, True]
    # Unknown lane where sequence would wrongly report True without guard:
    a2 = np.array([[np.nan, 0.0, 0.0, 0.0]])
    b2 = np.array([[0.0, 1.5, 0.0, 0.0]])
    res_g = evaluate_batch(
        {
            "never_kseq": always(~in_order(sa >= 1.0, sb >= 1.0)),
            "never_seq_2val": always(~sequence(sa >= 1.0, sb >= 1.0)),
        },
        {"a": a2, "b": b2},
        np.array([0.0, 0.1, 0.2, 0.3]),
    )
    assert res_g.verdicts["never_kseq"][0] is None
    assert res_g.verdicts["never_seq_2val"][0] is None


def test_exact_zero_negation_uses_explicit_truth_masks():
    times = np.array([0.0, 0.1, 0.2, 0.3])
    # x is strictly below 0.8 everywhere except tick 2 where it equals 0.8 exactly.
    x = np.array([[0.2, 0.5, 0.8, 0.3]])
    sx = input_signal("x")
    base_rule = sx.margin_below(0.8) / 0.8
    not_r = ~(base_rule >= 0)
    always_not_r = always(not_r)
    res = evaluate_batch(
        {"base": base_rule, "not_r": not_r, "always_not_r": always_not_r},
        {"x": x},
        times,
    )
    # base_rule is True (1) at all ticks including exact 0.0 at tick 2.
    assert list(res.truth["base"][0]) == [1, 1, 1, 1]
    assert res.verdicts["base"][0] is True
    # The negated predicate is False (0) at all ticks including exact 0.0 at tick 2 — no -0.0 signbit needed.
    assert list(res.truth["not_r"][0]) == [0, 0, 0, 0]
    assert res.verdicts["not_r"][0] is False
    # The negated invariant fails with exact first_violation_tick == 0.
    assert res.verdicts["always_not_r"][0] is False
    assert res.first_violation_tick[0] == 0

    # Also verify exact-zero boundary occurring mid-trace at tick 2 only:
    x2 = np.array([[1.2, 1.5, 0.8, 1.3]])
    res2 = evaluate_batch(
        {"not_r": not_r, "always_not_r": always_not_r},
        {"x": x2},
        times,
    )
    assert list(res2.truth["not_r"][0]) == [1, 1, 0, 1]
    assert res2.verdicts["always_not_r"][0] is False
    assert res2.first_violation_tick[0] == 2
    assert res2.first_violated_rule[0] == "not_r"
    # A flag in a calculation is 1 or 0.
    res_scaled = evaluate_batch(
        {"scaled_not": (~sx.between(hi=0.8)) / 0.8 >= 1.0},
        {"x": x2},
        times,
    )
    assert list(res_scaled.truth["scaled_not"][0]) == [1, 1, 0, 1]
    assert res_scaled.verdicts["scaled_not"][0] is False
    assert res_scaled.first_violation_tick[0] == 2


# ---------------------------------------------------------------------------
# Smooth mode convergence
# ---------------------------------------------------------------------------


def test_smooth_mode_converges_to_exact():
    rng = np.random.default_rng(99)
    times = np.linspace(0.0, 2.0, 21)
    x = rng.normal(0.0, 1.0, size=(5, 21))
    specs = {
        "wmin": input_signal("x").window_min(0.4),
        "wmax": input_signal("x").window_max(0.4),
        "alw": input_signal("x").running_min(),
        "ev": input_signal("x").running_max(),
    }
    exact = evaluate_batch(specs, {"x": x}, times, mode="exact")
    err_hi = {}
    err_lo = {}
    for name in specs:
        r_hi = evaluate_batch(
            specs, {"x": x}, times, mode="smooth", temperature=0.5
        )
        r_lo = evaluate_batch(
            specs, {"x": x}, times, mode="smooth", temperature=0.02
        )
        err_hi[name] = float(np.max(np.abs(r_hi.values[name] - exact.values[name])))
        err_lo[name] = float(np.max(np.abs(r_lo.values[name] - exact.values[name])))
        assert err_lo[name] < err_hi[name], f"{name}: {err_lo[name]} >= {err_hi[name]}"
        assert err_lo[name] < 0.08, f"{name}: error too large {err_lo[name]}"


# ---------------------------------------------------------------------------
# Linear memory test at B=512, T=2048
# ---------------------------------------------------------------------------


def test_linear_memory_b512_t2048():
    B, T = 512, 2048
    times = np.linspace(0.0, 20.47, T)
    rng = np.random.default_rng(0)
    x = rng.standard_normal((B, T), dtype=np.float32).astype(np.float64)

    sx = input_signal("x")
    specs = {
        "wmin": sx.margin_above(-2.0).window_min(0.5),
        "alw": sx.margin_above(-3.0).running_min(),
    }

    tracemalloc.start()
    res = evaluate_batch(specs, {"x": x}, times)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert res.values["wmin"].shape == (B, T)
    assert res.values["alw"].shape == (B, T)
    # 100 MB ceiling confirms linear O(B*T) memory (no T^2 allocation).
    assert peak < 100 * 1024 * 1024, (
        f"tracemalloc peak too high: {peak / (1024 * 1024):.1f} MB"
    )


def test_per_rule_first_violation_time_and_non_finite_clock_rejected():
    """Preserve per-rule first violation times across rules and reject NaN/inf clocks."""
    times = [0.0, 1.0, 2.0]
    sx = input_signal("x")
    sy = input_signal("y")
    res = evaluate_batch(
        {"x_ok": sx.margin_above(0.0), "y_ok": sy.margin_above(0.0)},
        {"x": [[1.0, -1.0, 1.0]], "y": [[1.0, 1.0, -1.0]]},
        times,
    )
    assert res.verdicts["x_ok"][0] is False
    assert res.verdicts["y_ok"][0] is False
    assert int(res.first_violation_tick[0]) == 1
    assert float(res.first_violation_time[0]) == 1.0
    assert res.first_violated_rule[0] == "x_ok"
    assert int(res.rule_first_violation_tick["x_ok"][0]) == 1
    assert float(res.rule_first_violation_time["x_ok"][0]) == 1.0
    assert int(res.rule_first_violation_tick["y_ok"][0]) == 2
    assert float(res.rule_first_violation_time["y_ok"][0]) == 2.0

    for bad_times in (
        [0.0, float("nan"), 2.0],
        [0.0, float("inf")],
        [float("-inf"), 1.0],
    ):
        with pytest.raises(ValueError, match="finite"):
            evaluate_batch(
                {"x_ok": sx.margin_above(0.0)},
                {"x": [[1.0] * len(bad_times)]},
                bad_times,
            )


def test_since_and_once_within_scalar_parity_and_edge_cases():
    """Step 1 past-time since() and once_within() match scalar references including missing/ties/large values."""
    times = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
    p_rows = np.array(
        [
            [1.0, 0.5, -0.2, 0.4, 0.3, -0.5],
            [0.5, math.nan, 0.5, 0.2, 0.1, 0.4],
            [1e18, 1e18, 1e18, -1e18, 0.0, 1e18],
        ],
        dtype=np.float64,
    )
    q_rows = np.array(
        [
            [-0.3, 0.6, -0.1, -0.2, 0.7, -0.1],
            [-0.1, 0.4, -0.2, math.nan, -0.1, -0.3],
            [-1e18, 0.0, -1e18, -1e18, -1e18, 1e18],
        ],
        dtype=np.float64,
    )
    sp = input_signal("p") >= 0.0
    sq = input_signal("q") >= 0.0
    res = evaluate_batch(
        {
            "since": since(sp, sq),
            "once_w": once_within(sq, within=0.2, eps=0.0),
            "once_exact": once_within(sq, within=0.2, eps=0.05),
            "imp": implies(sp, sq),
        },
        {"p": p_rows, "q": q_rows},
        times,
    )
    for b in range(p_rows.shape[0]):
        bp = Behavior.sampled(times, p_rows[b]) >= 0.0
        bq = Behavior.sampled(times, q_rows[b]) >= 0.0
        live = {
            "since": since(bp, bq),
            "once_w": once_within(bq, within=0.2, eps=0.0),
            "once_exact": once_within(bq, within=0.2, eps=0.05),
            "imp": implies(bp, bq),
        }
        for name, rule in live.items():
            expected = [-1 if (v := rule.at(t)) is None else int(v) for t in times]
            assert res.truth[name][b].tolist() == expected, name


def test_scalar_and_batch_signed_predicates_at_zero_and_missing_ticks():
    times = [0, 1, 2, 3, 4]
    x = Behavior.sampled(times, [2.0, 0.5, 1.0, None, 2.0])
    flag = Behavior.sampled(times, [True, True, True, True, False])
    margin = x.margin_above(1.0)
    ok = margin >= 0
    rules = {"and": ok & flag, "or": ok | ~flag, "negation": ~ok}
    result = evaluate_batch(rules, {}, times)
    expected = {
        "and": [1, 0, 1, -1, 0],
        "or": [1, 0, 1, -1, 1],
        "negation": [0, 1, 0, -1, 0],
    }
    for name, rule in rules.items():
        assert result.truth[name][0].tolist() == expected[name]
        assert [
            (-1 if (v := rule.at(t)) is None else int(v)) for t in times
        ] == expected[name]


def test_in_order_needs_each_stage_to_hold():
    times = [0, 1, 2, 3]
    a = Behavior.sampled(times, [0.0, 1.0, 2.0, 2.0]) >= 1.0
    b = Behavior.sampled(times, [0.0, 0.1, 0.2, 0.3]) >= 1.0
    rule = in_order(a, b)
    assert [rule.at(t) for t in times] == [False] * 4
    assert evaluate_batch(rule, {}, times).truth["rule"].tolist() == [[0] * 4]


def test_since_is_three_valued():
    times = list(range(6))
    p = [True, True, True, False, True, True]
    q = [False, None, False, False, True, False]
    rule = ~since(Behavior.sampled(times, p), Behavior.sampled(times, q))
    assert [rule.at(t) for t in times] == [True, None, None, True, False, False]
    assert evaluate_batch(rule, {}, times).truth["rule"].tolist() == [
        [1, -1, -1, 1, 0, 0]
    ]


def test_sustained_for_default_dwell_includes_decimal_edge():
    times = np.arange(21) * 0.1
    values = [-1.0] * 19 + [1.0, 1.0]
    x = Behavior.sampled(times, values)
    dwell = x.sustained_for(0.1)
    result = evaluate_batch(always(~(dwell >= 0)), {}, times)
    assert dwell.at(times[-1]) == 1.0
    assert result.truth["rule"][0, -1] == 0
    assert result.verdicts["rule"][0] is False


@pytest.mark.parametrize("origin", [0.0, 1.7e9])
@pytest.mark.parametrize("eps,end", [(0.0, 31), (1e-9, 30)])
def test_window_rounding_at_epoch_keeps_exact_number_of_ticks(origin, eps, end):
    times = origin + np.arange(40) * 0.001
    values = np.full(40, -1.0)
    values[20] = 1.0
    x = Behavior.sampled(times, values)
    rule = once_within(x >= 0, 0.01, eps=eps)
    assert [i for i, t in enumerate(times) if rule.at(t)] == list(range(20, end))
    result = evaluate_batch(rule, {}, times)
    assert np.flatnonzero(result.truth["rule"][0]).tolist() == list(range(20, end))


def test_batch_latch_reset_set_wins_and_an_unknown_reset_leaves_it_open():
    times = [0, 1, 2, 3, 4]
    flag = Behavior.sampled(times, [True, False, False, True, False])
    reset = Behavior.sampled(times, [False, False, True, True, None])
    rule = flag.latch(reset=reset)
    assert [rule.at(t) for t in times] == [True, True, False, True, True]
    result = evaluate_batch(rule, {}, times, aggregation="final")
    assert result.truth["rule"].tolist() == [[1, 1, 0, 1, -1]]
    assert result.verdicts["rule"][0] is None
    cleared = flag.latch(
        reset=Behavior.sampled(times, [False, False, True, True, True])
    )
    assert (
        evaluate_batch(cleared, {}, times, aggregation="final").verdicts[
            "rule"
        ][0]
        is False
    )


@pytest.mark.parametrize("duration", [np.nan, np.inf, -1.0])
def test_temporal_windows_reject_invalid_durations(duration):
    x = input_signal("x")
    for build in (
        x.window_min,
        x.window_max,
        x.sustained_for,
        lambda d: sustained_until(x >= 0, x >= 0, within=d),
    ):
        with pytest.raises(ValueError, match="duration"):
            build(duration)


def test_batch_rejects_sampled_leaf_on_another_clock():
    rule = always(Behavior.sampled([0, 10, 20], [True, False, True]), within=1.5)
    with pytest.raises(ValueError, match="sampled signal times"):
        evaluate_batch(rule, {}, [0, 1, 2])


def test_smoothing_only_changes_diagnostic_values():
    times = [0.0, 0.1, 0.2, 0.3]
    x = input_signal("x")
    flag = input_signal("flag", dtype=bool)
    rules = {"comparison": x.running_min() >= 0.0, "flag": always((x >= 0) & flag)}
    signals = {"x": [0.01] * 4, "flag": [True, False, None, True]}
    exact = evaluate_batch(rules, signals, times)
    smooth = evaluate_batch(rules, signals, times, mode="smooth")
    for name in rules:
        np.testing.assert_array_equal(smooth.truth[name], exact.truth[name])
        np.testing.assert_array_equal(smooth.values_lo[name], exact.values_lo[name])
        np.testing.assert_array_equal(smooth.values_hi[name], exact.values_hi[name])
        np.testing.assert_array_equal(smooth.verdicts[name], exact.verdicts[name])
    assert smooth.truth["comparison"].tolist() == [[1, 1, 1, 1]]
    assert smooth.values["flag"][0, 1:].tolist() == [-np.inf] * 3


def test_scaling_partial_intervals_preserves_bounds_and_boundary_truth():
    x, y = input_signal("x"), input_signal("y")
    negated = ~x.between(lo=0)
    specs = {
        "left": 2.0 * negated,
        "right": negated * 2.0,
        "add_zero": negated + 0.0,
        "neg": -x,
        "neg_scale": x * -1.0,
        "neg_div": x / -1.0,
        "partial": x.maximum(y) / 25.0,
    }
    result = evaluate_batch(
        specs, {"x": [0.0, 5.0], "y": [None, None]}, [0.0, 1.0]
    )
    for name in ("left", "right", "add_zero"):
        assert result.values[name].tolist() == [[0, 0]]
    for name in ("neg", "neg_scale", "neg_div"):
        assert result.truth[name].tolist() == [[1, 0]]
    assert result.values_lo["partial"].tolist() == [[-np.inf, -np.inf]]
    assert result.values_hi["partial"].tolist() == [[np.inf, np.inf]]


def test_batch_rejects_on_override_with_different_grid():
    x = input_signal("x", dtype=bool).on([0, 1, 2])
    assert (
        evaluate_batch(always(x), {"x": [True] * 3}, [0, 1, 2]).verdicts[
            "rule"
        ][0]
        is True
    )
    with pytest.raises(ValueError, match="schedule"):
        evaluate_batch(always(x), {"x": [True] * 3}, [0, 2, 4])
