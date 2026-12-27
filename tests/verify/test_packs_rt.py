# SPDX-License-Identifier: Apache-2.0
"""Packs expand once and use the same exact stream and automaton semantics."""

from importlib.util import find_spec

import numpy as np
import pytest

from retriever.verify import Checks, StageAutomaton
from retriever.verify.packs import (
    airborne_transfer,
    check_pack,
    dwell_in_zone,
    force_limit,
    handoff_airborne,
    interlock_before,
    no_unwanted_events,
    pose_band,
    predicate,
)

BACKENDS = [name for name in ("numpy", "torch", "jax") if find_spec(name)]


def flags(values):
    """Read 1 and 0 as flags, and NaN as a gap."""
    return np.ma.masked_invalid(values).astype(bool)


@check_pack("station", version=2)
def station(sim, *, limit_n):
    sim.require("pressure", force_limit(sim.signal("force"), limit_n), robot_id="arm")
    sim.require(
        "fault", no_unwanted_events(sim.events("spill").pulse, sim.events("drop").pulse)
    )
    sim.use(
        airborne_transfer,
        prefix="carry",
        giver="a",
        receiver="b",
        height="z",
        support="support",
        seconds=0.25,
        min_height_m=0.06,
        max_support_n=0.01,
        robot_id="arm",
    )


@pytest.mark.parametrize("backend", BACKENDS)
def test_versioned_nested_packs_and_machine(backend):
    sim = Checks("cell")
    sim.use(station, prefix="line", limit_n=5)
    machine = StageAutomaton("handoff")
    machine.watch(go=sim.signal("b", dtype=bool))
    machine.stage("wait", on={"go": "done"}).stage("done", accept=True)
    suite = sim.suite(machine, backend=backend)
    assert suite.pack_versions == {
        "line": "station@2",
        "line.carry": "airborne_transfer@1",
    }
    with pytest.raises(TypeError):
        suite.pack_versions["line"] = "other"
    signals = {
        name: np.full((7, 4), value, dtype=float)
        for name, value in {
            "force": 5,
            "spill": 0,
            "drop": 0,
            "a": 1,
            "b": 1,
            "z": 0.06,
            "support": 0.01,
        }.items()
    }
    signals["force"][1, 2] = 5.1
    signals["support"][2] = 0.011
    signals["z"][3, 1:3] = np.nan
    signals["drop"][4, 1] = np.nan
    signals["spill"][5, 0] = 1
    signals["force"][5, 0] = 6
    signals["a"][6] = [0, 1, 0, 1]
    signals |= {name: flags(signals[name]) for name in ("spill", "drop", "a", "b")}
    t = [0, 0.25, 0.5, 0.75]
    res = suite.evaluate(signals, t)
    assert res.lane_verdicts == (True, False, False, None, None, False, False)
    assert res.lane_first_violated_rule[1:3] == ("line.pressure", "line.carry.overlap")
    assert res.lane_first_violation_stage[2] == "handoff"
    assert res.lane_first_violation_robot_id[2] == "arm"
    assert res.lane_first_violated_rule[5] == "line.pressure"
    assert suite.evaluate_counts(signals, t) == {"pass": 1, "fail": 4, "unknown": 2}
    sim.use(station, prefix="second", limit_n=8)
    assert "second" not in suite.pack_versions


@pytest.mark.parametrize("backend", BACKENDS)
def test_predicates_are_constructed_once_and_never_receive_samples(backend):
    builds = []

    @predicate
    def seated(e, z, yaw):
        builds.append(e)
        return pose_band(e, z, yaw, xy_m=0.02, z_m=0.01, yaw_rad=0.1)

    sim = Checks("seat")
    x, z, yaw = (sim.signal(k) for k in ("xy", "z", "yaw"))
    sim.goal("aligned", dwell_in_zone(seated(x, z, yaw), 0.25))
    sim.goal("order", interlock_before(sim.events("close"), sim.events("run")))
    suite = sim.suite(backend=backend)
    s = {
        k: np.full((6, 3), v, dtype=float)
        for k, v in {"xy": 0.02, "z": -0.01, "yaw": -0.1, "close": 0, "run": 0}.items()
    }
    s["close"][:, 0] = s["run"][:, 1] = 1
    s["xy"][1, 1] = -0.001
    s["yaw"][2, 2] = np.nan
    s["close"][3, :] = [0, 1, 0]
    s["z"][4, 1] = -0.012
    s["run"][5, 0] = np.nan
    s |= {name: flags(s[name]) for name in ("close", "run")}
    for _ in range(2):
        assert suite.evaluate(s, [0, 0.25, 0.5]).lane_verdicts == (
            True,
            False,
            None,
            False,
            False,
            None,
        )
    assert len(builds) == 1 and builds[0] is x
    both = {k: v[:1] for k, v in s.items()} | {"run": s["close"][:1]}
    assert suite.evaluate(both, [0, 0.25, 0.5]).lane_verdicts == (False,)


def test_failed_pack_does_not_leak_signals_or_rules():
    sim = Checks("cell")
    flag = sim.signal("busy", dtype=bool)
    sim.require("line.guard", flag)

    @check_pack("line", version=1)
    def overlapping(scope):
        scope.require("guard", scope.signal("leak", dtype=bool))

    @check_pack("bad", version=1)
    def conflicting(scope):
        scope.require("new", scope.signal("added", dtype=bool))
        scope.signal("busy", dtype=float)

    for pack, exc in ((overlapping, ValueError), (conflicting, TypeError)):
        with pytest.raises(exc):
            sim.use(pack)
    with pytest.raises(ValueError):
        sim.use(check_pack("empty", version=1)(lambda s: None))
    with pytest.raises(ValueError):
        sim.use(overlapping, prefix="a.b")
    suite = sim.suite()
    assert list(suite.specs) == ["line.guard"] and suite.required_signals == ("busy",)
    assert not suite.pack_versions
    sim.use(overlapping, prefix="separate")
    with pytest.raises(ValueError, match="duplicate pack"):
        sim.use(overlapping, prefix="separate")
    with pytest.raises(TypeError, match="check_pack"):
        sim.use(lambda s: s)


def test_reject_malformed_pack_boundaries():
    sim = Checks("fixture")
    x, flag = sim.signal("x"), sim.signal("flag", dtype=bool)
    for bad in (-1, 0, 1.1, True, "1"):
        with pytest.raises(ValueError):
            check_pack("bad", version=bad)(lambda s: s)
    for limit in (-0.1, np.inf, np.nan, False):
        error = TypeError if limit is False else ValueError
        with pytest.raises(error):
            force_limit(x, limit)
        with pytest.raises(error):
            dwell_in_zone(flag, limit)
    with pytest.raises(ValueError):
        no_unwanted_events()
    with pytest.raises(TypeError):
        force_limit(flag, 3)
    with pytest.raises(TypeError):
        predicate(lambda: True)()
    with pytest.raises(TypeError):
        handoff_airborne(x, flag, x, x, min_height_m=0.1, max_support_n=1)
