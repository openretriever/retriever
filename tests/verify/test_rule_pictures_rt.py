# SPDX-License-Identifier: Apache-2.0
"""The pictures of the website show what the checks report."""

import json
import re
from pathlib import Path

import pytest

import retriever.temporal as rt
from retriever import Behavior
from retriever.sim import Binding
from retriever.verify import Checks, StageAutomaton
from retriever.verify.packs import force_limit

SITE = Path(__file__).resolve().parents[2] / "docs-site/src"
PICTURES = json.loads((SITE / "data/rule-pictures.json").read_text("utf-8"))
GUARDS = ("warm", "overlap", "latched", "slip", "regrasp")
CODES = {"T": 1, "True": 1, "F": 0, "False": 0, "?": -1, "None": -1}


def stage_suite():
    """Build the graph of the picture. The flag ``probe`` fails where a test asks."""
    checks = Checks("picture")
    machine = StageAutomaton("machine")
    machine.watch(**{name: checks.signal(name, dtype=bool) for name in GUARDS})
    machine.safety("safe_force", checks.signal("force"), hi=15.0)
    machine.safety("temp_in_range", checks.signal("temp"), lo=18.0, hi=65.0)
    machine.safety("probe", checks.signal("probe", dtype=bool))
    machine.stage("init", on={"warm": "heated"})
    machine.stage("heated", on={"overlap": "transferred"})
    machine.stage("transferred", on={"latched": "docked", "slip": "retry"})
    machine.stage("retry", on={"regrasp": "transferred"})
    machine.stage("docked", accept=True)
    return checks.suite(automaton=machine, fused=False)


def stage_after(suite, trace, tick):
    """Give the stage that the step after ``tick`` starts in."""
    cut = {name: [*row[: tick + 1], row[tick]] for name, row in trace.items()}
    cut |= {name: [*cut[name][:-1], False] for name in GUARDS}
    cut |= {"force": [4.0] * (tick + 2), "probe": [True] * (tick + 1) + [False]}
    (violation,) = suite.evaluate(cut, range(tick + 2)).violations
    return violation and violation.stage


@pytest.mark.parametrize("name", PICTURES["stages"])
def test_the_stage_picture(name):
    picture = PICTURES["stages"][name]
    n = len(picture["readings"]["force"])
    trace = {guard: [False] * n for guard in GUARDS} | {"temp": [59.0] * n, "probe": [True] * n}
    for key, row in picture["readings"].items():
        trace[key] = [x if key == "force" or x is None else bool(x) for x in row]
    suite = stage_suite()
    report = suite.evaluate(trace, range(n))
    assert report.lane_verdicts == (picture["verdict"],)
    (violation,) = report.violations
    seen = violation and {key: getattr(violation, key) for key in ("tick", "rule", "stage")}
    assert seen == picture["violation"]
    stage = "init"
    for step in picture["steps"]:
        if step["edge"] == "unk":
            # The lost reading can be each of the two flags.
            stages = [
                stage_after(suite, trace | {"overlap": [*trace["overlap"][:-1], flag]}, step["tick"])
                for flag in (False, True)
            ]
            assert trace["overlap"][step["tick"]] is None
            assert step["stage"] == stage
            assert step["label"] == " or ".join(stages)
            continue
        after = stage_after(suite, trace, step["tick"])
        assert after == step["stage"]
        if step["edge"] not in (None, "fault"):
            assert step["edge"] == f"{stage}->{after}"
        stage = after
        for key, value in re.findall(r"(\w+)=([\d.]+|True)", step["guard"]):
            assert trace[key][step["tick"]] == (value == "True" or float(value))


@pytest.mark.parametrize("name", PICTURES["traces"])
def test_the_trace_picture(name):
    picture = PICTURES["traces"][name]
    checks = Checks("picture")
    checks.require("force_limit", force_limit(checks.signal("n"), 12.0), robot_id="arm_a")
    report = checks.suite().evaluate({"n": picture["force"]}, [i * 0.25 for i in range(13)])
    assert report.lane_verdicts == (picture["verdict"],)
    (violation,) = report.violations
    seen = violation and (violation.tick, violation.rule, violation.robot_id)
    shown = picture["violation"]
    assert seen == (shown and (shown["tick"], shown["rule"], shown["robot"]))
    assert len(picture["temp"]) == len(picture["stages"]) == 13


@pytest.mark.parametrize("name", PICTURES["gaps"])
def test_the_picture_of_live_and_batch(name):
    picture = PICTURES["gaps"][name]
    times = list(range(len(picture["force"])))
    for row in picture["rows"]:
        live = eval(row["expr"], {"rt": rt, "force": Behavior.sampled(times, picture["force"])})
        batch = eval(row["expr"], {"rt": rt, "force": rt.input_signal("force")})
        truth = rt.evaluate_batch(batch, {"force": picture["force"]}, times).truth["rule"][0]
        shown = [CODES[x] for x in re.findall(r"\b(?:True|False|None|T|F)\b|\?", row["live"])]
        values = [-1 if live.at(t) is None else int(live.at(t)) for t in times]
        # A row without a list shows the last step.
        whole = row["live"].startswith("[")
        assert shown[: None if whole else 1] == (values if whole else values[-1:]), row["expr"]
        codes = [int(x) for x in re.findall(r"-?\b[01]\b", row["batch"])]
        assert codes == (truth.tolist() if whole else truth.tolist()[-1:]), row["expr"]


def test_the_code_in_the_gallery_runs(tmp_path, monkeypatch):
    text = (SITE / "components/visuals/CheckGalleryTabs.astro").read_text("utf-8")
    blocks = re.findall(r"code: `(.*?)`", text, re.S)
    assert len(blocks) == 4
    monkeypatch.chdir(tmp_path)
    Path("episode_01.jsonl").write_text('{"time": 0.0, "contact_n": 3.0}\n')
    binding = Binding.from_series([0.0], {"joint/arm/contact_n": [13.0]})
    scopes = [{"binding": binding} for _ in blocks]
    for block, scope in zip(blocks, scopes, strict=True):
        exec(compile(block, "CheckGalleryTabs.astro", "exec"), scope)
    for scope in scopes[1:3]:
        scope["v"].suite()
    assert scopes[3]["report"].lane_verdicts == (True, False)
    # The values on the cards of the first task.
    slip = [[False, False]] * 3
    trace = {"contact_n": [[5.0, 5.0], [5.0, 13.0], [5.0, None]], "slip_pulse": slip}
    report = scopes[0]["suite"].evaluate(trace, [0.0, 1.0])
    counts = scopes[0]["suite"].evaluate_counts(trace, [0.0, 1.0])
    assert f"v: '{report.lane_verdicts}'" in text
    assert str(report.lane_first_violated_rule).replace("'", '"') in text
    assert str(counts).replace("'", '"') in text
