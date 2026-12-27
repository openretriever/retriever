# SPDX-License-Identifier: Apache-2.0
"""retriever.temporal is the home of the rules, with and without NumPy."""

import ast
import subprocess
import sys
from pathlib import Path

import pytest

import retriever.flow
import retriever.temporal as rt
from retriever import Behavior
from retriever.rt.step import StepCompileError, step_program

TIMES = [0.0, 1.0, 2.0]
LIVE = {
    "always",
    "eventually",
    "held_for",
    "implies",
    "in_order",
    "once_within",
    "sequence",
    "since",
    "sustained_until",
}
RECORDING = {
    "TemporalBatchResult",
    "TruthArray",
    "evaluate_batch",
    "first",
    "first_before",
    "input_signal",
    "prepare_clock",
    "until",
}


def test_each_rule_has_one_home():
    assert set(rt.__all__) == LIVE | RECORDING
    assert len(rt.__all__) == len(set(rt.__all__))
    # A type checker reads __all__ only if it is one literal list.
    body = ast.parse(Path(rt.__file__).read_text("utf-8")).body
    lists = [
        x.value
        for x in body
        if isinstance(x, ast.Assign) and x.targets[0].id == "__all__"
    ]
    assert [ast.literal_eval(x) for x in lists] == [rt.__all__]
    # The two rules that flow exported before are the same objects, without a warning.
    code = (
        "from retriever.flow import always, sequence\n"
        "import retriever.temporal as rt\n"
        "assert always is rt.always and sequence is rt.sequence"
    )
    subprocess.run([sys.executable, "-W", "error", "-c", code], check=True)
    assert set(rt.__all__) & set(dir(retriever.flow)) == {"always", "sequence"}
    for name in ("eventually", "evaluate_batch", "input_signal"):
        with pytest.raises(AttributeError):
            getattr(retriever.flow, name)


def test_a_live_program_needs_no_numpy_to_import_the_rules():
    code = f"""
import sys
sys.modules["numpy"] = None
from retriever.temporal import *
import retriever.temporal as rt
assert set(rt.__all__) == {LIVE}
always, eventually, held_for
for name in {sorted(RECORDING)}:
    try:
        exec(f"from retriever.temporal import {{name}}")
    except ImportError as error:
        assert name in str(error) and "retriever-core[temporal]" in str(error)
    else:
        raise SystemExit(name)
try:
    rt.typo
except AttributeError:
    pass
else:
    raise SystemExit("typo")
"""
    subprocess.run([sys.executable, "-B", "-c", code], check=True)


FINISHED = {
    "until": rt.until,
    "first": lambda p, q: rt.first(p) < rt.first(q),
    "first_before": rt.first_before,
}


@pytest.mark.parametrize("name", FINISHED)
def test_a_live_program_cannot_sample_a_rule_that_needs_the_recording(name):
    p = Behavior.sampled(TIMES, [True, False, False])
    q = Behavior.sampled(TIMES, [False, True, False])
    rule = FINISHED[name](p, q)
    for live in (rule, ~rule, rt.always(rule), rt.implies(p, rule), rule.prev(False)):
        with pytest.raises(RuntimeError, match="finished recording.*evaluate_batch"):
            live.at(2.0)
        with pytest.raises(
            StepCompileError, match="finished recording.*evaluate_batch"
        ):
            step_program({"out": live})
    out = rt.evaluate_batch(rule, {}, TIMES, aggregation={"rule": "final"})
    expected = [[1, 1, 0]] if name == "until" else [[0, 1, 1]]
    assert out.truth["rule"].tolist() == expected


def test_an_input_signal_has_no_live_readings():
    x = rt.input_signal("x")
    for live in (
        x,
        x >= 0,
        x.running_max(),
        rt.eventually(x >= 0),
        rt.until(x >= 0, x < 0),
    ):
        with pytest.raises(RuntimeError, match="recording.*evaluate_batch"):
            live.at(1.0)
