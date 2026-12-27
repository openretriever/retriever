# SPDX-License-Identifier: Apache-2.0
"""The guide on rules runs as written and lists what live stepping supports."""

import re
from pathlib import Path

import numpy as np
import pytest

import retriever.temporal as rt
from retriever import Behavior
from retriever.rt.step import StepCompileError, step_program

ROOT = Path(__file__).resolve().parents[2]
GUIDES = (
    ROOT / "docs/guide_rules.md",
    ROOT / "docs-site/src/content/docs/concepts/temporal-rules.mdx",
)
TIMES = [0.0, 1.0, 2.0, 3.0]

COMPILED = {
    "between": lambda p, q, m: m.between(0, 5),
    "&": lambda p, q, m: p & q,
    "|": lambda p, q, m: p | q,
    "~": lambda p, q, m: ~p,
    "prev": lambda p, q, m: p.prev(False),
    "held_for": lambda p, q, m: p.held_for(1),
    "sequence": lambda p, q, m: rt.sequence(p, q),
    ".latch()": lambda p, q, m: p.latch(),
    "always": lambda p, q, m: rt.always(p),
    "implies": lambda p, q, m: rt.implies(p, q),
    ">>": lambda p, q, m: p >> q,
}
REFUSED = {
    "eventually": lambda p, q, m: rt.eventually(p),
    "once_within": lambda p, q, m: rt.once_within(p, 1),
    "in_order": lambda p, q, m: rt.in_order(p, q),
    "window_min": lambda p, q, m: p.window_min(1),
    "window_max": lambda p, q, m: p.window_max(1),
    "always(..., within=...)": lambda p, q, m: rt.always(p, within=1),
    "since": lambda p, q, m: rt.since(p, q),
    "sustained_for": lambda p, q, m: p.sustained_for(1),
    "sustained_until": lambda p, q, m: rt.sustained_until(p, q),
    "until": lambda p, q, m: rt.until(p, q),
    "first": lambda p, q, m: rt.first(p) < rt.first(q),
    "first_before": lambda p, q, m: rt.first_before(p, q),
    "margin_above": lambda p, q, m: m.margin_above(5),
    "margin_below": lambda p, q, m: m.margin_below(5),
    "band_margin": lambda p, q, m: m.band_margin(lo=0, hi=5),
}


def leaves():
    return (
        Behavior.sampled(TIMES, [True, True, True, False]),
        Behavior.sampled(TIMES, [False, False, True, True]),
        Behavior.sampled(TIMES, [1.0, 2.0, 3.0, -1.0]),
    )


@pytest.mark.parametrize("page", GUIDES, ids=lambda path: path.name)
def test_every_python_block_runs(page):
    blocks = re.findall(r"^```python\n(.*?)^```", page.read_text("utf-8"), re.S | re.M)
    assert blocks
    for block in blocks:
        exec(compile(block, page.name, "exec"), {})


@pytest.mark.parametrize("page", GUIDES, ids=lambda path: path.name)
def test_the_guide_lists_the_operators_that_step_program_compiles(page):
    _, found, section = page.read_text("utf-8").partition("### Running a rule live\n")
    assert found
    compiled, refused = section.split("\n### ")[0].split("cannot compile these yet")
    assert all(f"`{name}`" in compiled for name in COMPILED)
    assert all(f"`{name}`" in refused for name in REFUSED)


@pytest.mark.parametrize("name", COMPILED)
def test_listed_operators_compile(name):
    rule = COMPILED[name](*leaves())
    steps = step_program({"out": rule}).replay(TIMES)[1]
    assert [row["out"] for row in steps] == [rule.at(t) for t in TIMES]


@pytest.mark.parametrize("name", REFUSED)
def test_other_listed_operators_do_not_compile_but_run_in_batch(name):
    rule = REFUSED[name](*leaves())
    with pytest.raises(StepCompileError):
        step_program({"out": rule})
    truth = rt.evaluate_batch(rule, {}, np.asarray(TIMES)).truth["rule"]
    assert truth.shape == (1, len(TIMES))
    if name in {"until", "first", "first_before"}:
        with pytest.raises(RuntimeError, match="finished recording"):
            rule.at(1.0)
    else:
        rule.at(1.0)


@pytest.mark.parametrize("page", GUIDES, ids=lambda path: path.name)
def test_the_guide_defines_each_rule_once(page):
    text = page.read_text("utf-8")
    rows = re.findall(r"^\| (`.*?) \| ", text, re.M)
    listed = {name for row in rows for name in re.findall(r"`(\w+)\(", row)}
    assert listed == set(rt.__all__) - {
        "TemporalBatchResult",
        "TruthArray",
        "evaluate_batch",
        "input_signal",
        "prepare_clock",
    }
    assert text.count("from retriever.flow import") == 1
