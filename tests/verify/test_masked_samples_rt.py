# SPDX-License-Identifier: Apache-2.0
"""A masked reading stays missing in checks and traces. Stage tables refuse it."""

import numpy as np
import pytest

from retriever.types import TriBool
from retriever.verify import Checks, StageAutomaton, compile_spec_table
from retriever.verify.adapters import TraceBatch

TIMES = [0.0, 1.0, 2.0]
ROW = np.ma.array([1.0, 1.0, 1.0], mask=[False, True, False])
T, U = 1, -1


def test_checks_and_trace_snapshots():
    checks = Checks("cell")
    checks.require("positive", checks.signal("x") >= 0)
    for values in (ROW, [ROW], [list(ROW)]):
        trace = TraceBatch(TIMES, {"x": values})
        np.testing.assert_array_equal(trace.signals["x"], [[1.0, np.nan, 1.0]])
        for report in (trace.evaluate(checks), checks.evaluate({"x": [ROW]}, TIMES)):
            assert report.verdicts == (TriBool.UNKNOWN,)


def test_stage_tables_reject_masked_samples():
    machine = StageAutomaton("lift").watch(go=Checks("cell").events("go").pulse)
    machine.stage("wait", on={"go": "done"}).stage("done", accept=True)
    table, ids = compile_spec_table(machine), np.zeros(1, np.int64)
    samples = np.array([[[0.0], [1.0]]])
    assert table.evaluate(samples, ids).verdict.tolist() == [T]
    samples = np.ma.array(samples, mask=[[[False], [True]]])
    for read in (table.evaluate, table.predicates):
        with pytest.raises(TypeError, match="masked"):
            read(samples, ids)
    assert table.evaluate(samples.filled(np.nan), ids).verdict.tolist() == [U]


def test_stage_tables_reject_masked_task_ids():
    machine = StageAutomaton("lift").watch(go=Checks("cell").events("go").pulse)
    machine.stage("wait", on={"go": "done"}).stage("done", accept=True)
    table = compile_spec_table(machine)
    samples = np.array([[[0.0], [1.0]]])
    ids = np.ma.array(np.zeros(1, np.int64), mask=[True])
    for read in (table.evaluate, table.evaluate_counts, table.predicates):
        with pytest.raises(TypeError, match="masked task"):
            read(samples, ids)
    shown = np.ma.array(np.zeros(1, np.int64))
    assert table.evaluate(samples, shown).verdict.tolist() == [T]
