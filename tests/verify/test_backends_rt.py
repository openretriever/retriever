# SPDX-License-Identifier: Apache-2.0
"""Checks and stage tables run on a registered array backend."""

from collections import deque

import numpy as np
import pytest

from retriever.temporal.backends import ArrayOps, register_backend, unregister_backend
from retriever.types import TriBool
from retriever.verify import Checks, StageAutomaton, compile_spec_table


class Tagged(np.ndarray):
    """The mock has its own resident type and uses NumPy arithmetic."""


class Ops(ArrayOps):
    calls = set()

    def stage(self, x, dtype=None):
        self.calls.add("stage")
        return super().stage(x, dtype).view(Tagged)

    def fold_time(self, step, state, samples):
        self.calls.add("fold")
        return super().fold_time(step, state, samples)

    def stack(self, parts, axis=-1):
        return super().stack(parts, axis).view(Tagged)

    def full(self, shape, value, dtype=None):
        return super().full(shape, value, dtype).view(Tagged)

    def where(self, cond, yes, no):
        return super().where(cond, yes, no).view(Tagged)


class Probe:
    def matches(self, value):
        return isinstance(value, Tagged)

    def bind(self, device):
        if device not in (None, "cpu"):
            raise ValueError("CPU only")
        return Ops()

    def to_host(self, value):
        Ops.calls.add("report")
        return np.asarray(value)


@pytest.fixture
def probe():
    Ops.calls.clear()
    register_backend("probe", Probe())
    try:
        yield
    finally:
        unregister_backend("probe")


def test_fourth_backend_drives_both_table_and_suite(probe):
    sim = Checks("cell")
    machine = StageAutomaton("lift").watch(go=sim.events("go").pulse)
    machine.stage("wait", on={"go": "done"}).stage("done", accept=True)
    table = compile_spec_table(machine, backend="probe")
    samples = np.array([[0.0, 1], [0, 0], [np.nan, 1]]).view(Tagged)
    ids = np.zeros(3, np.int64).view(Tagged)
    assert isinstance(table.params, Tagged)
    got = table.evaluate(samples[..., None], ids)
    assert "fold" in Ops.calls
    assert type(got.to_host().verdict) is np.ndarray
    assert "report" in Ops.calls
    assert got.verdict_counts() == {"pass": 1, "fail": 1, "unknown": 1}
    with pytest.raises(ValueError, match="fused scans"):
        table.evaluate(samples[..., None], ids, fused=True)
    with pytest.raises(TypeError, match="share a backend"):
        table.evaluate(samples[..., None], np.asarray(ids))
    Ops.calls.clear()
    suite = sim.suite(machine, backend="probe")
    go = np.ma.masked_invalid(np.asarray(samples)).astype(bool)
    report = suite.evaluate({"go": go}, [0.0, 0.1])
    assert report.lane_verdicts == (True, False, None)
    assert {"fold", "report"} <= Ops.calls


@pytest.mark.parametrize("container", [list, tuple, deque])
def test_masked_rows_stay_missing_when_staged_on_a_device(probe, container):
    checks = Checks("cell")
    checks.require("positive", checks.signal("x") >= 0)
    row = np.ma.array([1.0, 1.0, 1.0], mask=[False, True, False])
    suite = checks.suite(backend="probe")
    report = suite.evaluate({"x": container([row])}, [0.0, 1.0, 2.0])
    assert report.verdicts == (TriBool.UNKNOWN,)
