# SPDX-License-Identifier: Apache-2.0
"""Lower temporal predicate streams to a single resident stage-table scan."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from retriever.temporal._array import Arrays, array_kind, to_host
from retriever.temporal._interval import as_number

from .table import StageResult


@dataclass(frozen=True)
class ProtocolSummary:
    rule_names: tuple
    stage_names: tuple
    robot_names: tuple
    ids: Any
    result: StageResult

    def causes(self, verdicts):
        """Decode only after the caller requests a host development report."""
        rule = self.result.first_violated_rule
        stage = self.result.first_violation_stage
        rows = to_host(Arrays.infer([rule]).stack((self.ids, rule, stage)))
        # Development reports already cross the host boundary. Return a
        # catchable error here without reading or asserting IDs inside a scan.
        if np.any(rows[:, 0] < 0):
            raise ValueError("expected one constant, valid task ID per lane")
        return tuple(
            (
                self.rule_names[r],
                self.robot_names[k][q],
                self.stage_names[k][q],
            )
            if r >= 0 and verdict == 0
            else (None, None, None)
            for (k, r, q), verdict in zip(rows, verdicts, strict=True)
        )


def scan(a, args, *, table, binary, mixed, fused):
    """Preserve missing observations when packing Boolean and numeric columns."""
    b, n = args[0].lo.shape
    if not n:
        raise ValueError("protocols require at least one tick")
    if mixed:
        selector = args[-1]
        args = args[:-1]
        lane = selector.lo[:, 0]
        known = (selector.lo == selector.hi) & a.xp.isfinite(selector.lo)
        valid = (known & (selector.lo == lane[:, None])).all(axis=1)
        valid = (
            valid
            & (lane >= 0)
            & (lane < len(table.task_names))
            & (lane == a.xp.floor(lane))
        )
        if a.jax or a.accelerator:
            lane = a.where(valid, lane, -1)
        elif not bool(valid.all()):
            raise ValueError("expected one constant, valid task ID per lane")
        ids = a.cast(lane, a.index)
    else:
        ids = a.full((b,), 0, a.index)

    def column(x, flag):
        if flag:
            x = as_number(a, x)
        return a.where((x.lo == x.hi) & a.xp.isfinite(x.lo), x.lo, np.nan)

    samples = a.stack([column(x, flag) for x, flag in zip(args, binary, strict=True)])
    if a.name != "numpy" and array_kind(table.params) == "numpy":
        if a.accelerator:
            raise TypeError(
                "prepare the protocol with suite(device=...) before device evaluation"
            )
        table = table.to(a.device, backend=a.name)
    result = table.evaluate(samples, ids, fused=fused)
    return ProtocolSummary(
        table.rule_names, table.stage_names, table.robot_names, ids, result
    )
