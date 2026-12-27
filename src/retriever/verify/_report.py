# SPDX-License-Identifier: Apache-2.0
"""Explicit host reporting for exact checks."""

from __future__ import annotations

from dataclasses import dataclass

from retriever.temporal import TemporalBatchResult
from retriever.types import TriBool


@dataclass(frozen=True)
class Violation:
    """First confirmed cause, ordered by tick and then declaration order."""

    tick: int
    time: float
    rule: str
    robot_id: str | None
    stage: str | None


@dataclass(frozen=True, eq=False)
class CheckReport:
    """One verdict per lane. Only a confirmed failure has a violation."""

    verdicts: tuple[TriBool, ...]
    violations: tuple[Violation | None, ...]
    result: TemporalBatchResult

    @classmethod
    def from_result(cls, result, owners, include_traces):
        host = result.to_host(include_traces=include_traces)
        verdicts = tuple(TriBool.from_optional(v) for v in host.overall_verdict)
        violations = []
        for i, name in enumerate(host.first_violated_rule):
            if name is None:
                violations.append(None)
                continue
            if name in host.rule_causes:
                rule, robot, stage = host.rule_causes[name][i]
            else:
                rule = name
                robot, stage = owners.get(name, (None, None))
            violations.append(
                Violation(
                    int(host.first_violation_tick[i]),
                    float(host.first_violation_time[i]),
                    rule,
                    robot,
                    stage,
                )
            )
        return cls(verdicts, tuple(violations), host)

    @property
    def lane_verdicts(self):
        return tuple(v.to_optional() for v in self.verdicts)

    @property
    def lane_first_violation_tick(self):
        return tuple(v.tick if v else None for v in self.violations)

    @property
    def lane_first_violated_rule(self):
        return tuple(v.rule if v else None for v in self.violations)

    @property
    def lane_first_violation_robot_id(self):
        return tuple(v.robot_id if v else None for v in self.violations)

    @property
    def lane_first_violation_stage(self):
        return tuple(v.stage if v else None for v in self.violations)
