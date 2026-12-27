# SPDX-License-Identifier: Apache-2.0
"""Compile named tasks to padded arrays and run a shared stage monitor."""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
from math import inf
from typing import Any

import numpy as np

from retriever.temporal._array import Arrays, array_kind, is_zero, to_host
from retriever.temporal._gate import number
from retriever.temporal._interval import TINY, Signal
from retriever.temporal._result import count_codes


@dataclass(frozen=True)
class Predicate:
    """One input column. Closed numeric limits or a binary observation."""

    name: str
    kind: str
    lower: float | None = None
    upper: float | None = None

    def limits(self):
        kinds = {
            "above": (True, False),
            "below": (False, True),
            "band": (True, True),
            "boolean": (False, False),
        }
        if kinds.get(self.kind) != (self.lower is not None, self.upper is not None):
            raise ValueError(f"wrong bounds for {self.name!r} ({self.kind})")
        low, high = (
            open_end if v is None else float(number(v, f"a limit of {self.name!r}"))
            for v, open_end in ((self.lower, -inf), (self.upper, inf))
        )
        if low > high:
            raise ValueError("reversed predicate band")
        return low, high


@dataclass(frozen=True)
class Transition:
    """Ordered guard. Require all positive literals and no negative literals."""

    target: str
    require: tuple[str, ...] = ()
    forbid: tuple[str, ...] = ()


@dataclass(frozen=True)
class Stage:
    name: str
    transitions: tuple[Transition, ...] = ()
    safety: tuple[str, ...] = ()
    accept: bool = False
    fail: bool = False
    robot_id: str | None = None


@dataclass(frozen=True)
class Task:
    name: str
    predicates: tuple[Predicate, ...]
    stages: tuple[Stage, ...]


def _index(names):
    out = {}
    for name in names:
        if not isinstance(name, str) or not name.strip() or name in out:
            raise ValueError(f"invalid or duplicate table name {name!r}")
        out[name] = len(out)
    if not out:
        raise ValueError("empty task, stage or predicate table")
    return out


def _validate_stage(stage, atoms):
    if stage.robot_id is not None and (
        not isinstance(stage.robot_id, str) or not stage.robot_id.strip()
    ):
        raise ValueError("expected a nonempty robot ID")
    if type(stage.accept) is not bool or type(stage.fail) is not bool:
        raise TypeError("terminal flags must be booleans")
    if (
        stage.accept
        and stage.fail
        or (stage.accept or stage.fail)
        and stage.transitions
    ):
        raise ValueError("terminal stages must be distinct and absorbing")
    if len(set(stage.safety)) != len(stage.safety) or set(stage.safety) - atoms.keys():
        raise ValueError("duplicate or unknown safety rule")


def _transitions(stage, stages, atoms, dest, guard):
    """Encode the ordered guards of one row. A negative literal forbids a predicate."""
    for slot, edge in enumerate(stage.transitions):
        if edge.target not in stages:
            raise ValueError("unknown target stage")
        literals = (*edge.require, *edge.forbid)
        if len(literals) != len(set(literals)) or set(literals) - atoms.keys():
            raise ValueError("unknown or conflicting guard")
        if not literals and slot < len(stage.transitions) - 1:
            raise ValueError("unconditional guard must be last")
        dest[slot] = stages[edge.target]
        for name in literals:
            guard[slot, atoms[name]] = 1 if name in edge.require else -1


@dataclass(frozen=True)
class StageResult:
    verdict: Any
    margin_lo: Any
    margin_hi: Any
    first_violation_tick: Any
    first_violated_rule: Any
    final_stage: Any
    unknown_count: Any
    first_violation_stage: Any

    def verdict_counts(self):
        return count_codes(self.verdict)

    def to_host(self):
        if array_kind(self.verdict) == "numpy":
            return self
        return StageResult(*(to_host(getattr(self, f.name)) for f in fields(self)))


@dataclass(frozen=True)
class CompiledSpecTable:
    """Static array program. The first declared stage is the initial state."""

    task_names: tuple
    predicate_names: tuple
    stage_names: tuple
    rule_names: tuple
    robot_names: tuple
    params: Any
    boolean: Any
    trans_next: Any
    guard: Any
    safety_mask: Any
    invariant_mask: Any
    accept_mask: Any
    fail_mask: Any
    fail_rule: Any

    @classmethod
    def compile(cls, tasks, *, device=None, backend=None):
        tasks = tuple(tasks)
        names = _index(t.name for t in tasks)
        atoms = _index(p.name for p in tasks[0].predicates)
        stages = [_index(s.name for s in t.stages) for t in tasks]
        failures = dict.fromkeys(s.name for t in tasks for s in t.stages if s.fail)
        rules = _index((*atoms, *failures, "completion"))
        k, m = len(tasks), len(atoms)
        q = max(map(len, stages))
        c = max(1, max(len(s.transitions) for t in tasks for s in t.stages))
        params = np.empty((k, m, 2), np.float64)
        boolean = np.empty((k, m), bool)
        dest = np.full((k, q, c), -1, np.int64)
        guard = np.zeros((k, q, c, m), np.int8)
        safe = np.zeros((k, q, m), bool)
        invariant = np.empty((k, m), bool)
        accept, fail = np.zeros((2, k, q), bool)
        fail_rule = np.full((k, q), -1, np.int64)
        for i, task in enumerate(tasks):
            if tuple(p.name for p in task.predicates) != tuple(atoms):
                raise ValueError("predicate columns must have the same names and order")
            for j, pred in enumerate(task.predicates):
                params[i, j] = pred.limits()
                boolean[i, j] = pred.kind == "boolean"
            if not any(s.accept for s in task.stages):
                raise ValueError("each task needs an accepting stage")
            for j, stage in enumerate(task.stages):
                _validate_stage(stage, atoms)
                accept[i, j], fail[i, j] = stage.accept, stage.fail
                if stage.fail:
                    fail_rule[i, j] = rules[stage.name]
                for name in stage.safety:
                    safe[i, j, atoms[name]] = True
                _transitions(stage, stages[i], atoms, dest[i, j], guard[i, j])
            # Ignore unused padding when determining which safeguards apply
            # even when the monitor no longer knows the physical stage.
            invariant[i] = safe[i, : len(task.stages)].all(axis=0)
        table = cls(
            tuple(names),
            tuple(atoms),
            tuple(map(tuple, stages)),
            tuple(rules),
            tuple(tuple(s.robot_id for s in t.stages) for t in tasks),
            params,
            boolean,
            dest,
            guard,
            safe,
            invariant,
            accept,
            fail,
            fail_rule,
        )
        return (
            table
            if device is None and backend is None
            else table.to(device, backend=backend)
        )

    def to(self, device=None, *, backend=None):
        """Stage all static arrays once. This is outside the measured scan."""
        target = Arrays.target(device, backend)
        if target.jax:
            # A resident table can enter a jitted call before its first scan.
            from . import _jax  # noqa: F401
        source = Arrays.infer([self.params])

        def convert(x):
            dtype = None
            if x.dtype in (source.xp.float32, source.xp.float64):
                dtype = target.real
            elif x.dtype in (source.xp.int32, source.xp.int64):
                dtype = target.index
            if source.name != "numpy" and source.name != target.name:
                x = to_host(x)
            return target.stage(x, dtype)

        return replace(
            self,
            **{
                f.name: convert(getattr(self, f.name))
                for f in fields(self)
                if not f.name.endswith("_names")
            },
        )

    def _validate(self, samples, task_id):
        if np.ma.is_masked(samples):
            raise TypeError("supply masked samples as NaN")
        if np.ma.is_masked(task_id):
            raise TypeError("masked task IDs are not accepted, every lane needs one")
        a = Arrays.infer((self.params, samples, task_id))
        if len({array_kind(x) for x in (self.params, samples, task_id)}) != 1:
            raise TypeError("table, samples and task IDs must share a backend")
        if samples.ndim != 3 or samples.shape[2] != len(self.predicate_names):
            raise ValueError("expected samples shaped (lanes, ticks, predicates)")
        b, n, _ = samples.shape
        if not b or not n or task_id.shape != (b,):
            raise ValueError("need nonempty trajectories and one task ID per lane")
        if a.jax and task_id.dtype not in (a.xp.int32, a.xp.int64):
            raise TypeError("task IDs must be int32 or int64")
        if not a.jax and task_id.dtype != a.xp.int64:
            raise TypeError("task IDs must be int64")
        if samples.dtype not in (a.xp.float32, a.xp.float64):
            raise TypeError("samples must be float32 or float64")
        if (
            not a.jax
            and not a.accelerator
            and not bool(((task_id >= 0) & (task_id < len(self.task_names))).all())
        ):
            raise ValueError("task ID out of range")
        return a

    def predicates(self, samples, task_id):
        """Compute the entire dense predicate bank for inspection or eager scans."""
        a = self._validate(samples, task_id)
        if a.jax:
            from ._jax import predicates

            return predicates(self, samples, task_id)
        return self._predicates(a, samples, task_id)

    def _predicates(self, a, samples, task_id):
        valid = (task_id >= 0) & (task_id < len(self.task_names))
        ids = a.where(valid, task_id, 0)
        return self._bank(
            a,
            samples,
            self.params[ids][:, None],
            self.boolean[ids][:, None],
            valid[:, None, None],
        )

    @staticmethod
    def _bank(a, samples, params, binary, valid=True):
        values = a.cast(samples, a.real)
        known = (
            valid & a.xp.isfinite(values) & (~binary | (values == 0) | (values == 1))
        )
        lower, upper = params[..., 0], params[..., 1]
        v = a.xp.minimum(values - lower, upper - values)
        if a.jax:
            # JAX gives zero for a very small reading or margin.
            small = (a.xp.abs(v) < TINY) & (values != lower) & (values != upper)
            small = small | (a.xp.abs(values) < TINY) & ~is_zero(a, samples)
            known = known & ~small
        v = a.where(binary, a.where(values == 1, a.full((), inf), -inf), v)
        return Signal(a.where(known, v, -inf), a.where(known, v, inf))

    def evaluate(self, samples, task_id, *, fused=None):
        """Return a development report. The default CUDA path is one fused launch."""
        a = self._validate(samples, task_id)
        if a.jax:
            from ._jax import scan_table

            return scan_table(self, samples, task_id)
        cuda = a.torch and a.device.type == "cuda"
        if fused is True and not cuda:
            if a.accelerator or a.name not in ("numpy", "torch"):
                raise ValueError("fused scans require NumPy or PyTorch on CPU or CUDA")
            from ._native import launch_cpu

            return launch_cpu(self, samples, task_id, a.xp)
        if cuda and fused is not False:
            from ._cuda import launch

            return launch(self, samples, task_id)
        return self._run(a, samples, task_id)

    def evaluate_counts(self, samples, task_id, *, fused=None):
        """Return aggregate pass, fail and unknown counts without lane diagnostics."""
        return self.evaluate(samples, task_id, fused=fused).verdict_counts()

    def _scan_protocol(self, a, args, **params):
        """Run this table for the temporal evaluator, which imports no verify code."""
        from ._protocol import scan

        return scan(a, args, table=self, **params)

    def _run(self, a, samples, ids):
        """One update for a vector of lanes or a single lane under vmap."""
        n = samples.shape[-2]
        xp = a.xp
        valid = (ids >= 0) & (ids < len(self.task_names))
        ids = a.where(valid, ids, 0)
        params, binary = self.params[ids], self.boolean[ids]
        invariant = self.invariant_mask[ids]
        zero = a.full(ids.shape, 0, a.index)
        high = a.full(ids.shape, inf)
        missing = zero - 1
        initial = (zero, zero, missing, missing, missing, zero != 0, high, high)

        def step(state, item):
            q, gaps, first, rule, failed_in, pending, low, high = state
            t, row = item
            entry = q
            lo, hi = self._bank(a, row, params, binary)
            tm, fm = lo >= 0, hi < 0
            # Safety is evaluated on entry, before the current guard. After
            # an ambiguous guard, only stage-independent violations are proof.
            safety = a.where(pending[..., None], invariant, self.safety_mask[ids, q])
            violated = safety & fm
            bad = xp.any(violated, axis=-1)
            low = xp.minimum(low, xp.amin(a.where(safety, lo, inf), axis=-1))
            high = xp.minimum(high, xp.amin(a.where(safety, hi, inf), axis=-1))
            gaps = gaps + a.sum(safety & ~(tm | fm))

            # In each conjunction, one false literal rules the clause out.
            # Inspect the first guard that could fire. Ambiguity inhibits the
            # transition and permanently disallows a successful certification.
            dest = self.trans_next[ids, q]
            cond = self.guard[ids, q]
            pos, neg = cond > 0, cond < 0
            impossible = (pos & fm[..., None, :]) | (neg & tm[..., None, :])
            unmet = (pos & ~tm[..., None, :]) | (neg & ~fm[..., None, :])
            possible = (dest >= 0) & ~xp.any(impossible, axis=-1)
            choice = a.arg(possible)
            enabled = xp.any(possible, axis=-1)
            ambiguous = enabled & a.pick(xp.any(unmet, axis=-1), choice)
            pending = pending | ambiguous
            gaps = gaps + a.cast(ambiguous, a.index)
            q = a.where(enabled & ~ambiguous, a.pick(dest, choice), q)

            reject = self.fail_mask[ids, q] & ~pending
            new = (first < 0) & (bad | reject)
            blame = a.where(bad, a.arg(violated), self.fail_rule[ids, q])
            first = a.where(new, t, first)
            rule = a.where(new, blame, rule)
            failed_in = a.where(new, entry, failed_in)
            return q, gaps, first, rule, failed_in, pending, low, high

        q, gaps, first, rule, failed_in, pending, low, high = a.fold_time(
            step, initial, samples
        )
        fail = self.fail_mask[ids, q] & ~pending
        accept = self.accept_mask[ids, q]
        incomplete = ~accept & ~fail & ~pending
        missed = incomplete & (first < 0)
        first = a.where(missed, n - 1, first)
        rule = a.where(missed, len(self.rule_names) - 1, rule)
        failed_in = a.where(missed, q, failed_in)
        low = a.where(accept & ~pending, low, -inf)
        high = a.where(fail | incomplete, -inf, high)
        if a.jax or a.accelerator:
            # Never trap on device. Suppress all evidence from the safe
            # placeholder row and return unknown for that lane alone.
            low, high = a.where(valid, low, -inf), a.where(valid, high, inf)
            first, rule, q, failed_in = (
                a.where(valid, x, -1) for x in (first, rule, q, failed_in)
            )
            gaps = a.where(valid, gaps, n)
        return StageResult(
            a.codes(low >= 0, first >= 0), low, high, first, rule, q, gaps, failed_in
        )
