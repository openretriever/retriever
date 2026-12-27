# SPDX-License-Identifier: Apache-2.0
"""Device-side reductions. Only explicit reporting methods cross to the host."""

from __future__ import annotations

from dataclasses import dataclass, field, fields, replace
from math import inf, nan
from typing import Any

import numpy as np

from ._array import Arrays, to_host


def count_codes(codes):
    """Export just three integers, with no per-episode diagnostics."""
    a = Arrays.infer([codes])
    totals = to_host(a.stack([(codes == n).sum() for n in (1, 0, -1)])).tolist()
    return dict(zip(("pass", "fail", "unknown"), totals, strict=True))


@dataclass
class TemporalBatchResult:
    """Tensor verdicts use 1/0/-1 and rule IDs index rule_names (-1 = absent).

    A margin is finite only for a rule that is a number, such as
    ``x.band_margin(lo, hi)``. A flag has the margin inf or -inf.
    """

    rule_names: tuple
    first_violation_tick: Any
    first_violation_time: Any
    first_violated_rule: Any
    overall_verdict: Any
    overall_observed_margin: Any
    overall_worst_tick: Any
    overall_worst_rule: Any
    overall_margin_lo: Any
    overall_margin_hi: Any
    overall_unknown_count: Any
    values: dict = field(default_factory=dict)
    values_lo: dict = field(default_factory=dict)
    values_hi: dict = field(default_factory=dict)
    truth: dict = field(default_factory=dict)
    verdicts: dict = field(default_factory=dict)
    margin_lo: dict = field(default_factory=dict)
    margin_hi: dict = field(default_factory=dict)
    worst_margin_tick: dict = field(default_factory=dict)
    unknown_count: dict = field(default_factory=dict)
    observed_margin: dict = field(default_factory=dict)
    rule_first_violation_tick: dict = field(default_factory=dict)
    rule_first_violation_time: dict = field(default_factory=dict)
    backend: str = "numpy"
    rule_causes: dict = field(default_factory=dict)

    def truth_for(self, name="rule"):
        """View a rule's sample codes as elementwise three-valued truth."""
        from ._truth import TruthArray

        return TruthArray._wrap(self.truth[name])

    def verdict_counts(self):
        if self.overall_verdict.dtype != object:
            return count_codes(self.overall_verdict)
        counts = self.overall_verdict.tolist()
        return {
            k: counts.count(v)
            for k, v in zip(
                ("pass", "fail", "unknown"), (True, False, None), strict=True
            )
        }

    def to_host(self, *, include_traces=True):
        """Decode integer IDs and three-valued codes explicitly for host adapters."""
        if self.overall_verdict.dtype == object:
            if include_traces:
                return self
            return replace(self, values={}, values_lo={}, values_hi={}, truth={})
        labels = np.array([False, True, None], dtype=object)
        names = np.array((*self.rule_names, None), dtype=object)
        data = {}
        for f in fields(self):
            key = f.name
            x = getattr(self, key)
            if key == "rule_causes":
                data[key] = {
                    name: protocol.causes(data["verdicts"][name])
                    for name, protocol in x.items()
                }
            elif not include_traces and key in {
                "values",
                "values_lo",
                "values_hi",
                "truth",
            }:
                data[key] = {}
            elif isinstance(x, dict):
                data[key] = {rule: to_host(v) for rule, v in x.items()}
            else:
                data[key] = to_host(x)
        data["overall_verdict"] = labels[data["overall_verdict"]]
        data["verdicts"] = {k: labels[v] for k, v in data["verdicts"].items()}
        for key in ("first_violated_rule", "overall_worst_rule"):
            data[key] = names[data[key]]
        return TemporalBatchResult(**data)


def _time(a, t, index):
    if not len(t):
        return a.full(index.shape, nan)
    return a.where(index >= 0, t[a.clip(index, 0, len(t) - 1)], nan)


def summarize(a, names, times, active, valid, reductions, evaluate, smooth):
    """Order violations by tick then rule. Order minima by value, tick, rule.

    ``valid`` is a flag on the device for times that the host does not know, or None.
    With invalid times, each value is unknown.
    """
    from ._interval import Signal, as_margin, widen

    xp = a.xp
    b, n = active.shape
    missing = a.full((b,), -1, a.index)
    high = a.full((b,), inf)
    out = TemporalBatchResult(
        names,
        missing,
        a.full((b,), nan),
        missing,
        None,
        high,
        missing,
        missing,
        high,
        high,
        a.full((b,), 0, a.index),
    )
    has = xp.any(active, axis=1)
    out.backend = f"torch:{a.device}" if a.torch else a.name
    passed = a.full((b,), bool(names), a.boolean)
    failed = a.full((b,), False, a.boolean)
    last = (
        n - 1 - a.arg(a.flip(active)) if n and "final" in reductions.values() else None
    )
    for idx, name in enumerate(names):
        x = evaluate(name)
        if not isinstance(x, Signal):
            if reductions[name] != "all":
                raise ValueError("a stage protocol must cover the whole trace")
            # The fused kernel emits a lane summary. Never manufacture a
            # per-tick trace or assign the worst margin to the first violation.
            r = x.result
            out.rule_causes[name] = x
            sure = has if valid is None else has & valid
            lo, hi = a.where(sure, r.margin_lo, -inf), a.where(sure, r.margin_hi, inf)
            worst, observed = missing, high
            yes, no = sure & (r.verdict == 1), sure & (r.verdict == 0)
            first = a.where(sure, r.first_violation_tick, -1)
            out.unknown_count[name] = a.where(sure, r.unknown_count, n)
        else:
            # A number is a margin, so zero passes.
            x = widen(a, as_margin(a, x), None if valid is None else ~valid)
            holds, fails = x.lo >= 0, x.hi < 0
            known = active & (holds | fails)
            values = a.where(holds, x.lo, a.where(fails, x.hi, nan))
            out.values_lo[name], out.values_hi[name] = x.lo, x.hi
            out.truth[name] = a.codes(holds, fails)
            out.values[name] = values
            out.unknown_count[name] = a.sum(active & ~known)
            if smooth is not None:
                softened = as_margin(a, smooth(name))
                v = a.where(holds, softened.lo, softened.hi)
                out.values[name] = a.where(
                    xp.isfinite(v) & xp.isfinite(values), v, values
                )
        if not n:
            lo = hi = observed = high
            worst = first = missing
            yes = no = has
        elif isinstance(x, Signal):
            if reductions[name] == "final":
                lo = a.where(has, a.pick(x.lo, last), inf)
                hi = a.where(has, a.pick(x.hi, last), inf)
                yes = has & a.pick(holds, last)
                no = has & a.pick(fails, last)
                first = a.where(no, last, -1)
            else:
                lo = xp.amin(a.where(active, x.lo, inf), axis=1)
                hi = xp.amin(a.where(active, x.hi, inf), axis=1)
                yes = has & xp.all(~active | holds, axis=1)
                bad = active & fails
                no = xp.any(bad, axis=1)
                first = a.where(no, a.arg(bad), -1)
            observed = xp.amin(a.where(known, values, inf), axis=1)
            take = known & (values == observed[:, None])
            worst = a.where(xp.any(known, axis=1), a.arg(take), -1)
        passed = passed & yes
        failed = failed | no
        out.verdicts[name] = a.codes(yes, no)
        out.margin_lo[name], out.margin_hi[name] = lo, hi
        out.overall_margin_lo = xp.minimum(out.overall_margin_lo, lo)
        out.overall_margin_hi = xp.minimum(out.overall_margin_hi, hi)
        out.overall_unknown_count = out.overall_unknown_count + out.unknown_count[name]
        out.observed_margin[name], out.worst_margin_tick[name] = observed, worst
        earlier = (out.overall_worst_tick < 0) | (worst < out.overall_worst_tick)
        better = (observed < out.overall_observed_margin) | (
            (observed == out.overall_observed_margin) & earlier
        )
        update = (worst >= 0) & better
        out.overall_worst_tick = a.where(update, worst, out.overall_worst_tick)
        out.overall_worst_rule = a.where(update, idx, out.overall_worst_rule)
        out.overall_observed_margin = xp.minimum(observed, out.overall_observed_margin)
        out.rule_first_violation_tick[name] = first
        out.rule_first_violation_time[name] = _time(a, times, first)
        take = no & (
            (out.first_violation_tick < 0) | (first < out.first_violation_tick)
        )
        out.first_violation_tick = a.where(take, first, out.first_violation_tick)
        out.first_violated_rule = a.where(take, idx, out.first_violated_rule)
    out.first_violation_time = _time(a, times, out.first_violation_tick)
    out.overall_verdict = a.codes(passed, failed)
    return out.to_host() if a.name == "numpy" else out
