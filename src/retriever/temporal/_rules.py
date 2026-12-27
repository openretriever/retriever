# SPDX-License-Identifier: Apache-2.0
"""Rules that read the samples so far, so they run live and in a batch."""

from __future__ import annotations

from typing import Any, Optional

from retriever.flow import _behavior_values as _bv
from retriever.flow.types import _START, Behavior, _flag, _record, always


def implies(antecedent: Behavior, consequent: Behavior) -> Behavior:
    """``~antecedent | consequent`` for two flags. The same as ``antecedent >> consequent``."""
    return Behavior._lift_value(antecedent) >> consequent


def eventually(
    expr: Behavior, within: Optional[float] = None, eps: float = 0.0
) -> Behavior:
    """True if ``expr`` held at one or more samples so far (missing before the first).

    A true observation latches success. A missing observation leaves the
    verdict unknown until a true one decides it. ``within`` and ``eps`` have
    the same meaning as in :func:`always`. The operand must be a flag.
    """
    flag = _flag("eventually", expr)
    if within is None:
        seen = flag.latch() | (flag.is_missing().latch() & Behavior.constant(None))
        return _record(seen, "eventually", flag)
    rule = flag.window_max(within, eps)
    return _record(rule, "eventually", flag, within=float(within), eps=float(eps))


def once_within(expr: Behavior, within: float, eps: float = 0.0) -> Behavior:
    """``eventually(expr, within)``: ``expr`` held at least once in ``[t - within + eps, t]``."""
    return eventually(_flag("once_within", expr), within=within, eps=eps)


def since(p: Behavior, q: Behavior) -> Behavior:
    """``q`` held at one sample so far, and ``p`` at every later one.

    Both operands are flags. The result is the three-valued scan
    ``q | (p & since.prev(False))`` with constant memory.
    """
    p, q = _flag("since", p), _flag("since", q)

    def step(acc: Any, t: float, dt: float, value: Any) -> Any:
        return _bv.or3(value[1], _bv.and3(value[0], False if acc is _START else acc))

    return Behavior._pointwise("pair", lambda *pair: pair, (p, q))._scheduled_fold(
        "since",
        lambda: _START,
        step,
        lambda a: None if a is _START else a,
        (p, q),
        {},
        _bv.named_dtype("bool"),
        _bv.broadcast_shape(p.shape, q.shape),
    )


def sustained_until(
    guard: Behavior,
    goal: Behavior,
    within: Optional[float] = None,
    eps: float = 0.0,
) -> Behavior:
    """``goal`` held at one sample so far, and ``guard`` at every earlier one.

    Both operands are flags. With ``within``, the goal must be reached in
    ``[t - within + eps, t]``. The guard counts from the first sample.
    """
    guard, goal = _flag("sustained_until", guard), _flag("sustained_until", goal)
    return eventually(always(guard).prev(True) & goal, within, eps)


def in_order(*stages: Behavior) -> Behavior:
    """The stages held one after another so far, at most one stage per sample.

    Each stage is a flag. Unlike :func:`sequence`, a missing observation leaves
    the verdict unknown, also under negation.
    """
    if not stages:
        raise ValueError("in_order requires at least one stage")
    first, *others = (_flag("in_order", stage) for stage in stages)
    complete = eventually(first)
    for stage in others:
        complete = eventually(complete.prev(False) & stage)
    return complete
