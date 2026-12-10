"""Compare per-step execution with eager Behavior sampling."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping
from typing import TYPE_CHECKING, Any, Literal, NamedTuple

from retriever.flow.evaluation import evaluate
from retriever.flow.types import Behavior
from retriever.rt._step._types import StepCompileError
from retriever.rt._step.program import step_program

if TYPE_CHECKING:
    from torch import device as TorchDevice


class StepParity(NamedTuple):
    status: Literal["match", "mismatch", "incomplete"]
    ticks: int
    compared: int
    mismatches: Mapping[str, int]
    first_mismatch: Mapping[str, float]
    reason: str | None


def step_parity(outputs: Mapping[str, Behavior[Any]], times: Iterable[float], /, *,
                equal: Callable[[Any, Any], bool], inputs: Mapping[str, Behavior[Any]] | None = None,
                schedule: Literal["own", "tick"] = "own",
                backend: Literal["numpy", "torch"] = "numpy", device: str | TorchDevice | None = None) -> StepParity:
    """Compare a compiled program with eager samples on finite, strictly increasing ticks.

    Counts describe completed comparisons, even when a subsequent tick is
    refused. Comparison exceptions propagate from the caller's equality
    function. An empty comparison has status ``incomplete``. With
    ``backend="torch"``, ``equal`` receives the compiled sample as a
    :class:`~retriever.rt.step.Masked` tensor pair.
    """
    ticks = compared = 0
    mismatches: dict[str, int] = {}
    first: dict[str, float] = {}
    reason = None
    if not outputs:
        return StepParity("incomplete", ticks, compared, mismatches, first, "no outputs to compare")
    try:
        program = step_program(outputs, inputs=inputs, schedule=schedule, backend=backend, device=device)
    except (StepCompileError, ValueError) as exc:
        return StepParity("incomplete", ticks, compared, mismatches, first, f"{type(exc).__name__}: {exc}")
    state = program.init()
    previous = -math.inf
    for time in times:
        try:
            t = float(time)
        except (TypeError, ValueError, OverflowError):
            reason = "step parity requires finite, strictly increasing ticks"
            break
        if not math.isfinite(t) or t <= previous:
            reason = f"step parity requires finite, strictly increasing ticks (got {t!r} after {previous!r})"
            break
        columns = program.read_inputs(t)
        try:
            state, actual = program.step(state, t, columns)
        except ValueError as exc:
            reason = str(exc)
            break
        _, expected = next(evaluate(outputs, (t,)))
        for name, sample in expected.items():
            compared += 1
            if not equal(actual[name], sample):
                mismatches[name] = mismatches.get(name, 0) + 1
                first.setdefault(name, t)
        ticks += 1
        previous = t
    if reason is not None or not compared:
        return StepParity("incomplete", ticks, compared, mismatches, first, reason or "no ticks to compare")
    return StepParity("mismatch" if mismatches else "match", ticks, compared, mismatches, first, None)
