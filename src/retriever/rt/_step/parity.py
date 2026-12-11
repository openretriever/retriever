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
    first_mismatch: Mapping[str, tuple[float, Any, Any]]
    reason: str | None
    refused: Literal["compile", "step", "ticks"] | None = None


def step_parity(outputs: Mapping[str, Behavior[Any]], times: Iterable[float], /, *,
                equal: Callable[[Any, Any], bool], inputs: Mapping[str, Behavior[Any]] | None = None,
                schedule: Literal["own", "tick"] = "own",
                backend: Literal["numpy", "torch"] = "numpy", device: str | TorchDevice | None = None) -> StepParity:
    """Compare a compiled program with eager samples on finite, nondecreasing ticks.

    Repeated times are compared once, as in ``replay()``. Counts describe
    completed comparisons, even when a subsequent tick is refused. Each
    first mismatch stores ``(t, actual, expected)``. Invalid compiler options
    and comparison exceptions propagate. An empty comparison has status
    ``incomplete`` with ``refused=None``. With
    ``backend="torch"``, ``equal`` receives the compiled sample as a
    :class:`~retriever.rt.step.Masked` tensor pair.
    """
    ticks = compared = 0
    mismatches: dict[str, int] = {}
    first: dict[str, tuple[float, Any, Any]] = {}
    reason = None
    refused: Literal["step", "ticks"] | None = None
    if not outputs:
        return StepParity("incomplete", ticks, compared, mismatches, first, "no outputs to compare")
    try:
        program = step_program(outputs, inputs=inputs, schedule=schedule, backend=backend, device=device)
    except StepCompileError as exc:
        return StepParity("incomplete", ticks, compared, mismatches, first, f"StepCompileError: {exc}", "compile")
    state = program.init()
    previous = -math.inf
    for time in times:
        try:
            t = float(time)
        except (TypeError, ValueError, OverflowError):
            reason = "step parity requires finite, nondecreasing ticks"
            refused = "ticks"
            break
        if not math.isfinite(t) or t < previous:
            reason = f"step parity requires finite, nondecreasing ticks (got {t!r} after {previous!r})"
            refused = "ticks"
            break
        if t == previous:
            continue
        columns = program.read_inputs(t)
        try:
            state, actual = program.step(state, t, columns)
        except ValueError as exc:
            reason = str(exc)
            refused = "step"
            break
        _, expected = next(evaluate(outputs, (t,)))
        for name, sample in expected.items():
            compared += 1
            if not equal(actual[name], sample):
                mismatches[name] = mismatches.get(name, 0) + 1
                first.setdefault(name, (t, actual[name], sample))
        ticks += 1
        previous = t
    if reason is not None or not compared:
        return StepParity("incomplete", ticks, compared, mismatches, first, reason or "no ticks to compare", refused)
    return StepParity("mismatch" if mismatches else "match", ticks, compared, mismatches, first, None)
