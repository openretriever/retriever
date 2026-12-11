"""Adapt a per-step stream program to the Flow contract."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from retriever.flow.base import Flow
from retriever.flow.io import io

if TYPE_CHECKING:
    from retriever.rt.step import StepProgram


__all__ = ["StepFlow", "StepInput", "StepOutput"]


@io
class StepInput:
    """One tick for :class:`StepFlow`: the time and one column per input name."""

    t: float
    columns: dict


@io
@dataclass
class StepOutput:
    """The outputs of one tick of :class:`StepFlow`."""

    t: float
    values: Any


class StepFlow(Flow[StepInput, StepOutput]):
    """A step program as a Flow. Reset initializes the state, and step admits one tick.

    To handle a refused row outside the Flow, call ``program.refuse`` and retain its returned
    state for the next admitted step.
    """

    def __init__(self, program: StepProgram):
        self.program = program
        self.state = program.init()

    def reset(self) -> None:
        self.state = self.program.init()

    def step(self, input: StepInput) -> StepOutput:
        if self.program._uses_schema:
            raise ValueError("StepFlow: for a live schema Binding, compile with schedule='tick'")
        self.state, values = self.program.step(self.state, input.t, input.columns or {})
        return StepOutput(t=input.t, values=values)
