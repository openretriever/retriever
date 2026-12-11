"""Run a simulator adapter as a Flow."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable
from typing import Any, Generic, TypeVar

from retriever.flow.base import Flow
from retriever.flow.step_flow import StepInput, StepOutput
from retriever.rt.step import StepInputError, StepProgram
from retriever.sim.source import SimAdapter, SimEffects, SimSample

V = TypeVar("V")
E = TypeVar("E")


class SimFlow(Flow[StepOutput | None, StepInput], Generic[V, E]):
    """Sample on the first tick, then apply the previous command, advance and sample."""

    def __init__(self, adapter: SimAdapter[V, E],
                 act: Callable[[SimSample[V], Any], SimEffects[E] | None] | None = None, *,
                 optional: Iterable[str] = ()):
        self._adapter = adapter
        self._act = act
        self._optional = tuple(dict.fromkeys(optional))
        self._required: tuple[str, ...] = ()
        self._last_sample: SimSample[V] | None = None

    def check_inputs(self, *programs: StepProgram) -> None:
        """Check these programs' required paths on the first sample of each run."""
        required = dict.fromkeys(self._required)
        for program in programs:
            required.update((name, None) for name in program._required_inputs if name not in self._optional)
        if self._last_sample is not None:
            self._check_sample(self._last_sample, tuple(required))
        self._required = tuple(required)

    @staticmethod
    def _check_sample(sample: SimSample[V], required: tuple[str, ...]) -> None:
        missing = tuple(name for name in required if name not in sample.values)
        if missing:
            raise StepInputError(missing, t=sample.time)

    def reset(self) -> None:
        """Clear this Flow's clock state. The caller resets the simulator."""
        self._last_sample = None

    def step(self, cmd: StepOutput | None) -> StepInput:
        last = self._last_sample
        effects = None
        if last is not None:
            if self._act is not None and cmd is not None and (cmd.t is not None or cmd.values is not None):
                effects = self._act(last, cmd.values)
                if effects is not None:
                    self._adapter.apply(effects)
            self._adapter.advance()
        sample = self._adapter.sample()
        if last is not None and sample.epoch != last.epoch:
            raise ValueError(f"SimFlow: tick {sample.tick} changed epoch from {last.epoch} to {sample.epoch}")
        if not math.isfinite(sample.time) or (last is not None and sample.time <= last.time):
            raise ValueError(f"SimFlow: tick {sample.tick} must have a finite and strictly increasing time")
        if last is None:
            self._check_sample(sample, self._required)
        self._last_sample = sample
        columns = dict(sample.values)
        for name in self._optional:
            columns.setdefault(name, None)
        output = StepInput(t=sample.time, columns=columns)
        # The sink reads a per-tick snapshot, including when results are written after the run.
        output._sim_epoch = sample.epoch
        output._sim_writes = effects.writes if effects is not None else ()
        return output
