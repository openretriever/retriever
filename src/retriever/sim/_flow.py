"""Run a simulator adapter as a Flow."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable
from typing import Generic, TypeVar

from retriever.flow.base import Flow
from retriever.flow.step_flow import StepInput, StepOutput
from retriever.rt.step import IOView, StepInputError, StepProgram
from retriever.rt.stepper import _current_logical_step_time
from retriever.sim.source import SimAdapter, SimEffects, SimSample

V = TypeVar("V")
E = TypeVar("E")


class SimFlow(Flow[StepOutput | None, StepInput], Generic[V, E]):
    """Sample on the first tick, then apply effects, advance and sample.

    On later ticks, ``act(previous_sample, command)`` receives the held
    StepOutput or None. Logical steps check that the adapter and scheduler
    advanced by the same interval. Wall-clock steps use the sample clock.
    """

    def __init__(self, adapter: SimAdapter[V, E],
                 act: Callable[[SimSample[V], StepOutput | None], SimEffects[E] | None] | None = None, *,
                 optional: Iterable[str] = ()):
        self._adapter = adapter
        self._act = act
        self._optional = tuple(dict.fromkeys(optional))
        self._required: tuple[str, ...] = ()
        self._last_sample: SimSample[V] | None = None
        self._last_scheduler_time: float | None = None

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
        self._last_scheduler_time = None

    def step(self, cmd: StepOutput | None) -> StepInput:
        last = self._last_sample
        scheduler_time = _current_logical_step_time()
        effects = None
        if last is not None:
            if self._act is not None:
                if isinstance(cmd, IOView):
                    cmd = cmd.StepOutput
                if cmd is not None and cmd.t is None and cmd.values is None:
                    cmd = None
                effects = self._act(last, cmd)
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
        elif scheduler_time is not None and self._last_scheduler_time is not None:
            sample_interval = sample.time - last.time
            scheduler_interval = scheduler_time - self._last_scheduler_time
            # Either clock may use epoch timestamps, so allow subtraction
            # error at the scale of the original readings.
            sample_ulp = math.ulp(max(abs(last.time), abs(sample.time)))
            scheduler_ulp = math.ulp(max(abs(self._last_scheduler_time), abs(scheduler_time)))
            abs_tol = 1e-12 + 8 * max(sample_ulp, scheduler_ulp)
            if not math.isclose(sample_interval, scheduler_interval, rel_tol=1e-9, abs_tol=abs_tol):
                raise ValueError(
                    f"SimFlow: sample interval {sample_interval!r} s differs from "
                    f"scheduler interval {scheduler_interval!r} s at tick {sample.tick}")
        self._last_sample = sample
        self._last_scheduler_time = scheduler_time
        # A plain dict: the sample's read-only mapping cannot be pickled, deep-copied or recorded.
        columns = dict(sample.values)
        for name in self._optional:
            columns.setdefault(name, None)
        output = StepInput(t=sample.time, columns=columns)
        # The sink reads a per-tick snapshot, including when results are written after the run.
        output._sim_epoch = sample.epoch
        output._sim_writes = effects.writes if effects is not None else ()
        return output
