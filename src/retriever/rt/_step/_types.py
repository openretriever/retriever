"""Public value and state types for per-step stream programs."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Iterable, NamedTuple, Tuple

if TYPE_CHECKING:
    from torch import Tensor as TorchTensor


class Masked(NamedTuple):
    """A value as ``data`` plus ``known`` (bool, broadcast to ``data``); ``known == False`` is missing."""

    data: Any
    known: Any


class StepState(NamedTuple):
    """The last step time (NaN before the first) and slots for memory nodes and optional records."""

    t: float
    slots: Tuple[Any, ...]


class BatchState(NamedTuple):
    """State and row ordering from the previous call to :meth:`StepProgram.step_batch`.

    Treat the row IDs as immutable. Integer array and tensor inputs store a tensor snapshot.
    """

    step: StepState
    row_ids: tuple[int | str, ...] | TorchTensor


class FirstTicks(NamedTuple):
    """First false and unknown step times and the producing tick's known mask.

    Each tensor has shape ``[B]`` and follows the state's row IDs.
    Times are float64 step times ``t``, with NaN for "never". Non-boolean
    nodes have ``first_false=None``. ``known_now`` is False for a row
    whose node was unknown at the tick that produced the state.
    """

    first_false: TorchTensor | None
    first_unknown: TorchTensor
    known_now: TorchTensor


class StepCompileError(TypeError):
    """A node that ``step_program`` cannot compile. The message names the node and its path from an output."""


class StepInputError(KeyError, ValueError):
    """One or more required input names are absent from a row."""

    def __init__(self, missing: Iterable[str], *, t: float):
        self.missing = tuple(missing)
        names = ", ".join(map(repr, self.missing))
        detail = f"no column for input {names}" if len(self.missing) == 1 else f"no columns for inputs {names}"
        super().__init__(f"step_program: {detail} at t={t!r}")
