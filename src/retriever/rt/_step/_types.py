"""Public value and state types for per-step stream programs."""

from __future__ import annotations

from numbers import Integral
from typing import TYPE_CHECKING, Any, Iterable, Mapping, NamedTuple, Tuple

if TYPE_CHECKING:
    from numpy import ndarray
    from torch import Tensor as TorchTensor


class Masked(NamedTuple):
    """A value as ``data`` plus ``known`` (bool, broadcast to ``data``); ``known == False`` is missing."""

    data: Any
    known: Any


class StepState(NamedTuple):
    """The last admitted time (NaN before the first) and the program's internal state slots."""

    t: float
    slots: Tuple[Any, ...]


class BatchState(NamedTuple):
    """State and row ordering from the previous call to :meth:`StepProgram.step_batch`.

    Treat the row IDs as immutable. Torch stores a tensor snapshot for integer
    array and tensor inputs. NumPy stores a tuple snapshot of the IDs.
    """

    step: StepState
    row_ids: tuple[int | str, ...] | TorchTensor


class FirstTicks(NamedTuple):
    """First false and unknown step times and the producing tick's known mask.

    Each NumPy array or Torch tensor has shape ``[B]`` and follows the state's row IDs.
    Times are float64 step times ``t``, with NaN for "never". Non-boolean
    nodes have ``first_false=None``. ``known_now`` is False for a row
    whose node was unknown at the tick that produced the state.
    """

    first_false: ndarray | TorchTensor | None
    first_unknown: ndarray | TorchTensor
    known_now: ndarray | TorchTensor


class StepCompileError(TypeError):
    """A node that ``step_program`` cannot compile. The message names the node and its path from an output."""


class StepInputError(KeyError, ValueError):
    """One or more required input names are absent from a row."""

    def __init__(self, missing: Iterable[str], t: float):
        self.missing = tuple(missing)
        self._t = t
        message = f"step_program: missing inputs at t={t!r}"
        if self.missing:
            first, *rest = self.missing
            message = f"step_program: no column for input {first!r} at t={t!r}"
            if rest:
                message += "; also missing " + ", ".join(map(repr, rest))
        super().__init__(message)

    def __reduce__(self):
        return type(self), (self.missing, self._t), self.__dict__


class StepInputTypeError(TypeError):
    """Required input columns that failed strict admission, with one reason per column."""

    def __init__(self, invalid: Mapping[str, str], t: float):
        self.invalid = dict(invalid)
        self._t = t
        details = ", ".join(f"{name!r}: {reason}" for name, reason in self.invalid.items())
        super().__init__(f"step_program: invalid inputs at t={t!r}: {details}")

    def __reduce__(self):
        return type(self), (self.invalid, self._t), self.__dict__


def _row_id_tuple(row_ids: Any) -> tuple[int | str, ...]:
    if isinstance(row_ids, (str, bytes)):
        raise TypeError("step_batch: row IDs must be a sequence of integer or string values")
    ids: list[int | str] = []
    for row in row_ids:
        if isinstance(row, str):
            ids.append(str(row))
        elif isinstance(row, Integral) and not isinstance(row, bool):
            ids.append(int(row))
        else:
            raise TypeError("step_batch: each row ID must be an integer or string")
    return tuple(ids)
