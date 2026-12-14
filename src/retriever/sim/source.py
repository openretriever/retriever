"""Committed observations and deferred effects for live simulator adapters."""

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Generic, Protocol, TypeVar

V_co = TypeVar("V_co", covariant=True)
R = TypeVar("R")
E = TypeVar("E")


@dataclass(frozen=True)
class SimSample(Generic[V_co]):
    """One committed snapshot in the adapter's tick domain, with time in seconds.

    The mapping is copied. The source supplies immutable values or read-only
    views that remain valid for the lifetime of the sample.
    """

    epoch: int
    tick: int
    time: float
    values: Mapping[str, V_co]

    def __post_init__(self) -> None:
        object.__setattr__(self, "values", MappingProxyType(dict(self.values)))


class SimSource(Protocol[V_co]):
    """Read access to committed simulator state."""

    def sample(self) -> SimSample[V_co]:
        """Return the current snapshot without advancing the simulator."""
        ...


@dataclass(frozen=True)
class ResetPatch(Generic[R]):
    """Proposed reset values. The caller supplies immutable payloads."""

    values: Mapping[str, R]

    def __post_init__(self) -> None:
        object.__setattr__(self, "values", MappingProxyType(dict(self.values)))


@dataclass(frozen=True)
class SimEffects(Generic[E]):
    """Ordered write requests targeting a boundary in the observation's epoch.

    The batch preserves the observation time independently of its requested
    application tick. Callers supply immutable payloads. The adapter owns
    admission and application.
    """

    epoch: int
    observed_tick: int
    observed_time: float
    apply_tick: int
    writes: tuple[tuple[str, E], ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "writes", tuple((name, value) for name, value in self.writes))


class SimAdapter(SimSource[V_co], Protocol[V_co, E]):
    """A simulator that advances one adapter interval per call."""

    def advance(self) -> None:
        """Advance the simulator, which may run multiple internal substeps."""
        ...

    def apply(self, effects: SimEffects[E]) -> None:
        """Apply the effects for the interval about to advance."""
        ...
