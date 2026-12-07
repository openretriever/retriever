"""
Buffer engine for per-port event buffering + sampling.

Tier B.3 goal: keep the user-facing authoring API in Python, while allowing the
runtime hot-path (buffering + adapter sampling) to be swapped for a faster
implementation (eventually Rust, e.g. via a native extension).

Today we provide:
  - PythonBufferEngine: reference implementation backed by a timestamp-sorted list

Future:
  - NativeBufferEngine: drop-in implementation (Rust) with identical semantics
"""

from __future__ import annotations

from bisect import insort_right
from dataclasses import dataclass
import math
from operator import itemgetter
from typing import Any, Generic, Literal, Optional, TypeVar

from retriever.flow.adapter import Adapter, Latest
from retriever.flow.types import TimedBuffer

T = TypeVar("T")

_EVENT_TIMESTAMP = itemgetter(0)

BufferEngineKind = Literal["python", "native"]


class BufferEngine(Generic[T]):
    """Per-port event buffer + adapter sampling."""

    def push(self, timestamp: float, value: T) -> None:  # pragma: no cover
        raise NotImplementedError

    def empty(self) -> bool:  # pragma: no cover
        raise NotImplementedError

    def clear(self) -> None:  # pragma: no cover
        raise NotImplementedError

    def events(self) -> TimedBuffer[T]:  # pragma: no cover
        raise NotImplementedError

    def sample(self, adapter: Adapter[T], *, now: Optional[float] = None) -> Any:  # pragma: no cover
        raise NotImplementedError


@dataclass
class PythonBufferEngine(BufferEngine[T]):
    """
    Reference buffer engine implementation.

    Stores a bounded, timestamp-sorted `(timestamp, value)` list and samples it
    using built-in adapters. This keeps semantics in one place and gives us a
    clean seam to swap in a Rust implementation later.
    """

    buffer_size: int

    def __post_init__(self) -> None:
        if self.buffer_size < 1:
            raise ValueError(f"buffer_size must be >= 1 (got {self.buffer_size})")
        self._buffer: list[tuple[float, T]] = []

    def push(self, timestamp: float, value: T) -> None:
        self.push_event((timestamp, value))

    def push_event(self, event: tuple[float, T]) -> tuple[float, T] | None:
        """Insert an event and return the exact tuple evicted, if any."""
        timestamp = event[0]
        if not math.isfinite(timestamp):
            raise ValueError(f"timestamp must be finite (got {timestamp!r})")
        # Sorted insert keeps buffer semantics timestamp-based even when transports
        # drain fan-in queues in a different append order. `insort_right` places an
        # equal timestamp after existing ones, so ties preserve arrival order.
        insort_right(self._buffer, event, key=_EVENT_TIMESTAMP)
        if len(self._buffer) > self.buffer_size:
            # Evict the oldest timestamp (front) — a late-arriving old event can
            # never evict a newer one.
            return self._buffer.pop(0)
        return None

    def empty(self) -> bool:
        return len(self._buffer) == 0

    def clear(self) -> None:
        self._buffer.clear()

    def events(self) -> TimedBuffer[T]:
        return TimedBuffer(self._buffer)

    def latest_event(self, *, now: Optional[float] = None) -> tuple[float, T] | None:
        """Return the newest visible event, with insertion order breaking ties."""
        if now is not None and not math.isfinite(now):
            raise ValueError(f"now must be finite (got {now!r})")
        for event in reversed(self._buffer):
            if now is None or event[0] <= now:
                return event
        return None

    def sample(self, adapter: Adapter[T], *, now: Optional[float] = None) -> Any:
        if now is not None and not math.isfinite(now):
            raise ValueError(f"now must be finite (got {now!r})")
        if not self._buffer:
            raise IndexError("cannot sample empty buffer")

        # Fast-path common adapters where performance is critical and logic is trivial.
        if isinstance(adapter, Latest):
            event = self.latest_event(now=now)
            if event is not None:
                return event[1]
            raise IndexError("cannot sample Latest() from buffer before first event")

        # For complex adapters (Window, Events, Hold, Custom), delegate to the Adapter implementation.
        # This ensures the Adapter class (and EventStream/TimedBuffer definitions) is the single source of truth.
        # Note: This involves converting deque -> TimedBuffer (list copy), which is O(N).
        return adapter.sample(TimedBuffer(self._buffer), now=now)


def create_buffer_engine(kind: BufferEngineKind, *, buffer_size: int) -> BufferEngine[Any]:
    """
    Create a buffer engine instance.

    Args:
        kind: "python" (default) or "native"
        buffer_size: retention depth for the per-port event buffer
    """
    if kind == "python":
        return PythonBufferEngine(buffer_size=buffer_size)

    if kind == "native":
        # Future: load a Rust-native engine (e.g., `retriever_native` pyo3 extension).
        raise ImportError(
            "Native buffer engine not implemented in this repo yet. "
            "Use buffer_engine='python' for now."
        )

    raise ValueError(f"Unknown buffer engine kind: {kind!r}")

