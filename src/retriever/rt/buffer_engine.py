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

from bisect import bisect_right, insort_right
from dataclasses import dataclass
from itertools import islice
import math
from operator import itemgetter
from typing import Any, Generic, Iterable, Literal, Optional, TypeVar

from retriever.flow.adapter import (
    Adapter, Chunking, Exact, Hold, Latest, Linear, Prev, Window, _SortedTimedBuffer,
)
from retriever.flow.types import TimedBuffer

T = TypeVar("T")

_EVENT_TIMESTAMP = itemgetter(0)
_BISECT_ADAPTERS = {Chunking, Exact, Hold, Latest, Linear, Window}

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
        return self._insert(event, self.buffer_size)

    def _insert(self, event: tuple[float, T], limit: int) -> tuple[float, T] | None:
        timestamp = event[0]
        if not math.isfinite(timestamp):
            raise ValueError(f"timestamp must be finite (got {timestamp!r})")
        # Sorted insert keeps buffer semantics timestamp-based even when transports
        # drain fan-in queues in a different append order. `insort_right` places an
        # equal timestamp after existing ones, so ties preserve arrival order.
        insort_right(self._buffer, event, key=_EVENT_TIMESTAMP)
        if len(self._buffer) > limit:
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
        adapter_type = type(adapter)
        if not self._buffer and adapter_type is not Hold:
            raise IndexError("cannot sample empty buffer")

        # Fast-path common adapters where performance is critical and logic is trivial.
        if isinstance(adapter, Latest) and adapter.max_age is None:
            event = self.latest_event(now=now)
            if event is not None:
                return event[1]
            raise IndexError("cannot sample Latest() from buffer before first event")

        events: Iterable[tuple[float, T]] = self._buffer
        if now is not None and not isinstance(adapter, Prev):
            end = bisect_right(self._buffer, now, key=_EVENT_TIMESTAMP)
            # Hold needs to observe a rewind even when it has no visible sample.
            if end == 0 and adapter_type is not Hold:
                raise IndexError("no event at or before the consumer tick")
            events = islice(self._buffer, end)
        snapshot = _SortedTimedBuffer if adapter_type in _BISECT_ADAPTERS else TimedBuffer
        return adapter.sample(snapshot(events), now=now)


# How many records one input of a Synchronized node can run ahead of the others.
SYNCHRONIZED_HISTORY = 256


@dataclass
class SynchronizedBufferEngine(PythonBufferEngine[T]):
    """
    Buffer engine for one field of a Synchronized clock.

    A record waits here until the other fields have its timestamp, so the edge
    policy cannot drop it first. An adapter still reads what its own
    `buffer_size` would hold at the matched time. Records that no later match
    can read are released.
    """

    def push_event(self, event: tuple[float, T]) -> tuple[float, T] | None:
        # Up to buffer_size matches can wait, and an adapter can still read
        # buffer_size records up to the oldest of them.
        return self._insert(event, 2 * self.buffer_size + SYNCHRONIZED_HISTORY)

    def sample(self, adapter: Adapter[T], *, now: Optional[float] = None) -> Any:
        if now is not None and not math.isfinite(now):
            raise ValueError(f"now must be finite (got {now!r})")
        end = len(self._buffer)
        if now is not None:
            end = bisect_right(self._buffer, now, key=_EVENT_TIMESTAMP)
        start = max(0, end - self.buffer_size)
        view: PythonBufferEngine[T] = PythonBufferEngine(self.buffer_size)
        view._buffer = self._buffer[start:end]
        if now is not None:
            # A read without a time names no match, so it releases nothing.
            del self._buffer[:start]
        return view.sample(adapter, now=now)


def visible_for(
    adapter: Adapter[T], events: Iterable[tuple[float, T]], now: Optional[float],
) -> TimedBuffer[T]:
    """Return the history visible to a runtime adapter at the consumer time."""
    if now is None or isinstance(adapter, Prev):
        return TimedBuffer(events)
    visible = TimedBuffer((ts, value) for ts, value in events if ts <= now)
    if not visible:
        raise IndexError("no event at or before the consumer tick")
    return visible


def create_buffer_engine(
    kind: BufferEngineKind, *, buffer_size: int, synchronized: bool = False,
) -> BufferEngine[Any]:
    """
    Create a buffer engine instance.

    Args:
        kind: "python" (default) or "native"
        buffer_size: retention depth for the per-port event buffer
        synchronized: a Synchronized clock waits for this port
    """
    if kind == "python":
        if synchronized:
            return SynchronizedBufferEngine(buffer_size=buffer_size)
        return PythonBufferEngine(buffer_size=buffer_size)

    if kind == "native":
        # Future: load a Rust-native engine (e.g., `retriever_native` pyo3 extension).
        raise ImportError(
            "Native buffer engine not implemented in this repo yet. "
            "Use buffer_engine='python' for now."
        )

    raise ValueError(f"Unknown buffer engine kind: {kind!r}")

