"""Sample and inspect named Behavior expressions."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from typing import Any, NamedTuple

from retriever.flow._behavior_values import EventTimes, FixedTimes, SampleTimes
from retriever.flow._stream_walk import stream_children, walk_streams
from retriever.flow.types import Behavior, Stream

__all__ = ["StreamEdge", "StreamGraph", "StreamNode", "evaluate", "graph"]


class StreamNode(NamedTuple):
    id: int
    op: str
    dtype: str | None
    shape: tuple[int, ...] | None
    source: str | None
    opaque: bool


class StreamEdge(NamedTuple):
    operand_id: int
    consumer_id: int
    slot: int | str


class StreamGraph(NamedTuple):
    roots: Mapping[str, int]
    nodes: tuple[StreamNode, ...]
    edges: tuple[StreamEdge, ...]


def evaluate(outputs: Mapping[str, Behavior[Any]], times: Iterable[float], /) -> Iterator[tuple[float, dict[str, Any]]]:
    """Sample each Behavior in mapping order at the caller's times, in their supplied order."""
    items = tuple(outputs.items())
    for t in times:
        yield t, {name: behavior.at(t) for name, behavior in items}


def graph(outputs: Mapping[str, Stream[Any]], /) -> StreamGraph:
    """Export recorded stream dependencies in first-visit order, with integer IDs local to this graph.

    Slots are operand indices or parameter names. Opaque nodes include
    streams without a recorded expression and operations with host functions
    or schedules whose dependencies are only partially known.
    """
    streams = tuple(walk_streams(outputs.values()))
    ids = {id(stream): i for i, stream in enumerate(streams)}
    nodes = []
    edges = []
    for i, stream in enumerate(streams):
        expr = getattr(stream, "expr", None)
        dtype = getattr(stream, "dtype", None)
        shape = getattr(stream, "shape", None)
        params = {} if expr is None else expr.params
        source = params.get("source")
        schedule = getattr(stream, "schedule", None)
        host_schedule = callable(schedule) and not isinstance(schedule, (EventTimes, FixedTimes, SampleTimes))
        nodes.append(StreamNode(i, expr.op if expr is not None else "opaque",
                                None if dtype is None else str(dtype), shape,
                                source if isinstance(source, str) else None,
                                expr is None or callable(params.get("fn")) or host_schedule))
        edges.extend(StreamEdge(ids[id(child)], i, slot) for slot, child in stream_children(stream))
    return StreamGraph({name: ids[id(stream)] for name, stream in outputs.items()}, tuple(nodes), tuple(edges))
