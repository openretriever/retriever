"""Sample, inspect, and compare named Behavior expressions."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Iterator, Mapping
from typing import TYPE_CHECKING, Any, Literal, NamedTuple

from retriever.flow._behavior_values import EventTimes, FixedTimes, SampleTimes
from retriever.flow._stream_walk import stream_children, walk_streams
from retriever.flow.types import Behavior, Stream

if TYPE_CHECKING:
    from torch import device as TorchDevice

__all__ = ["StepParity", "StreamEdge", "StreamGraph", "StreamNode", "evaluate", "graph", "step_parity"]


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


class StepParity(NamedTuple):
    status: Literal["match", "mismatch", "incomplete"]
    ticks: int
    compared: int
    mismatches: Mapping[str, int]
    first_mismatch: Mapping[str, float]
    reason: str | None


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


def step_parity(outputs: Mapping[str, Behavior[Any]], times: Iterable[float], /, *,
                equal: Callable[[Any, Any], bool], inputs: Mapping[str, Behavior[Any]] | None = None,
                schedule: Literal["own", "tick"] = "own",
                backend: Literal["numpy", "torch"] = "numpy", device: str | TorchDevice | None = None) -> StepParity:
    """Compare a compiled program with eager samples on finite, strictly increasing ticks.

    Counts describe completed comparisons, even when a subsequent tick is
    refused. Comparison exceptions propagate from the caller's equality
    function. An empty comparison has status ``incomplete``. With
    ``backend="torch"``, ``equal`` receives the compiled sample as a
    :class:`~retriever.rt.step.Masked` tensor pair.
    """
    from retriever.rt._step.program import StepCompileError, step_program

    ticks = compared = 0
    mismatches: dict[str, int] = {}
    first: dict[str, float] = {}
    reason = None
    if not outputs:
        return StepParity("incomplete", ticks, compared, mismatches, first, "no outputs to compare")
    try:
        program = step_program(outputs, inputs=inputs, schedule=schedule, backend=backend, device=device)
    except (StepCompileError, ValueError) as exc:
        return StepParity("incomplete", ticks, compared, mismatches, first, f"{type(exc).__name__}: {exc}")
    state = program.init()
    previous = -math.inf
    for time in times:
        try:
            t = float(time)
        except (TypeError, ValueError, OverflowError):
            reason = "step parity requires finite, strictly increasing ticks"
            break
        if not math.isfinite(t) or t <= previous:
            reason = f"step parity requires finite, strictly increasing ticks (got {t!r} after {previous!r})"
            break
        columns = program.read_inputs(t)
        try:
            state, actual = program.step(state, t, columns)
        except ValueError as exc:
            reason = str(exc)
            break
        _, expected = next(evaluate(outputs, (t,)))
        for name, sample in expected.items():
            compared += 1
            if not equal(actual[name], sample):
                mismatches[name] = mismatches.get(name, 0) + 1
                first.setdefault(name, t)
        ticks += 1
        previous = t
    if reason is not None or not compared:
        return StepParity("incomplete", ticks, compared, mismatches, first, reason or "no ticks to compare")
    return StepParity("mismatch" if mismatches else "match", ticks, compared, mismatches, first, None)
