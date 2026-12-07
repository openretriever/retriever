"""Walk the recorded dependencies of streams without sampling them."""

from collections.abc import Iterable, Iterator
from typing import Any

from retriever.flow._behavior_values import EventTimes
from retriever.flow.types import Stream


def stream_children(stream: Any, *, include_metadata_clock: bool = True) -> Iterator[tuple[int | str, Stream[Any]]]:
    expr = getattr(stream, "expr", None)
    value_clock = expr.params.get("value_clock") if expr is not None else None
    if expr is not None:
        for slot, value in enumerate(expr.operands):
            if isinstance(value, Stream):
                yield slot, value
        for slot, value in expr.params.items():
            if isinstance(value, Stream):
                yield slot, value
    # Operators that consume an event clock record it separately from the
    # output schedule, which may be inherited or replaced with on().
    if isinstance(value_clock, EventTimes):
        yield "schedule", value_clock.stream
    schedule = getattr(stream, "schedule", None) if include_metadata_clock else None
    if isinstance(schedule, EventTimes) and not (
        isinstance(value_clock, EventTimes) and value_clock.stream is schedule.stream
    ):
        yield "schedule", schedule.stream


def walk_streams(roots: Iterable[Any], *, include_metadata_clock: bool = True) -> Iterator[Any]:
    seen: set[int] = set()
    todo = list(reversed(tuple(roots)))
    while todo:
        stream = todo.pop()
        key = id(stream)
        if key in seen:
            continue
        seen.add(key)
        yield stream
        children = stream_children(stream, include_metadata_clock=include_metadata_clock)
        todo.extend(child for _, child in reversed(tuple(children)))
