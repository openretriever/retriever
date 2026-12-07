"""Walk the recorded dependencies of streams without sampling them."""

from collections.abc import Iterable, Iterator
from typing import Any

from retriever.flow._behavior_values import EventTimes
from retriever.flow.types import Stream


def stream_children(stream: Any) -> Iterator[tuple[int | str, Stream[Any]]]:
    expr = getattr(stream, "expr", None)
    if expr is not None:
        for slot, value in enumerate(expr.operands):
            if isinstance(value, Stream):
                yield slot, value
        for slot, value in expr.params.items():
            if isinstance(value, Stream):
                yield slot, value
    schedule = getattr(stream, "schedule", None)
    if isinstance(schedule, EventTimes):
        yield "schedule", schedule.stream


def walk_streams(roots: Iterable[Any]) -> Iterator[Any]:
    seen: set[int] = set()
    todo = list(reversed(tuple(roots)))
    while todo:
        stream = todo.pop()
        key = id(stream)
        if key in seen:
            continue
        seen.add(key)
        yield stream
        todo.extend(child for _, child in reversed(tuple(stream_children(stream))))
