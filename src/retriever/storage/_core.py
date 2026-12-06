from __future__ import annotations

from typing import Any, Dict, Iterable, Literal, Mapping, NamedTuple, Optional, Sequence, Tuple, cast

from retriever.flow.types import Behavior, EventStream, Stream, StreamExpr, TimedBuffer

def sources(stream: Any) -> Tuple[str, ...]:
    """The storage sources a stream reads, in first-seen order and without repeats.

    It walks the recorded expression (``expr``) of ``stream``: its operands
    and the streams held in its parameters (``hold`` keeps its event stream
    there). Every node whose ``expr.params["source"]`` is a string adds that
    string: the column of a :meth:`Storage.behavior` or
    :meth:`Storage.events` leaf, or any other leaf that records a source the
    same way. A stream built from an opaque function (``Behavior(fn)``,
    ``map``, ``lift2``) hides its inputs; build with operators and ``apply``
    so the walk can see them.
    """
    found: Dict[str, None] = {}
    seen: set = set()
    todo = [stream]
    while todo:
        s = todo.pop()
        if id(s) in seen:
            continue
        seen.add(id(s))
        expr = getattr(s, "expr", None)
        if expr is None:
            continue
        params = expr.params if hasattr(expr.params, "get") else {}
        src = params.get("source")
        if isinstance(src, str):
            found.setdefault(src, None)
        nested = [v for v in params.values() if isinstance(v, Stream)]
        todo.extend(reversed(list(expr.operands) + nested))
    return tuple(found)
