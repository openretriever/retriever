"""Sample and inspect named Behavior expressions."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from math import isnan
from typing import Any, NamedTuple

from retriever._internal.optional import np_or_none
from retriever.flow._behavior_values import EventTimes, FixedTimes, SampleTimes, StreamExpr
from retriever.flow._op_kinds import _HOMOGENEOUS, _OpKind, _is_source_leaf, _op_kind
from retriever.flow._stream_walk import stream_children, walk_streams
from retriever.flow.types import Behavior, Stream

__all__ = ["StreamEdge", "StreamGraph", "StreamNode", "evaluate", "graph"]


@dataclass(frozen=True, slots=True, eq=False, repr=False)
class _NodeParams(Mapping[str, Any]):
    _data: dict[str, Any]

    def __init__(self, items: Iterable[tuple[str, Any]]):
        object.__setattr__(self, "_data", dict(items))

    def __getitem__(self, key: str) -> Any:
        return self._data[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def __repr__(self) -> str:
        return repr(self._data)

    def __reduce__(self):
        return type(self), (tuple(self._data.items()),)

    def __hash__(self) -> int:
        # Parameter values are shared and can be mutable or unhashable.
        return hash(tuple(sorted(self)))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Mapping):
            return NotImplemented
        if self.keys() != other.keys():
            return False
        np = np_or_none()
        try:
            return all(_param_equal(self[key], other[key], np) for key in self)
        except Exception:
            return False


def _param_equal(left: Any, right: Any, np: Any) -> bool:
    if left is right:
        return True
    if np is not None and (isinstance(left, np.ndarray) or isinstance(right, np.ndarray)):
        if not (isinstance(left, np.ndarray) and isinstance(right, np.ndarray)
                and left.dtype == right.dtype and left.shape == right.shape):
            return False
        masked = np.ma.isMaskedArray(left)
        if masked != np.ma.isMaskedArray(right):
            return False
        if masked:
            if left.dtype.names is not None:
                return all(_param_equal(left[name], right[name], np) for name in left.dtype.names)
            mask = np.ma.getmaskarray(left)
            if not np.array_equal(mask, np.ma.getmaskarray(right)):
                return False
            left, right = left.data[~mask], right.data[~mask]
        return np.array_equal(left, right, equal_nan=left.dtype.kind == "f")
    if isinstance(left, (dict, list, tuple)) or isinstance(right, (dict, list, tuple)):
        if type(left) is not type(right):
            return False
        if isinstance(left, OrderedDict):
            return len(left) == len(right) and all(
                (key_a is key_b or key_a == key_b) and _param_equal(value_a, value_b, np)
                for (key_a, value_a), (key_b, value_b) in zip(left.items(), right.items())
            )
        if isinstance(left, dict):
            return left.keys() == right.keys() and all(_param_equal(left[key], right[key], np) for key in left)
        return len(left) == len(right) and all(_param_equal(a, b, np) for a, b in zip(left, right))
    if np is not None:
        left_dtype = left.dtype if isinstance(left, np.generic) else None
        right_dtype = right.dtype if isinstance(right, np.generic) else None
        if left_dtype != right_dtype:
            return False
    float_types = (float,) if np is None else (float, np.floating)
    if isinstance(left, float_types) and isinstance(right, float_types) and isnan(left):
        return isnan(right)
    return bool(left == right)


class StreamNode(NamedTuple):
    id: int
    op: str
    dtype: str | None
    shape: tuple[int, ...] | None
    source: str | None
    opaque: bool
    kind: _OpKind
    params: Mapping[str, Any] = _NodeParams(())


class StreamEdge(NamedTuple):
    operand_id: int
    consumer_id: int
    slot: int | str
    role: str


class StreamGraph(NamedTuple):
    roots: Mapping[str, int]
    nodes: tuple[StreamNode, ...]
    edges: tuple[StreamEdge, ...]


_NAMED_OPERANDS = {
    "latch": ("value", "reset"),
    "accumulated_when": ("value", "reset"),
    "default": ("value", "fill"),
    "last_when": ("value", "gate"),
    "select": ("control", "true", "false"),
}


def _edge_role(expr: StreamExpr | None, slot: int | str, child: Stream[Any]) -> str:
    if isinstance(slot, str):
        return slot
    assert expr is not None  # Integer slots are expression operands.
    op = expr.op
    if op in ("between", "clip"):
        roles = ("value", *(bound for bound in ("lo", "hi") if expr.params.get(f"has_{bound}")))
    elif op == "getitem":
        if slot == 0:
            return "value"
        if child.dtype is None:
            return "key"
        return "mask" if child.dtype == bool else "index"
    else:
        roles = _NAMED_OPERANDS.get(op, ())
    if slot < len(roles):
        return roles[slot]
    return "value" if slot == 0 and op not in _HOMOGENEOUS else "operand"


def evaluate(outputs: Mapping[str, Behavior[Any]], times: Iterable[float], /) -> Iterator[tuple[float, dict[str, Any]]]:
    """Sample each Behavior in mapping order at the caller's times, in their supplied order."""
    items = tuple(outputs.items())
    for t in times:
        yield t, {name: behavior.at(t) for name, behavior in items}


def graph(outputs: Mapping[str, Stream[Any]], /) -> StreamGraph:
    """Export recorded stream dependencies in first-visit order, with integer IDs local to this graph.

    Slots are operand indices or parameter names. Roles name how each
    dependency is used. The kind describes the operation, and the opaque flag
    identifies streams whose dependencies are only partially known.
    Node params are a read-only mapping of non-edge parameters whose values
    are shared with the expression.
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
        op = "opaque" if expr is None else expr.op
        kind = "source" if _is_source_leaf(stream) else _op_kind(op)
        schedule = getattr(stream, "schedule", None)
        host_schedule = callable(schedule) and not isinstance(schedule, (EventTimes, FixedTimes, SampleTimes))
        children = tuple(stream_children(stream))
        edge_params = {slot for slot, _ in children if isinstance(slot, str)}
        node_params = _NodeParams((key, value) for key, value in params.items() if key not in edge_params)
        nodes.append(StreamNode(i, op, None if dtype is None else str(dtype), shape,
                                source if isinstance(source, str) else None,
                                expr is None or callable(params.get("fn")) or host_schedule, kind, node_params))
        edges.extend(StreamEdge(ids[id(child)], i, slot, _edge_role(expr, slot, child))
                     for slot, child in children)
    return StreamGraph({name: ids[id(stream)] for name, stream in outputs.items()}, tuple(nodes), tuple(edges))
