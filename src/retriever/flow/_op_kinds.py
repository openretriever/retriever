"""Kinds of recorded stream operations shared by inspection and compilation."""

from typing import Any, Literal

_OpKind = Literal["source", "constant", "pointwise", "memory", "frozen", "opaque"]

_SOURCES = frozenset({"events", "input", "sampled", "time"})
_HOMOGENEOUS = frozenset({
    "add", "sub", "mul", "truediv", "lt", "le", "gt", "ge", "eq", "ne",
    "maximum", "minimum", "and", "or", "stack",
})
_POINTWISE = _HOMOGENEOUS | {
    "neg", "abs", "not", "between", "is_set", "is_missing", "sum", "max", "min", "mean",
    "norm", "all", "any", "clip", "default", "select", "single", "getitem", "apply", "on",
    "margin_above", "margin_below",
}
# These memory methods initialize state to the gate's shape.
_GATE_FOLDS = frozenset({"latch", "accumulated_when", "held_time", "held_for"})
_FOLDS = _GATE_FOLDS | {
    "prev", "captured_at", "last_when", "running_max", "running_min", "scan", "rising", "hold",
}
_TEMPORAL_FOLDS = frozenset({
    "window_min", "window_max", "eventually", "always", "since", "sustained_for",
})
_FROZEN = "frozen_after"


def _built_events(stream: Any) -> bool:
    """Whether an event stream is an operation such as ``Behavior.rising()``."""
    expr = getattr(stream, "expr", None)
    return expr is not None and not (expr.op == "events" and not expr.operands)


def _is_source_leaf(stream: Any) -> bool:
    """Whether a stream supplies data directly, including a hold of data events."""
    expr = getattr(stream, "expr", None)
    if expr is None:
        return False
    if expr.op == "sampled":
        return True
    if not expr.operands and expr.op != "constant" and isinstance(expr.params.get("source"), str):
        return True
    return expr.op == "hold" and not _built_events(expr.params.get("stream"))


def _op_kind(op: str) -> _OpKind:
    if op in _SOURCES:
        return "source"
    if op == "constant":
        return "constant"
    if op in _POINTWISE:
        return "pointwise"
    if op in _FOLDS or op in _TEMPORAL_FOLDS or op in ("fold", "fold_timed"):
        return "memory"
    if op == _FROZEN:
        return "frozen"
    return "opaque"
