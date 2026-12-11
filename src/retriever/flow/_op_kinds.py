"""Kinds of recorded stream operations shared by inspection and compilation."""

from typing import Literal

_OpKind = Literal["source", "constant", "pointwise", "memory", "frozen", "opaque"]

_SOURCES = frozenset({"events", "input", "sampled", "time"})
_HOMOGENEOUS = frozenset({
    "add", "sub", "mul", "truediv", "lt", "le", "gt", "ge", "eq", "ne",
    "maximum", "minimum", "and", "or", "stack",
})
_POINTWISE = _HOMOGENEOUS | {
    "neg", "abs", "not", "between", "is_set", "is_missing", "sum", "max", "min", "mean",
    "norm", "all", "any", "clip", "default", "select", "single", "getitem", "apply", "on",
}
# These memory methods initialize state to the gate's shape.
_GATE_FOLDS = frozenset({"latch", "accumulated_when", "held_time", "held_for"})
_FOLDS = _GATE_FOLDS | {
    "prev", "captured_at", "last_when", "running_max", "running_min", "scan", "rising", "hold",
}
_FROZEN = "frozen_after"


def _op_kind(op: str) -> _OpKind:
    if op in _SOURCES:
        return "source"
    if op == "constant":
        return "constant"
    if op in _POINTWISE:
        return "pointwise"
    if op in _FOLDS or op in ("fold", "fold_timed"):
        return "memory"
    if op == _FROZEN:
        return "frozen"
    return "opaque"
