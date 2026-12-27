# SPDX-License-Identifier: Apache-2.0
"""Named signals, and the rules that need the finished recording."""

from __future__ import annotations

from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Any

import numpy as np

from retriever.flow._behavior_values import as_dtype
from retriever.flow.types import Behavior, StreamExpr, _flag, _recording_only

from ._gate import number
from ._rules import eventually, sustained_until


def _symbolic_schedule() -> Any:
    raise RuntimeError(
        "an input signal has no live readings. Give its recording to "
        "retriever.temporal.evaluate_batch(rule, signals, times)"
    )


def input_signal(
    name: str,
    *,
    dtype: Any = "float64",
    shape: tuple[int, ...] = (),
) -> Behavior[Any]:
    """Name a signal of the finished recording, to write a rule for a batch.

    :func:`evaluate_batch` reads it from ``signals[name]``. It has no live
    readings, so ``.at(t)`` raises ``RuntimeError``. A signal holds numbers.
    Declare flags with ``dtype=bool``. For flags that are stored as 0 and 1,
    declare a number signal ``x`` and write ``x != 0``. A number is a margin, so
    zero is satisfied.
    """
    if not isinstance(name, str) or not name or name != name.strip():
        raise ValueError("expected a nonempty input name without surrounding spaces")

    def _unbound(t: float) -> Any:
        raise RuntimeError(
            f"input signal {name!r} has no live readings. Give its recording to "
            f"retriever.temporal.evaluate_batch(rule, {{{name!r}: readings}}, times)"
        )

    return Behavior(
        _unbound,
        schedule=_symbolic_schedule,
        expr=StreamExpr("input", (), MappingProxyType({"source": name})),
        dtype=as_dtype(dtype, "input_signal"),
        shape=shape,
    )


def trace_node(op: str, *args: Behavior, **params) -> Behavior:
    """Record a scalar operator of flags without providing a causal sampling rule."""
    return Behavior(
        _recording_only,
        schedule=next((x.schedule for x in args if x.schedule is not None), None),
        expr=StreamExpr(op, args, MappingProxyType(params)),
        dtype=np.dtype(bool),
        shape=(),
    )


@dataclass(frozen=True, eq=False)
class _First:
    stream: Behavior

    def __lt__(self, other):
        if not isinstance(other, _First):
            return NotImplemented
        a, b = self.stream, other.stream
        rule = eventually(b & sustained_until(~b, a & ~b).prev(False))
        return replace(rule, sample=_recording_only)


def _operand(op, value):
    """Give a flag. A name denotes a Boolean signal, and an event its pulse."""
    if isinstance(value, str):
        value = input_signal(value, dtype=bool)
    value = getattr(value, "pulse", value)
    if not isinstance(value, Behavior):
        raise TypeError(f"{op} needs a stream expression or a signal name")
    return _flag(op, value)


def first(stream: Behavior | str) -> _First:
    """Compare first occurrences with ``first(a) < first(b)``. It needs the finished recording.

    Both events must occur, and a tie fails. A gap that could change the order
    makes the result unknown. A name denotes a Boolean signal.
    """
    return _First(_operand("first", stream))


def first_before(left, right) -> Behavior:
    """``first(left) < first(right)``. It needs the finished recording.

    It is false until both events occur, so check it with ``aggregation="final"``.
    """
    return first(left) < first(right)


def until(p, q, within=None):
    """``q`` holds now or later, and ``p`` at every sample before that.

    It looks ahead, so it needs the finished recording and runs only in
    :func:`evaluate_batch`. It is not ``Behavior.until``, which switches a value
    for a short time after an event. :func:`sustained_until` looks back.

    ``within`` is the time to ``q`` in seconds: ``d`` for ``[0, d]``, a closed
    pair ``(a, b)``, or ``None`` for the rest of the recording. Both operands
    are flags, and a name denotes a Boolean signal. At the last sample it tests
    ``q`` if that time can be zero, and is false otherwise. It takes no active mask.
    """
    if isinstance(within, (tuple, list)):
        if len(within) != 2:
            raise ValueError("expected two endpoints")
        low, high = within
    else:
        low, high = 0, within
    endpoints = (low,) if high is None else (low, high)
    if any(number(v, "an endpoint of until()") < 0 for v in endpoints):
        raise ValueError("endpoints must be nonnegative finite durations")
    if high is not None and high < low:
        raise ValueError("reversed interval")
    return trace_node(
        "until",
        _operand("until", p),
        _operand("until", q),
        start=float(low),
        stop=None if high is None else float(high),
    )
