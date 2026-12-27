"""
FRP Combinators and Utilities.

This module provides high-level functional reactive programming combinators
built on top of the core runtime primitives. These allow users to compose
complex temporal behaviors from simple blocks.
"""

from __future__ import annotations

import bisect
import functools
import logging
import math
import numbers
import operator
import threading
import time
from collections import deque
from collections.abc import Mapping as _MappingABC
from collections.abc import Sequence as _SequenceABC
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Generic,
    Iterable,
    List,
    Literal,
    Mapping,
    NoReturn,
    Optional,
    Sequence,
    Tuple,
    TypeVar,
    Union,
    cast,
    overload,
)

from retriever._internal import sample_values as _samples
from retriever._internal.optional import np_module
from retriever.flow import _behavior_values as _bv
from retriever.flow._behavior_values import StreamExpr  # noqa: F401
from retriever.flow._op_kinds import _GATE_FOLDS
from retriever.types import TriBool

if TYPE_CHECKING:
    import numpy as _np_typing

    from retriever.flow.adapter import Adapter

    # Operands that make a Behavior operator return a Behavior (static types
    # only). An EventStream operand gives an EventStream; another value gives
    # Stream[Any] to a type checker.
    _BehaviorOperand = Union[
        "Behavior[Any]",
        bool,
        int,
        float,
        complex,
        "_np_typing.ndarray[Any, Any]",
        "_np_typing.generic",
        List[Any],
        Tuple[Any, ...],
    ]

logger = logging.getLogger(__name__)

T = TypeVar("T")
U = TypeVar("U")

_OP_SYMBOLS = {
    "add": "+",
    "sub": "-",
    "mul": "*",
    "truediv": "/",
    "lt": "<",
    "le": "<=",
    "gt": ">",
    "ge": ">=",
    "eq": "==",
    "ne": "!=",
    "and": "&",
    "or": "|",
}


def _snapshot_binary(
    op: str,
    value_fn: Callable[[Any, Any], Any],
    left: Any,
    right: Any,
) -> "Stream[Any]":
    """Apply a pointwise binary operation across Behavior and/or EventStream."""
    left_is_ev = isinstance(left, EventStream)
    right_is_ev = isinstance(right, EventStream)
    if left_is_ev and right_is_ev:
        symbol = _OP_SYMBOLS.get(op, op)
        raise TypeError(
            f"Cannot apply {symbol!r} directly between two EventStreams because discrete "
            "event timestamps generally do not coincide. Convert one or both with "
            ".hold(initial=...) (zero-order hold), or align explicitly with "
            ".combine_latest(...) or .merge(...)."
        )
    if left_is_ev:
        right_b = Behavior._lift_value(right)
        dtype, shape = _bv.pointwise_meta(op, (_meta(left), _meta(right_b)), {})
        value_fn = _bv.check_int_result(op, value_fn, dtype, shape)
        return EventStream(
            lambda: TimedBuffer([(ts, value_fn(v, right_b.at(ts))) for ts, v in left.events()]),
            dtype=dtype,
            shape=shape,
        )
    if right_is_ev:
        left_b = Behavior._lift_value(left)
        dtype, shape = _bv.pointwise_meta(op, (_meta(left_b), _meta(right)), {})
        value_fn = _bv.check_int_result(op, value_fn, dtype, shape)
        return EventStream(
            lambda: TimedBuffer([(ts, value_fn(left_b.at(ts), v)) for ts, v in right.events()]),
            dtype=dtype,
            shape=shape,
        )
    return Behavior._pointwise(op, value_fn, (left, right))


def _meta(x: Any) -> "_bv.Meta":
    """Static metadata of an operand (a plain value counts as a constant)."""
    if isinstance(x, Behavior):
        value: Any = _samples.NO_VALUE
        e = x.expr
        if e is not None and e.op == "constant" and x.dtype is not None and x.shape == ():
            v = _bv.py_scalar(e.params.get("value"))
            if _bv.is_weak_scalar(v):
                value = v
        return _bv.Meta(x.dtype, x.shape, value)
    if isinstance(x, EventStream):
        return _bv.Meta(x.dtype, x.shape)
    return _meta(Behavior.constant(x))


def _normalize_meta(obj: Any, what: str) -> None:
    """Normalize the ``dtype`` / ``shape`` fields of a frozen stream in place."""
    dtype, shape = obj.dtype, obj.shape
    if dtype is not None:
        np = np_module()
        if not isinstance(dtype, np.dtype):
            object.__setattr__(obj, "dtype", _bv.as_dtype(dtype, what))
    if shape is not None and not (
        type(shape) is tuple and all(type(d) is int and d >= 0 for d in shape)
    ):
        object.__setattr__(obj, "shape", _bv.as_shape(shape, what))


def _stream_repr(name: str, field_name: str, fn: Any, dtype: Any, shape: Any) -> str:
    parts = [f"{field_name}={fn!r}"]
    if dtype is not None:
        parts.append(f"dtype={dtype}")
    if shape is not None:
        parts.append(f"shape={shape!r}")
    return f"{name}({', '.join(parts)})"


class Stream(Generic[T]):
    """
    Umbrella base class for time-indexed streams (``dom(f) <= R``).

    Concrete stream types are:
    - :class:`Behavior`: total over time (``dom = R``), sampled via ``.at(t)``;
    - :class:`EventStream`: discrete sequence of ``(timestamp, value)`` events.

    ``retriever.stream(...)`` makes either kind from a value.

    Like a tensor, every stream has static metadata for one sample value:
    ``dtype`` (a numpy dtype, or ``None`` when unknown) and ``shape`` (a
    tuple of ints, ``()`` for a scalar, or ``None`` when unknown). It is
    known for data (constants, sampled series, events from data), declared
    with ``retriever.stream(..., dtype=, shape=)``, and propagated through
    the built-in operators. It is never found by sampling the stream.
    It describes what ``at(t)`` returns: an array of exactly that dtype and
    shape, or for shape ``()`` a Python number of the dtype's kind that holds
    a value of the dtype (a float32 series has float32 scalars that are
    Python floats). The operators treat scalars as weak Python numbers.

    ``Stream`` intentionally defines no ``__slots__``, dataclass fields,
    ``__bool__``, ``__iter__``, or ``__eq__``. ``TimedBuffer(list,
    EventStream[T])`` also overrides the operators and ``__array_ufunc__``
    so that it keeps plain ``list`` behaviour with lists, numbers and numpy.
    """

    # numpy defers to Stream's reflected operators (ndarray + Stream).
    __array_ufunc__ = None

    def _stream_binary(
        self,
        op: str,
        fn: Callable[[Any, Any], Any],
        other: Any,
        reflected: bool = False,
    ) -> "Stream[Any]":
        def value_fn(a: Any, b: Any) -> Any:
            return _bv.binop(fn, a, b)

        left, right = (other, self) if reflected else (self, other)
        return _snapshot_binary(op, value_fn, left, right)

    def __add__(self, other: Any) -> "Stream[Any]":
        return self._stream_binary("add", operator.add, other)

    def __radd__(self, other: Any) -> "Stream[Any]":
        return self._stream_binary("add", operator.add, other, reflected=True)

    def __sub__(self, other: Any) -> "Stream[Any]":
        return self._stream_binary("sub", operator.sub, other)

    def __rsub__(self, other: Any) -> "Stream[Any]":
        return self._stream_binary("sub", operator.sub, other, reflected=True)

    def __mul__(self, other: Any) -> "Stream[Any]":
        return self._stream_binary("mul", operator.mul, other)

    def __rmul__(self, other: Any) -> "Stream[Any]":
        return self._stream_binary("mul", operator.mul, other, reflected=True)

    def __truediv__(self, other: Any) -> "Stream[Any]":
        return self._stream_binary("truediv", operator.truediv, other)

    def __rtruediv__(self, other: Any) -> "Stream[Any]":
        return self._stream_binary("truediv", operator.truediv, other, reflected=True)

    def __lt__(self, other: Any) -> "Stream[Any]":
        return self._stream_binary("lt", operator.lt, other)

    def __le__(self, other: Any) -> "Stream[Any]":
        return self._stream_binary("le", operator.le, other)

    def __gt__(self, other: Any) -> "Stream[Any]":
        return self._stream_binary("gt", operator.gt, other)

    def __ge__(self, other: Any) -> "Stream[Any]":
        return self._stream_binary("ge", operator.ge, other)

    def eq(self, other: Any) -> "Stream[Any]":
        """Pointwise ``==`` across Behaviors or EventStream (+) Behavior."""
        return self._stream_binary("eq", operator.eq, other)

    def ne(self, other: Any) -> "Stream[Any]":
        """Pointwise ``!=`` across Behaviors or EventStream (+) Behavior."""
        return self._stream_binary("ne", operator.ne, other)

    def __and__(self, other: Any) -> "Stream[Any]":
        return _snapshot_binary("and", _bv.and3, self, other)

    def __rand__(self, other: Any) -> "Stream[Any]":
        return _snapshot_binary("and", _bv.and3, other, self)

    def __or__(self, other: Any) -> "Stream[Any]":
        return _snapshot_binary("or", _bv.or3, self, other)

    def __ror__(self, other: Any) -> "Stream[Any]":
        return _snapshot_binary("or", _bv.or3, other, self)


class _HiddenAttribute:
    """Class attribute that hides an inherited one: reading it raises AttributeError.

    ``TimedBuffer`` uses it for ``__array_ufunc__`` so numpy treats a buffer
    as a plain sequence again (``np.add(buf, 1)``, ``arr + buf``), instead of
    seeing the ``__array_ufunc__ = None`` that ``Stream`` sets.
    """

    def __set_name__(self, owner: type, name: str) -> None:
        self._name = name

    def __get__(self, obj: Any, objtype: Optional[type] = None) -> Any:
        raise AttributeError(self._name)


def _is_stream_operand(other: Any) -> bool:
    """True for a Behavior or a lazy EventStream (a Stream that is not a list)."""
    return isinstance(other, Stream) and not isinstance(other, list)


def _is_index(value: Any) -> bool:
    """True for an int-like value (has ``__index__``), as ``list * n`` accepts."""
    if isinstance(value, Stream):
        return False
    try:
        operator.index(value)
    except TypeError:
        return False
    return True


@dataclass(frozen=True)
class EventStream(Stream[T]):
    """
    Discrete-time stream of timestamped values: the event kind of :class:`Stream`.

    `events()` returns a chronologically-ordered list of `(timestamp, value)`.
    Operators with a Behavior sample the Behavior at each event time; two
    EventStreams cannot be combined directly (use ``.hold``,
    ``.combine_latest`` or ``.merge``).

    A lazy EventStream has no single truth value: ``bool(stream)`` raises
    ``TypeError`` (as for a Behavior), so ``if behavior == stream:`` fails
    loudly instead of always taking the branch. Test ``stream.events()``
    instead. A ``TimedBuffer`` keeps list truthiness (empty is false).

    ``dtype`` and ``shape`` (optional, read-only) describe one event value;
    see :class:`Stream`. A ``TimedBuffer`` is a mutable list, so its
    metadata is always ``None``.

    ``expr`` (optional, read-only) is the :class:`StreamExpr` of the built-in
    operation that made the stream (``Behavior.rising`` records
    ``("rising", (behavior,), {})``), else ``None``.
    """

    events: Callable[[], "TimedBuffer[T]"]
    dtype: Any = field(default=None, compare=False)
    shape: Optional[Tuple[int, ...]] = field(default=None, compare=False)
    expr: Optional[StreamExpr] = field(default=None, compare=False, repr=False)
    _value_clock: Optional[_bv.EventTimes] = field(default=None, compare=False, repr=False, kw_only=True)

    def __post_init__(self) -> None:
        _normalize_meta(self, "EventStream")

    def __repr__(self) -> str:
        return _stream_repr(type(self).__qualname__, "events", self.events, self.dtype, self.shape)

    if TYPE_CHECKING:
        # Static return types of the Stream operators, for type checkers only
        # (this block does not run): an operator of an EventStream gives an
        # EventStream. The runtime methods are Stream's.

        def __add__(self, other: Any) -> EventStream[Any]:
            raise NotImplementedError

        def __radd__(self, other: Any) -> EventStream[Any]:
            raise NotImplementedError

        def __sub__(self, other: Any) -> EventStream[Any]:
            raise NotImplementedError

        def __rsub__(self, other: Any) -> EventStream[Any]:
            raise NotImplementedError

        def __mul__(self, other: Any) -> EventStream[Any]:
            raise NotImplementedError

        def __rmul__(self, other: Any) -> EventStream[Any]:
            raise NotImplementedError

        def __truediv__(self, other: Any) -> EventStream[Any]:
            raise NotImplementedError

        def __rtruediv__(self, other: Any) -> EventStream[Any]:
            raise NotImplementedError

        def __lt__(self, other: Any) -> EventStream[Any]:
            raise NotImplementedError

        def __le__(self, other: Any) -> EventStream[Any]:
            raise NotImplementedError

        def __gt__(self, other: Any) -> EventStream[Any]:
            raise NotImplementedError

        def __ge__(self, other: Any) -> EventStream[Any]:
            raise NotImplementedError

        def eq(self, other: Any) -> EventStream[Any]:
            raise NotImplementedError

        def ne(self, other: Any) -> EventStream[Any]:
            raise NotImplementedError

        def __and__(self, other: Any) -> EventStream[Any]:
            raise NotImplementedError

        def __rand__(self, other: Any) -> EventStream[Any]:
            raise NotImplementedError

        def __or__(self, other: Any) -> EventStream[Any]:
            raise NotImplementedError

        def __ror__(self, other: Any) -> EventStream[Any]:
            raise NotImplementedError

    @staticmethod
    def empty() -> "EventStream[T]":
        """Create empty event stream."""
        return EventStream(lambda: TimedBuffer([]))

    @staticmethod
    def single(timestamp: float, value: T) -> "EventStream[T]":
        """Create event stream with single event."""
        return EventStream(lambda: TimedBuffer([(timestamp, value)]))

    @staticmethod
    def periodic(period: float, value_fn: Callable[[float], T]) -> "EventStream[T]":
        """
        Create event stream that generates events periodically.

        Note: For actual periodic execution, use `Rate(hz=...)` clock.
        This is for generating synthetic event streams for testing/simulation.
        """
        start_time = time.time()

        def periodic_stream_fn() -> TimedBuffer[T]:
            current_time = time.time()
            elapsed = current_time - start_time

            events: TimedBuffer[T] = TimedBuffer()
            event_count = int(elapsed / period)
            for i in range(event_count + 1):
                event_time = start_time + (i * period)
                if event_time <= current_time:
                    event_value = value_fn(event_time)
                    events.append((event_time, event_value))

            return events

        return EventStream(periodic_stream_fn)

    def sample(self, adapter: "Adapter[T]", *, now: Optional[float] = None) -> Any:
        """
        Sample this event stream using an Adapter at time `now`.

        This is the single-stream equivalent of what executors do across ports:
        they read an `TimedBuffer` from a Subscriber, then apply an Adapter.
        """
        return adapter.sample(self.events(), now=now)

    def latest(self, now: Optional[float] = None) -> Optional[T]:
        """Return the newest-by-timestamp value, or None if empty.

        Equal timestamps resolve to the last-inserted event — the same
        insertion-order tie rule the buffer-engine fast path applies — so
        in-process stepping and backend channels sample identically.
        """
        buf = self.events()
        if now is not None:
            buf = TimedBuffer((ts, value) for ts, value in buf if ts <= now)
        if not buf:
            return None
        best_ts, best_value = buf[0]
        for ts, value in buf:
            if ts >= best_ts:
                best_ts, best_value = ts, value
        return best_value

    def within(self, *, duration: float, now: float) -> "TimedBuffer[T]":
        """
        Return events within the time window [now - duration, now].

        Both boundaries are inclusive. Events with timestamps outside this
        range (including future events) are excluded.
        """
        start = now - duration
        return TimedBuffer([(ts, v) for ts, v in self.events() if start <= ts <= now])

    def map(self, fn: Callable[[T], U]) -> "EventStream[U]":
        """
        Transform each event's value using a function.

        FRP Concept: `map` is a fundamental functor operation. It applies a pure
        function to each value in the stream without changing the timing of events.

        Example:
            temperatures_celsius = temperatures_fahrenheit.map(lambda f: (f - 32) * 5/9)
        """
        return EventStream(lambda: TimedBuffer([(ts, fn(v)) for ts, v in self.events()]))

    def filter(self, pred: Callable[[T], bool]) -> "EventStream[T]":
        """
        Keep only events where the predicate returns True.

        FRP Concept: `filter` removes events from the stream based on their values.
        The timing of remaining events is preserved.

        Example:
            positive_values = values.filter(lambda x: x > 0)
        """
        return EventStream(
            lambda: TimedBuffer([(ts, v) for ts, v in self.events() if pred(v)])
        )

    def merge(self, other: "EventStream[T]") -> "EventStream[T]":
        """
        Combine two event streams into one, interleaving by timestamp.

        FRP Concept: `merge` is the fundamental way to combine discrete events.
        Events from both streams appear in the output, ordered by time.
        If events have identical timestamps, ordering is implementation-defined.

        Example:
            all_inputs = keyboard_events.merge(mouse_events)
        """
        def merged() -> TimedBuffer[T]:
            buf = list(self.events()) + list(other.events())
            buf.sort(key=lambda x: x[0])
            return TimedBuffer(buf)
        return EventStream(merged)

    def hold(self, initial: Any = None) -> "Behavior[Any]":
        """Zero-order hold this discrete event stream into a total :class:`Behavior`."""
        return Behavior.hold(initial, self)

    def _event_unary(self, op: str, fn: Callable[[Any], Any]) -> "EventStream[Any]":
        dtype, shape = _bv.pointwise_meta(op, (_meta(self),), {})
        fn = _bv.check_int_result(op, fn, dtype, shape)
        events = self.events
        return EventStream(
            lambda: TimedBuffer([(ts, fn(v)) for ts, v in events()]), dtype=dtype, shape=shape
        )

    def __neg__(self) -> "EventStream[Any]":
        return self._event_unary("neg", lambda v: _bv.unop(operator.neg, v))

    def __abs__(self) -> "EventStream[Any]":
        return self._event_unary("abs", lambda v: _bv.unop(operator.abs, v))

    def __invert__(self) -> "EventStream[Any]":
        return self._event_unary("not", _bv.not3)

    def __bool__(self) -> bool:
        # ``behavior == stream`` (and ``<``, ``>``, ...) returns an EventStream;
        # refuse a truth value so ``if behavior == stream:`` cannot silently pass.
        raise TypeError(
            "An EventStream has no single truth value: it is a sequence of events "
            "over time. Read its events with .events() (a TimedBuffer list; an "
            "empty list is false), or combine streams with &, | and ~ instead of "
            "and, or and not."
        )

    def fold(self, initial: U, fn: Callable[[U, T], U]) -> "Behavior[U]":
        """Accumulate event values with ``fn(acc, value)`` into a Behavior.

        The result uses the stream's event schedule and folds events in logged
        order, starting at ``initial``. Sampling forward calls ``fn`` once per
        event. Decreasing event timestamps raise ``ValueError``.

        Example:
            # Count button clicks over time
            click_count: Behavior[int] = button_clicks.fold(0, lambda count, _: count + 1)
        """
        expr = StreamExpr("fold", (), _params(stream=self, initial=initial, fn=fn))
        return self._fold(expr, lambda acc, item: fn(acc, item[1]))

    def fold_timed(self, initial: U, fn: Callable[[U, float, T], U]) -> "Behavior[U]":
        """
        Accumulate events with their timestamps into a Behavior.

        The value at time `t` is the left fold ``acc = fn(acc, ts, value)``
        over all events with ``ts <= t``, starting from ``initial``. Before
        the first event the value is ``initial``. Events with equal timestamps
        are folded in their logged (buffer) order. The result's sampling
        schedule is this stream's event timestamps.

        Events must be in non-decreasing timestamp order (as port buffers
        are); a decreasing timestamp raises ``ValueError``.

        Like `fold`, the result keeps an incremental cache. Sampling at
        non-decreasing times folds each event once (amortized O(1) per event,
        plus the cost of reading `events()`). Sampling earlier than the last
        folded event restarts the fold from the first event. The cache stays
        correct when the buffer grows between samples.

        Example:
            # Count clicks and remember the time of the last one
            count_and_last = clicks.fold_timed((0, None), lambda acc, ts, v: (acc[0] + 1, ts))
        """
        expr = StreamExpr("fold_timed", (), _params(stream=self, initial=initial, fn=fn))
        return self._fold(expr, lambda acc, item: fn(acc, item[0], item[1]))

    def _fold(self, expr: StreamExpr, step: Callable[[U, Tuple[float, T]], U]) -> "Behavior[U]":
        tf = _bv.TimeFold(
            self.events,
            key=lambda item: item[0],
            start=lambda: expr.params["initial"],
            step=lambda acc, item, prev: step(acc, item),
            dedupe=False,
            what=f"EventStream.{expr.op}",
        )
        return Behavior(
            tf.acc_at,
            schedule=_bv.EventTimes(self),
            expr=expr,
        )

    def snapshot(self, behavior: "Behavior[U]") -> "EventStream[Tuple[T, U]]":
        """
        Sample a Behavior's value each time this stream fires.

        FRP Concept: `snapshot` bridges discrete and continuous worlds. When an event
        occurs, it "takes a picture" of the behavior's current value, pairing the
        event value with the sampled behavior value.

        This is essential for combining user actions (discrete) with system state
        (continuous). The behavior is sampled at the exact timestamp of each event.

        Example:
            # When user clicks, capture both click position and current scroll offset
            click_with_scroll = click_events.snapshot(scroll_position_behavior)
            # Result: stream of (ClickEvent, ScrollOffset) pairs
        """
        def sampled() -> TimedBuffer[Tuple[T, U]]:
            return TimedBuffer([(ts, (v, behavior.at(ts))) for ts, v in self.events()])
        return EventStream(sampled)

    def delay(self, dt: float) -> "EventStream[T]":
        """
        Delay all events by a fixed time offset.

        FRP Concept: `delay` shifts the temporal position of all events. An event
        that occurred at time `t` will appear at time `t + dt` in the output stream.

        Use cases:
        - Simulating network latency
        - Creating echo/reverb effects
        - Coordinating events that should happen "after" something

        Example:
            delayed_commands = commands.delay(0.5)  # 500ms delay
        """
        def delayed() -> TimedBuffer[T]:
            return TimedBuffer([(ts + dt, v) for ts, v in self.events()])
        return EventStream(delayed)

    def take(self, n: int) -> "EventStream[T]":
        """
        Keep only the first N events from the stream.

        FRP Concept: `take` limits the stream to a finite number of events.
        Once N events have occurred, subsequent events are ignored.

        Example:
            first_three_clicks = clicks.take(3)
        """
        def taken() -> TimedBuffer[T]:
            return TimedBuffer(self.events()[:n])
        return EventStream(taken)

    def drop(self, n: int) -> "EventStream[T]":
        """
        Skip the first N events from the stream.

        FRP Concept: `drop` ignores the initial events, keeping only those after
        the first N have passed.

        Example:
            after_warmup = sensor_data.drop(100)  # Ignore first 100 readings
        """
        def dropped() -> TimedBuffer[T]:
            return TimedBuffer(self.events()[n:])
        return EventStream(dropped)

    def zip_with(self, other: "EventStream[U]") -> "EventStream[Tuple[T, U]]":
        """
        Pair up events from two streams by position (not time).

        FRP Concept: `zip` combines streams element-wise. The Nth event from
        this stream is paired with the Nth event from the other stream.
        If streams have different lengths, extra events are discarded.

        Note: This pairs by *position*, not by *timestamp*. For time-based
        pairing, use `combine_latest`.

        Example:
            questions_and_answers = questions.zip_with(answers)
        """
        def zipped() -> TimedBuffer[Tuple[T, U]]:
            self_events = self.events()
            other_events = other.events()
            min_len = min(len(self_events), len(other_events))
            # Use the earlier timestamp of each pair
            return TimedBuffer([
                (min(self_events[i][0], other_events[i][0]),
                 (self_events[i][1], other_events[i][1]))
                for i in range(min_len)
            ])
        return EventStream(zipped)

    def combine_latest(self, other: "EventStream[U]") -> "EventStream[Tuple[T, U]]":
        """
        Emit the latest values from both streams whenever either fires.

        FRP Concept: `combine_latest` merges two streams by pairing each event
        with the most recent event from the other stream. This is useful when
        you need to react to changes in either stream while using state from both.

        The output fires when *either* input fires, using the latest known value
        from the other stream. No output occurs until both streams have fired
        at least once. An event whose value is ``None`` means "no value": it
        sets that side's latest value to ``None``, and no pair is emitted
        while either side's latest value is ``None``.

        Example:
            # Track both slider position and checkbox state
            combined = slider_changes.combine_latest(checkbox_changes)
        """
        def combined() -> TimedBuffer[Tuple[T, U]]:
            self_events = list(self.events())
            other_events = list(other.events())
            if not self_events or not other_events:
                return TimedBuffer([])

            result: List[Tuple[float, Tuple[T, U]]] = []
            latest_self: Optional[T] = None
            latest_other: Optional[U] = None

            # Merge both event lists by timestamp
            all_events: List[Tuple[float, str, Any]] = []
            for ts, v in self_events:
                all_events.append((ts, 'self', v))
            for ts, v in other_events:
                all_events.append((ts, 'other', v))
            all_events.sort(key=lambda x: x[0])

            for ts, source, value in all_events:
                if source == 'self':
                    latest_self = value
                else:
                    latest_other = value

                if latest_self is not None and latest_other is not None:
                    result.append((ts, (latest_self, latest_other)))

            return TimedBuffer(result)
        return EventStream(combined)

    def flat_map(self, fn: Callable[[T], "EventStream[U]"]) -> "EventStream[U]":
        """
        Map each event to a new stream, then flatten all streams into one.

        FRP Concept: `flat_map` (also called `bind` or `>>=` in Haskell) is the
        monadic bind operation for event streams. It allows dynamic stream creation
        based on event values.

        Each event in this stream is transformed into a new EventStream by `fn`.
        All resulting streams are merged together into a single output stream.

        Use cases:
        - Spawning sub-processes or sub-streams based on events
        - Dynamic event routing
        - Chaining async operations

        Example:
            # Each search query spawns a stream of results
            all_results = search_queries.flat_map(lambda query: search_api(query))
        """
        def flattened() -> TimedBuffer[U]:
            result: List[Tuple[float, U]] = []
            for ts, v in self.events():
                child_stream = fn(v)
                result.extend(child_stream.events())
            result.sort(key=lambda x: x[0])
            return TimedBuffer(result)
        return EventStream(flattened)


class TimedBuffer(list, EventStream[T]):
    """
    A concrete, immutable-ish snapshot of events: list of (timestamp, value) tuples.

    TimedBuffer is BOTH a list AND an EventStream. This dual inheritance means:
    - Use it like a list: `len(buf)`, `buf[0]`, `buf[-1]`, iteration, slicing
    - Use it like a stream: `.map()`, `.filter()`, `.merge()`, etc.

    Operators keep list behaviour (`buf + other_list` concatenates, `buf * 2`
    repeats, `buf < other` compares lists, numpy sees a sequence). Only a
    Behavior operand gives per-event results: `buf + behavior` samples the
    Behavior at each event. For per-event arithmetic with a plain value, use
    `buf.map(lambda v: v + 1)`. As for a list, unary `-buf`, `abs(buf)` and
    `~buf` raise TypeError (use `buf.map(lambda v: -v)`), and `bool(buf)` is
    False only for an empty buffer.

    Key distinction from EventStream:
    - EventStream is LAZY: wraps a callable, re-evaluates on each `.events()` call
    - TimedBuffer is EAGER: data is fixed at creation time

    When you call transformation methods on TimedBuffer, they return NEW TimedBuffers
    (eager evaluation). This is efficient for finite, already-computed event lists.
    """

    def __init__(self, data: Optional[Iterable[Tuple[float, T]]] = None):
        if data is None:
            list.__init__(self)
        else:
            list.__init__(self, data)
        # EventStream expects a callable - we return self (identity). It is set
        # directly; dtype and shape keep the class defaults (None).
        object.__setattr__(self, "events", lambda: self)

    # Override transformation methods to return TimedBuffer directly (eager)
    # This avoids the nested closure pattern and is more efficient for fixed data.

    def map(self, fn: Callable[[T], U]) -> "TimedBuffer[U]":
        """Transform each value, returning a new TimedBuffer (eager)."""
        return TimedBuffer([(ts, fn(v)) for ts, v in self])

    def filter(self, pred: Callable[[T], bool]) -> "TimedBuffer[T]":
        """Keep matching events, returning a new TimedBuffer (eager)."""
        return TimedBuffer([(ts, v) for ts, v in self if pred(v)])

    @overload
    def merge(self, other: "TimedBuffer[T]") -> "TimedBuffer[T]": ...
    @overload
    def merge(self, other: "Sequence[Tuple[float, T]]") -> "TimedBuffer[T]": ...
    @overload
    def merge(self, other: "EventStream[T]") -> "EventStream[T]": ...
    def merge(self, other: Any) -> "EventStream[T]":
        """Merge by timestamp.

        Eager (a new TimedBuffer) with another buffer or a plain sequence of
        ``(t, value)`` events; lazy (as EventStream.merge) with any other
        EventStream, which is re-read on each ``events()`` call.
        """
        if isinstance(other, EventStream) and not isinstance(other, TimedBuffer):
            return super().merge(other)
        combined = list(self) + list(other)
        combined.sort(key=lambda x: x[0])
        return TimedBuffer(combined)

    def delay(self, dt: float) -> "TimedBuffer[T]":
        """Delay all events by dt seconds (eager)."""
        return TimedBuffer([(ts + dt, v) for ts, v in self])

    def take(self, n: int) -> "TimedBuffer[T]":
        """Keep first N events (eager)."""
        return TimedBuffer(self[:n])

    def drop(self, n: int) -> "TimedBuffer[T]":
        """Skip first N events (eager)."""
        return TimedBuffer(self[n:])

    # Operators: a TimedBuffer is first a list. With an operand that is not a
    # Behavior or a lazy EventStream (a list, another TimedBuffer, a number,
    # a numpy array), operators keep plain-list behaviour: ``+`` concatenates
    # (also ``[] + buf`` and ``sum(bufs, [])``), ``*`` repeats, comparisons
    # compare lists (so ``sorted(bufs)`` works), numpy treats the buffer as
    # a sequence, and the other operators raise TypeError. Only a Behavior
    # (or a lazy EventStream) operand uses the Stream rule: EventStream (+)
    # Behavior samples the Behavior at each event.
    __array_ufunc__ = _HiddenAttribute()

    def _list_or_stream(self, name: str, other: Any) -> Any:
        if _is_stream_operand(other):
            return getattr(EventStream, name)(self, other)
        return NotImplemented

    def __add__(self, other: Any) -> Any:
        if isinstance(other, list) and not _is_stream_operand(other):
            return list.__add__(self, other)
        return self._list_or_stream("__add__", other)

    def __radd__(self, other: Any) -> Any:
        # NotImplemented lets ``[] + buf`` fall back to the left list's ``+``.
        return self._list_or_stream("__radd__", other)

    def __sub__(self, other: Any) -> Any:
        return self._list_or_stream("__sub__", other)

    def __rsub__(self, other: Any) -> Any:
        return self._list_or_stream("__rsub__", other)

    def __mul__(self, other: Any) -> Any:
        if _is_index(other):
            return list.__mul__(self, other)
        return self._list_or_stream("__mul__", other)

    def __rmul__(self, other: Any) -> Any:
        if _is_index(other):
            return list.__rmul__(self, other)
        return self._list_or_stream("__rmul__", other)

    def __truediv__(self, other: Any) -> Any:
        return self._list_or_stream("__truediv__", other)

    def __rtruediv__(self, other: Any) -> Any:
        return self._list_or_stream("__rtruediv__", other)

    def __and__(self, other: Any) -> Any:
        return self._list_or_stream("__and__", other)

    def __rand__(self, other: Any) -> Any:
        return self._list_or_stream("__rand__", other)

    def __or__(self, other: Any) -> Any:
        return self._list_or_stream("__or__", other)

    def __ror__(self, other: Any) -> Any:
        return self._list_or_stream("__ror__", other)

    def __lt__(self, other: Any) -> Any:
        if _is_stream_operand(other):
            return EventStream.__lt__(self, other)
        return list.__lt__(self, other)

    def __le__(self, other: Any) -> Any:
        if _is_stream_operand(other):
            return EventStream.__le__(self, other)
        return list.__le__(self, other)

    def __gt__(self, other: Any) -> Any:
        if _is_stream_operand(other):
            return EventStream.__gt__(self, other)
        return list.__gt__(self, other)

    def __ge__(self, other: Any) -> Any:
        if _is_stream_operand(other):
            return EventStream.__ge__(self, other)
        return list.__ge__(self, other)

    # Truth value and unary operators: as for a list. EventStream refuses a
    # truth value and maps unary operators per event; a buffer does neither.
    def __bool__(self) -> bool:
        return len(self) > 0

    def _no_unary(self, what: str, example: str) -> Any:
        raise TypeError(
            f"bad operand type for {what}: {type(self).__name__!r} (a TimedBuffer "
            f"is a list; for per-event values use .map(...), e.g. {example})"
        )

    def __neg__(self) -> Any:
        return self._no_unary("unary -", "buf.map(lambda v: -v)")

    def __abs__(self) -> Any:
        return self._no_unary("abs()", "buf.map(abs)")

    def __invert__(self) -> Any:
        return self._no_unary("unary ~", "buf.map(lambda v: not v)")


Schedule = Callable[[], Optional[Sequence[float]]]
"""A sampling schedule: a zero-argument callable returning sorted times, or None."""


def _params(**kwargs: Any) -> Mapping[str, Any]:
    return MappingProxyType(dict(kwargs))


def _identity(x: Any) -> Any:
    return x


# Accumulator marker for "no scheduled sample yet".
_START = object()

def _validate_sampled_times_values(times: Any, values: Any, what: str) -> Tuple[Any, bool]:
    np = np_module()
    if np.ma.is_masked(times) or (
        isinstance(times, (list, tuple)) and any(map(np.ma.is_masked, times))
    ):
        raise ValueError(f"{what}: times must not hold masked values")
    arr = np.asarray(times, dtype=float)
    if arr.ndim != 1:
        raise ValueError(f"{what}: times must be 1-D (got shape {arr.shape})")
    if arr.size > 1 and not bool(np.all(arr[1:] >= arr[:-1])):
        raise ValueError(f"{what}: times must be sorted in non-decreasing order")
    if len(values) != arr.size:
        raise ValueError(
            f"{what}: values has length {len(values)}, times has length {arr.size}"
        )
    return arr, isinstance(values, np.ndarray)


def _is_finite_real(x: Any) -> bool:
    return (
        not isinstance(x, bool)
        and isinstance(x, numbers.Real)
        and math.isfinite(float(x))
    )


@dataclass(frozen=True)
class _RecordedEvents:
    pairs: tuple

    def __call__(self) -> TimedBuffer:
        return TimedBuffer(self.pairs)


def _pairs_to_event_stream(pairs_iterable: Iterable[Any], what: str) -> "EventStream[Any]":
    pairs: List[Tuple[float, Any]] = []
    prev_t: Optional[float] = None
    for item in pairs_iterable:
        if not (isinstance(item, tuple) and len(item) == 2 and _is_finite_real(item[0])):
            raise TypeError(
                f"{what}: expected (timestamp, value) pairs with finite numeric timestamps"
            )
        ts = float(item[0])
        if prev_t is not None and ts < prev_t:
            raise ValueError(f"{what}: times must be sorted in non-decreasing order")
        pairs.append((ts, item[1]))
        prev_t = ts
    frozen = tuple(pairs)
    dtype, shape = _samples.uniform_meta(v for _, v in frozen)
    return EventStream(_RecordedEvents(frozen), dtype=dtype, shape=shape)


@dataclass(frozen=True, eq=False)
class Behavior(Stream[T]):
    """
    Total-time stream (``dom = R``): the value-over-time kind of :class:`Stream`.

    A ``Behavior`` is a value over time. Ordinary operators act at one time:
    ``(a + b).at(t) == a.at(t) + b.at(t)``. Values may be scalars or numpy
    arrays (elementwise). A missing scalar is ``None``; missing array
    elements are masked elements of a ``numpy.ma.MaskedArray``.

    Fields:

    - ``sample``: ``t -> value``. Unchanged from earlier versions;
      ``Behavior(fn)`` keeps working.
    - ``schedule`` (optional, read-only): the sampling schedule, a
      zero-argument callable returning the sorted times at which memory
      operations (``scan``, ``prev``, ``held_for``, ...) sample this
      behavior, or ``None`` when there is no schedule. ``Behavior.hold``
      takes it from the stream's event times; ``on(...)`` sets it.
    - ``expr`` (optional, read-only): a :class:`StreamExpr`
      ``(op, operands, params)`` naming the built-in operation that made this
      behavior, or ``None`` for a behavior built from an opaque function
      (``Behavior(fn)``, ``map``, ``lift2``, ...).
    - ``dtype``, ``shape`` (optional, read-only): static metadata of one
      sample value (see :class:`Stream`), ``None`` when unknown.
      ``Behavior(fn, dtype=..., shape=...)`` declares them; they are not
      checked against the values ``fn`` returns. ``expr.dtype`` and
      ``expr.shape`` carry the same values.

    A Behavior has no single truth value: ``bool(b)`` raises ``TypeError``.
    Comparisons such as ``b == 3`` return a Behavior; hashing is by identity.
    """

    sample: Callable[[float], T]
    schedule: Optional[Schedule] = field(default=None, repr=False)
    expr: Optional[StreamExpr] = field(default=None, repr=False)
    dtype: Any = field(default=None, repr=False)
    shape: Optional[Tuple[int, ...]] = field(default=None, repr=False)
    _value_clock: Optional[_bv.EventTimes] = field(default=None, repr=False, kw_only=True)

    def __post_init__(self) -> None:
        _normalize_meta(self, "Behavior")
        expr = self.expr
        if expr is not None and (
            not _samples.same_dtype(expr.dtype, self.dtype) or expr.shape != self.shape
        ):
            object.__setattr__(self, "expr", expr._replace(dtype=self.dtype, shape=self.shape))

    def __repr__(self) -> str:
        return _stream_repr(type(self).__qualname__, "sample", self.sample, self.dtype, self.shape)

    @staticmethod
    def constant(value: T) -> "Behavior[T]":
        """
        Create a behavior that always returns the same value.

        FRP Concept: `constant` is the simplest behavior - a value that never changes.
        When sampled at any time `t`, it returns the same value.

        A constant has no sampling schedule. Combined with a scheduled
        behavior, the result keeps the other operand's schedule.

        ``dtype`` and ``shape`` come from the value: ``np.asarray(value)``
        for numbers, arrays and lists (Python ``bool``, ``int`` and
        ``float`` give bool, int64 and float64, shape ``()``), ``None`` for
        values that are not numeric (strings, dicts, ``None``).

        Example:
            gravity = Behavior.constant(9.81)
        """
        if isinstance(value, TriBool):
            value = value.to_optional()
        dtype, shape = _samples.value_meta(value)
        return Behavior(
            lambda t: value,
            expr=StreamExpr("constant", (), _params(value=value)),
            dtype=dtype,
            shape=shape,
        )

    @staticmethod
    def time() -> "Behavior[float]":
        """
        Create a behavior that returns the current sample time.

        FRP Concept: This is the identity behavior for time. When sampled at time `t`,
        it returns `t`. Useful for time-dependent computations.

        It has no sampling schedule.

        Example:
            elapsed = Behavior.time().map(lambda t: t - start_time)
        """
        return Behavior(lambda t: t, expr=StreamExpr("time", (), _params()))

    @staticmethod
    def select(control: "Behavior[bool]", true_behavior: "Behavior[T]", false_behavior: "Behavior[T]") -> "Behavior[T]":
        """
        Switch between two behaviors based on a boolean control.

        A true control selects ``true_behavior``, a false control selects
        ``false_behavior``, and a missing control gives a missing result.
        With an array control, the control and branches broadcast together
        and selection is elementwise. Missing values in the unselected
        branch do not affect the result.

        Example:
            output = Behavior.select(is_paused, frozen_value, live_value)
        """
        branches = tuple(Behavior._lift_value(value) for value in (control, true_behavior, false_behavior))
        control, true_behavior, false_behavior = branches

        def sample(t: float) -> Any:
            value = control.sample(t)
            choose_true, known = _bv.truth(value)
            if choose_true.ndim == 0:
                if not known:
                    return None
                selected = true_behavior if choose_true else false_behavior
                return _bv.norm(selected.sample(t))
            return _bv.select_value(value, true_behavior.sample(t), false_behavior.sample(t))

        dtype, shape = _bv.pointwise_meta("select", tuple(_meta(b) for b in branches), {})
        return Behavior(
            sample,
            schedule=_bv.shared_schedule(b.schedule for b in branches),
            expr=StreamExpr("select", branches, _params()),
            dtype=dtype,
            shape=shape,
        )

    @staticmethod
    def lift2(fn: Callable[[T, U], Any], b1: "Behavior[T]", b2: "Behavior[U]") -> "Behavior[Any]":
        """
        Apply a two-argument function to two behaviors pointwise.

        FRP Concept: `lift` generalizes function application to behaviors. Instead of
        applying a function to two values, we apply it to two behaviors, producing
        a new behavior whose value at time `t` is `fn(b1.at(t), b2.at(t))`.

        This is the applicative functor pattern for behaviors.

        Example:
            distance = Behavior.lift2(lambda x, y: math.sqrt(x**2 + y**2), pos_x, pos_y)
        """
        return Behavior(
            lambda t: fn(b1.at(t), b2.at(t)),
            schedule=_bv.shared_schedule((b1.schedule, b2.schedule)),
        )

    @staticmethod
    def lift3(fn: Callable[[Any, Any, Any], Any], b1: "Behavior[Any]", b2: "Behavior[Any]", b3: "Behavior[Any]") -> "Behavior[Any]":
        """
        Apply a three-argument function to three behaviors pointwise.

        FRP Concept: Same as `lift2` but for three behaviors.

        Example:
            rgb = Behavior.lift3(lambda r, g, b: (r, g, b), red, green, blue)
        """
        return Behavior(
            lambda t: fn(b1.at(t), b2.at(t), b3.at(t)),
            schedule=_bv.shared_schedule((b1.schedule, b2.schedule, b3.schedule)),
        )

    @staticmethod
    def hold(initial: T, event_stream: EventStream[T]) -> "Behavior[T]":
        """
        Create a behavior that holds the most recent event value.

        FRP Concept: `hold` converts a discrete event stream into a continuous behavior.
        The behavior starts with `initial`, and whenever an event occurs, the behavior
        "steps" to the new value and holds it until the next event.

        This is the fundamental bridge from discrete to continuous: events become
        state that persists between occurrences.

        Also known as: `stepper`, `hold`, or "zero-order hold" in signal processing.

        The result's sampling schedule is the stream's event timestamps.
        Events must be in timestamp order (as ``events()`` returns them);
        sampling uses a binary search over the timestamps. Among events with
        equal timestamps the last one wins.

        Example:
            # Track the last clicked button
            selected_button: Behavior[str] = Behavior.hold("none", button_clicks)
        """
        def held(t: float) -> T:
            events: Iterable[Tuple[float, T]] = event_stream.events()
            if not isinstance(events, _SequenceABC):
                events = list(events)
            # Number of events at or before time t; the last of them is the value.
            k = _bv.count_at_or_before(events, t)
            return events[k - 1][1] if k else initial
        dtype, shape = _samples.merge_initial(
            getattr(event_stream, "dtype", None), getattr(event_stream, "shape", None), initial
        )
        return Behavior(
            held,
            schedule=_bv.EventTimes(event_stream),
            expr=StreamExpr("hold", (), _params(initial=initial, stream=event_stream)),
            dtype=dtype,
            shape=shape,
        )

    @staticmethod
    def sampled(times: Any, values: Any, initial: Any = None) -> "Behavior[Any]":
        """
        Create a behavior from a sampled time series.

        ``times`` is a sorted 1-D sequence of sample times. ``values`` is an
        array or a sequence with the same leading length: ``values[k]`` is the
        sample at ``times[k]``. The value at time ``t`` is ``values[k]`` for
        the last ``k`` with ``times[k] <= t`` (so among equal times the last
        sample wins), and ``initial`` before the first sample. Sampling uses a
        binary search over ``times``.

        The result's sampling schedule is ``times``. Behaviors built from the
        same ``times`` object share one schedule, so memory methods work on
        expressions that combine them. ``times`` and ``values`` must not be
        changed after the call.

        Raises ``ValueError`` if ``times`` is not 1-D or not sorted, or if
        the lengths differ.

        ``dtype`` is ``values.dtype`` and ``shape`` is ``values.shape[1:]``
        (lists go through ``np.asarray``; masked arrays keep their dtype).
        A non-missing ``initial`` that does not match them makes the
        mismatched part ``None``.

        Example:
            t = [0.0, 0.5, 1.0]
            speed = Behavior.sampled(t, [0.0, 0.2, 0.1])
            moving = Behavior.sampled(t, [False, True, True])
            speed.at(0.7)   # 0.2
        """
        if isinstance(values, (list, tuple)) and any(isinstance(v, TriBool) for v in values):
            values = [v.to_optional() if isinstance(v, TriBool) else v for v in values]
        if isinstance(initial, TriBool):
            initial = initial.to_optional()
        arr, is_array = _validate_sampled_times_values(times, values, "Behavior.sampled")
        search = arr.searchsorted

        def sample(t: float) -> Any:
            k = int(search(t, side="right")) - 1
            if k < 0:
                return initial
            return _samples.out(values[k]) if is_array else values[k]

        dtype, shape = _samples.merge_initial(*_samples.sampled_meta(values), initial)
        return Behavior(
            sample,
            schedule=_bv.SampleTimes(times, arr),
            expr=StreamExpr(
                "sampled", (), _params(times=times, values=values, initial=initial)
            ),
            dtype=dtype,
            shape=shape,
        )

    def at(self, t: float) -> T:
        """Sample this behavior at time `t`."""
        return self.sample(t)

    def map(self, fn: Callable[[T], U], *, dtype: Any = None, shape: Any = None) -> "Behavior[U]":
        """
        Transform this behavior's value using a function.

        FRP Concept: `map` applies a pure function to the behavior's value at each
        sample time. The timing is unchanged; only the value is transformed.

        The result's ``dtype`` and ``shape`` are unknown (``None``) unless
        given; they are not checked against the values ``fn`` returns.

        Example:
            celsius = fahrenheit.map(lambda f: (f - 32) * 5/9)
        """
        return Behavior(
            lambda t: fn(self.sample(t)), schedule=self.schedule, dtype=dtype, shape=shape
        )

    def combine(self, other: "Behavior[U]") -> "Behavior[Tuple[T, U]]":
        """
        Pair this behavior with another, sampling both at the same time.

        FRP Concept: `combine` creates a product behavior. At any time `t`, the
        resulting behavior's value is a tuple of both input behaviors' values.

        Example:
            position = x_pos.combine(y_pos)  # Behavior[(float, float)]
        """
        return Behavior(
            lambda t: (self.sample(t), other.sample(t)),
            schedule=_bv.shared_schedule((self.schedule, other.schedule)),
        )

    def until(self, event_stream: EventStream[Any], default_value: T) -> "Behavior[T]":
        """Behavior that switches to default value when event occurs.

        The rule "``p`` holds until ``q``" is ``retriever.temporal.until``.
        """
        def until_sample(t: float) -> T:
            if event_stream.within(duration=0.001, now=t):
                return default_value
            return self.at(t)
        return Behavior(until_sample)

    def sample_at_rate(self, hz: float) -> "Behavior[T]":
        """
        Rate-limit sampling to at most `hz` by caching the last sampled value.
        """
        if hz <= 0:
            raise ValueError(f"hz must be > 0 (got {hz})")

        last_sample_time = [0.0]
        last_value: List[Optional[T]] = [None]
        period = 1.0 / hz
        lock = threading.Lock()

        def rate_limited_sample(t: float) -> T:
            with lock:
                if t - last_sample_time[0] >= period or last_value[0] is None:
                    last_value[0] = self.sample(t)
                    last_sample_time[0] = t
                # mypy: last_value[0] cannot be None here
                return last_value[0]  # type: ignore[return-value]

        return Behavior(rate_limited_sample)

    def filter_map(self, fn: Callable[[T], Optional[U]]) -> "EventStream[U]":
        """
        Convert a Behavior to an EventStream by emitting an event when `fn(value)` returns a value.
        """
        buffer: TimedBuffer[U] = TimedBuffer()
        lock = threading.Lock()

        def event_generator() -> TimedBuffer[U]:
            now = time.time()
            value = self.sample(now)
            result = fn(value)

            with lock:
                if result is not None:
                    buffer.append((now, result))
                    cutoff = now - 60.0
                    buffer[:] = TimedBuffer([(t, v) for t, v in buffer if t >= cutoff])
                return TimedBuffer(buffer)

        return EventStream(event_generator)

    # ------------------------------------------------------------------
    # Behaviors as values: operators at one time
    # ------------------------------------------------------------------
    #
    # Every operator below is pointwise: the result at time t uses only the
    # operands' values at time t. Plain values (numbers, numpy arrays, ...)
    # are lifted with Behavior.constant. Missing values follow one rule:
    # missing in, missing out, except for the three-valued `&`, `|` and the
    # reductions all() / any(), whose rules are stated on each method.
    #
    # Sampling schedule of a pointwise result: if every operand that has a
    # schedule has the same schedule, the result has it; operands without a
    # schedule (constants, Behavior.time(), opaque functions) are ignored. If
    # operands have different schedules, the result has no schedule; call
    # .on(...) to choose one.

    def on(self, schedule: Any) -> "Behavior[T]":
        """
        Return the same behavior with an explicit sampling schedule.

        ``schedule`` may be:

        - a sequence of times (sorted on entry),
        - a zero-argument callable returning a sorted sequence of times
          (or ``None`` when unknown),
        - a ``Behavior`` (its schedule is borrowed; it must have one),
        - an ``EventStream`` (its event timestamps),
        - ``None`` (no schedule).

        Values are unchanged: ``b.on(s).at(t) == b.at(t)``.

        Example:
            gate = (temperature > 30.0).on(temperature_events)
        """
        sched: Optional[Schedule]
        if schedule is None:
            sched = None
        elif isinstance(schedule, Behavior):
            if schedule.schedule is None:
                raise ValueError(
                    "Behavior.on(behavior): that behavior has no sampling schedule to borrow"
                )
            sched = schedule.schedule
        elif isinstance(schedule, EventStream):
            sched = _bv.EventTimes(schedule)
        elif callable(schedule):
            # callable() cannot check the signature; on() takes it as the documented Schedule.
            sched = cast(Schedule, schedule)
        elif isinstance(schedule, Iterable):
            sched = _bv.FixedTimes(schedule)
        else:
            raise TypeError(
                "Behavior.on() takes a sequence of times, a zero-argument callable, "
                f"a Behavior or an EventStream (got {type(schedule).__name__})"
            )
        return Behavior(
            self.sample,
            schedule=sched,
            expr=StreamExpr("on", (self,), _params(schedule=sched)),
            dtype=self.dtype,
            shape=self.shape,
        )

    @staticmethod
    def _lift_value(value: Any) -> "Behavior[Any]":
        return value if isinstance(value, Behavior) else Behavior.constant(value)

    @staticmethod
    def _pointwise(
        op: str,
        fn: Callable[..., Any],
        operands: Sequence[Any],
        **params: Any,
    ) -> "Behavior[Any]":
        bs = tuple(Behavior._lift_value(o) for o in operands)
        samplers = tuple(b.sample for b in bs)
        dtype, shape = _bv.pointwise_meta(op, tuple(_meta(b) for b in bs), params)
        # A scalar int result outside the reported int dtype raises
        # OverflowError (see _bv.check_int_result); the check is inlined for
        # one and two operands.
        bounds = _bv.int_result_bounds(op, dtype, shape)
        if bounds is not None and len(samplers) in (1, 2):
            lo, hi = bounds
            overflow = _bv.int_overflow
            if len(samplers) == 1:
                (s0,) = samplers

                def sample(t: float) -> Any:
                    r = fn(s0(t))
                    if type(r) is int and not lo <= r <= hi:
                        overflow(op, r, dtype)
                    return r
            else:
                s0, s1 = samplers

                def sample(t: float) -> Any:
                    r = fn(s0(t), s1(t))
                    if type(r) is int and not lo <= r <= hi:
                        overflow(op, r, dtype)
                    return r
        elif len(samplers) == 1:
            (s0,) = samplers

            def sample(t: float) -> Any:
                return fn(s0(t))
        elif len(samplers) == 2:
            s0, s1 = samplers

            def sample(t: float) -> Any:
                return fn(s0(t), s1(t))
        else:
            fn = _bv.check_int_result(op, fn, dtype, shape)


            def sample(t: float) -> Any:
                return fn(*(s(t) for s in samplers))

        return Behavior(
            sample,
            schedule=_bv.shared_schedule(b.schedule for b in bs),
            expr=StreamExpr(op, bs, _params(**params)),
            dtype=dtype,
            shape=shape,
        )

    def _binary(self, op: str, fn: Callable[[Any, Any], Any], other: Any, reflected: bool = False) -> "Stream[Any]":
        return self._stream_binary(op, fn, other, reflected=reflected)

    if TYPE_CHECKING:
        # Static return types of the Stream operators, for type checkers only
        # (this block does not run; the runtime methods are Stream's): with an
        # EventStream operand the result is an EventStream, with a Behavior,
        # number, numpy value, list or tuple it is a Behavior, so
        # ``(b >= 180.0).held_for(120.0)`` type-checks.

        @overload
        def __add__(self, other: EventStream[Any]) -> EventStream[Any]: ...
        @overload
        def __add__(self, other: _BehaviorOperand) -> Behavior[Any]: ...
        @overload
        def __add__(self, other: Any) -> Stream[Any]: ...
        def __add__(self, other: Any) -> Stream[Any]:
            raise NotImplementedError

        @overload
        def __radd__(self, other: EventStream[Any]) -> EventStream[Any]: ...
        @overload
        def __radd__(self, other: _BehaviorOperand) -> Behavior[Any]: ...
        @overload
        def __radd__(self, other: Any) -> Stream[Any]: ...
        def __radd__(self, other: Any) -> Stream[Any]:
            raise NotImplementedError

        @overload
        def __sub__(self, other: EventStream[Any]) -> EventStream[Any]: ...
        @overload
        def __sub__(self, other: _BehaviorOperand) -> Behavior[Any]: ...
        @overload
        def __sub__(self, other: Any) -> Stream[Any]: ...
        def __sub__(self, other: Any) -> Stream[Any]:
            raise NotImplementedError

        @overload
        def __rsub__(self, other: EventStream[Any]) -> EventStream[Any]: ...
        @overload
        def __rsub__(self, other: _BehaviorOperand) -> Behavior[Any]: ...
        @overload
        def __rsub__(self, other: Any) -> Stream[Any]: ...
        def __rsub__(self, other: Any) -> Stream[Any]:
            raise NotImplementedError

        @overload
        def __mul__(self, other: EventStream[Any]) -> EventStream[Any]: ...
        @overload
        def __mul__(self, other: _BehaviorOperand) -> Behavior[Any]: ...
        @overload
        def __mul__(self, other: Any) -> Stream[Any]: ...
        def __mul__(self, other: Any) -> Stream[Any]:
            raise NotImplementedError

        @overload
        def __rmul__(self, other: EventStream[Any]) -> EventStream[Any]: ...
        @overload
        def __rmul__(self, other: _BehaviorOperand) -> Behavior[Any]: ...
        @overload
        def __rmul__(self, other: Any) -> Stream[Any]: ...
        def __rmul__(self, other: Any) -> Stream[Any]:
            raise NotImplementedError

        @overload
        def __truediv__(self, other: EventStream[Any]) -> EventStream[Any]: ...
        @overload
        def __truediv__(self, other: _BehaviorOperand) -> Behavior[Any]: ...
        @overload
        def __truediv__(self, other: Any) -> Stream[Any]: ...
        def __truediv__(self, other: Any) -> Stream[Any]:
            raise NotImplementedError

        @overload
        def __rtruediv__(self, other: EventStream[Any]) -> EventStream[Any]: ...
        @overload
        def __rtruediv__(self, other: _BehaviorOperand) -> Behavior[Any]: ...
        @overload
        def __rtruediv__(self, other: Any) -> Stream[Any]: ...
        def __rtruediv__(self, other: Any) -> Stream[Any]:
            raise NotImplementedError

        @overload
        def __lt__(self, other: EventStream[Any]) -> EventStream[Any]: ...
        @overload
        def __lt__(self, other: _BehaviorOperand) -> Behavior[Any]: ...
        @overload
        def __lt__(self, other: Any) -> Stream[Any]: ...
        def __lt__(self, other: Any) -> Stream[Any]:
            raise NotImplementedError

        @overload
        def __le__(self, other: EventStream[Any]) -> EventStream[Any]: ...
        @overload
        def __le__(self, other: _BehaviorOperand) -> Behavior[Any]: ...
        @overload
        def __le__(self, other: Any) -> Stream[Any]: ...
        def __le__(self, other: Any) -> Stream[Any]:
            raise NotImplementedError

        @overload
        def __gt__(self, other: EventStream[Any]) -> EventStream[Any]: ...
        @overload
        def __gt__(self, other: _BehaviorOperand) -> Behavior[Any]: ...
        @overload
        def __gt__(self, other: Any) -> Stream[Any]: ...
        def __gt__(self, other: Any) -> Stream[Any]:
            raise NotImplementedError

        @overload
        def __ge__(self, other: EventStream[Any]) -> EventStream[Any]: ...
        @overload
        def __ge__(self, other: _BehaviorOperand) -> Behavior[Any]: ...
        @overload
        def __ge__(self, other: Any) -> Stream[Any]: ...
        def __ge__(self, other: Any) -> Stream[Any]:
            raise NotImplementedError

        @overload
        def eq(self, other: EventStream[Any]) -> EventStream[Any]: ...
        @overload
        def eq(self, other: _BehaviorOperand) -> Behavior[Any]: ...
        @overload
        def eq(self, other: Any) -> Stream[Any]: ...
        def eq(self, other: Any) -> Stream[Any]:
            raise NotImplementedError

        @overload
        def ne(self, other: EventStream[Any]) -> EventStream[Any]: ...
        @overload
        def ne(self, other: _BehaviorOperand) -> Behavior[Any]: ...
        @overload
        def ne(self, other: Any) -> Stream[Any]: ...
        def ne(self, other: Any) -> Stream[Any]:
            raise NotImplementedError

        @overload
        def __and__(self, other: EventStream[Any]) -> EventStream[Any]: ...
        @overload
        def __and__(self, other: _BehaviorOperand) -> Behavior[Any]: ...
        @overload
        def __and__(self, other: Any) -> Stream[Any]: ...
        def __and__(self, other: Any) -> Stream[Any]:
            raise NotImplementedError

        @overload
        def __rand__(self, other: EventStream[Any]) -> EventStream[Any]: ...
        @overload
        def __rand__(self, other: _BehaviorOperand) -> Behavior[Any]: ...
        @overload
        def __rand__(self, other: Any) -> Stream[Any]: ...
        def __rand__(self, other: Any) -> Stream[Any]:
            raise NotImplementedError

        @overload
        def __or__(self, other: EventStream[Any]) -> EventStream[Any]: ...
        @overload
        def __or__(self, other: _BehaviorOperand) -> Behavior[Any]: ...
        @overload
        def __or__(self, other: Any) -> Stream[Any]: ...
        def __or__(self, other: Any) -> Stream[Any]:
            raise NotImplementedError

        @overload
        def __ror__(self, other: EventStream[Any]) -> EventStream[Any]: ...
        @overload
        def __ror__(self, other: _BehaviorOperand) -> Behavior[Any]: ...
        @overload
        def __ror__(self, other: Any) -> Stream[Any]: ...
        def __ror__(self, other: Any) -> Stream[Any]:
            raise NotImplementedError

    def __neg__(self) -> "Behavior[Any]":
        return Behavior._pointwise("neg", lambda v: _bv.unop(operator.neg, v), (self,))

    def __abs__(self) -> "Behavior[Any]":
        return Behavior._pointwise("abs", lambda v: _bv.unop(operator.abs, v), (self,))

    # Comparisons -----------------------------------------------------

    @overload  # type: ignore[override]
    def __eq__(self, other: EventStream[Any]) -> EventStream[Any]: ...
    @overload
    def __eq__(self, other: _BehaviorOperand) -> Behavior[Any]: ...
    @overload
    def __eq__(self, other: Any) -> Stream[Any]: ...
    def __eq__(self, other: Any) -> "Stream[Any]":  # type: ignore[override]
        return self._binary("eq", operator.eq, other)

    @overload  # type: ignore[override]
    def __ne__(self, other: EventStream[Any]) -> EventStream[Any]: ...
    @overload
    def __ne__(self, other: _BehaviorOperand) -> Behavior[Any]: ...
    @overload
    def __ne__(self, other: Any) -> Stream[Any]: ...
    def __ne__(self, other: Any) -> "Stream[Any]":  # type: ignore[override]
        return self._binary("ne", operator.ne, other)

    def __hash__(self) -> int:
        return object.__hash__(self)

    # Three-valued boolean logic --------------------------------------

    def __rshift__(self, other: Any) -> "Behavior[Any]":
        """``~self | other`` for two flags. The same as ``retriever.temporal.implies``."""
        return ~_flag("implies", self) | _flag("implies", other)

    def __rrshift__(self, other: Any) -> "Behavior[Any]":
        return Behavior._lift_value(other) >> self

    def __invert__(self) -> "Behavior[Any]":
        """Elementwise not; missing stays missing."""
        return Behavior._pointwise("not", _bv.not3, (self,))

    def __bool__(self) -> bool:
        raise TypeError(
            "A Behavior has no single truth value: it is a value over time. "
            "Sample it with .at(t), or combine Behaviors with &, | and ~ instead of "
            "and, or and not."
        )

    def __iter__(self) -> Any:
        raise TypeError(
            "A Behavior is not iterable. Sample it with .at(t) and iterate over the value."
        )

    # Indexing --------------------------------------------------------

    def __getitem__(self, key: Any) -> "Behavior[Any]":
        """
        Index the value at each time: ``b[i]``, ``b[a:b]``, ``b["name"]``.

        A tuple key made of ints, slices and ``Ellipsis`` (``b[:, 0:3]``,
        ``b[..., 2]``) is passed to numpy indexing as it is.

        If ``key`` is a Behavior, it is sampled at the same time. A boolean
        array key (static or a Behavior of bool arrays) is a mask: the result
        at time t is the value at t filtered by the mask at t, so its length
        can change over time. A missing value, a missing key, or a mask with
        a missing element gives a missing result.
        """
        if isinstance(key, Behavior):
            return Behavior._pointwise(
                "getitem", lambda v, k: _bv.index(v, k, True), (self, key)
            )
        return Behavior._pointwise(
            "getitem", lambda v: _bv.index(v, key, False), (self,), key=key
        )

    # Reductions over the item axis -----------------------------------

    def all(self, axis: Optional[int] = 0) -> "Behavior[Any]":
        """
        True when every element is True, over the item axis (axis 0).

        Three-valued: False if any element is False; otherwise missing if any
        element is missing; otherwise True. ``all()`` of an empty array is True.
        A scalar is one item.
        """
        return Behavior._pointwise("all", lambda v: _bv.reduce_all(v, axis), (self,), axis=axis)

    def count(self) -> "Behavior[Any]":
        """Count true entries of a boolean item mask. Missing entries give a missing count."""
        return (self & True).sum()

    def each(self, expr: "Behavior[Any]") -> "Behavior[Any]":
        """Require expr for every selected item. An empty selection is true.

        An unknown selection yields missing. Selected predicates use the
        three-valued logic of all(); unselected predicates are ignored.
        """
        selected = self & True
        return ~selected.any(axis=None) | (expr & True)[selected].all()

    def any(self, axis: Optional[int] = 0) -> "Behavior[Any]":
        """
        True when some element is True, over the item axis (axis 0).

        Three-valued: True if any element is True; otherwise missing if any
        element is missing; otherwise False. ``any()`` of an empty array is False.
        """
        return Behavior._pointwise("any", lambda v: _bv.reduce_any(v, axis), (self,), axis=axis)

    def _reduce_num(self, kind: str, axis: Optional[int]) -> "Behavior[Any]":
        return Behavior._pointwise(
            kind, lambda v: _bv.reduce_num(kind, v, axis), (self,), axis=axis
        )

    def sum(self, axis: Optional[int] = 0) -> "Behavior[Any]":
        """Sum over the item axis. Missing if any element is missing. Empty: 0."""
        return self._reduce_num("sum", axis)

    def max(self, axis: Optional[int] = 0) -> "Behavior[Any]":
        """Maximum over the item axis. Missing if any element is missing. Empty: NaN."""
        return self._reduce_num("max", axis)

    def min(self, axis: Optional[int] = 0) -> "Behavior[Any]":
        """Minimum over the item axis. Missing if any element is missing. Empty: NaN."""
        return self._reduce_num("min", axis)

    def mean(self, axis: Optional[int] = 0) -> "Behavior[Any]":
        """Mean over the item axis. Missing if any element is missing. Empty: NaN (no warning)."""
        return self._reduce_num("mean", axis)

    def norm(self, axis: Optional[int] = 0) -> "Behavior[Any]":
        """Euclidean norm over the item axis. Missing if any element is missing. Empty: 0.0."""
        return self._reduce_num("norm", axis)

    # Ranges, stacking, missing values --------------------------------

    def between(self, lo: Any = None, hi: Any = None, tol: float = 0.0) -> "Behavior[Any]":
        """
        ``(x >= lo - tol) & (x <= hi + tol)``, elementwise.

        A ``None`` bound is open. ``lo`` and ``hi`` may be numbers, arrays or
        Behaviors. A missing value gives a missing result.
        """
        operands: List[Any] = [self]
        if lo is not None:
            operands.append(lo)
        if hi is not None:
            operands.append(hi)
        has_lo, has_hi = lo is not None, hi is not None

        def value_fn(x: Any, *bounds: Any) -> Any:
            x = _bv.norm(x)
            if x is None:
                return None
            result = _bv.known_true(x)
            i = 0
            if has_lo:
                low = _bv.binop(operator.sub, bounds[i], tol)
                result = _bv.and3(result, _bv.binop(operator.ge, x, low))
                i += 1
            if has_hi:
                high = _bv.binop(operator.add, bounds[i], tol)
                result = _bv.and3(result, _bv.binop(operator.le, x, high))
            return result

        return Behavior._pointwise(
            "between", value_fn, operands, tol=tol, has_lo=has_lo, has_hi=has_hi
        )

    @classmethod
    def stack(
        cls,
        items: Union[Sequence[Any], Mapping[str, Any]],
        *,
        shape: Optional[Union[int, Tuple[int, ...]]] = None,
        missing: str = "none",
    ) -> "Behavior[Any]":
        """
        Stack Behaviors on a new first axis.

        Items whose values are scalars give a 1-D numpy array. Items whose
        values are arrays of one shape ``S`` give an array of shape
        ``(len(items),) + S``: row ``i`` is item ``i``. When ``shape`` is
        given and all items are missing, returns a fully masked array of shape
        ``(len(items),) + tuple(shape)`` instead of collapsing to 1-D.
        ``shape`` is an int or a sequence of ints (numpy integers included).
        With ``missing="any"``, if any item is missing or has any masked or
        NaN element, the result is ``None``.

        When every item's ``dtype`` is known, the result is cast to their
        common dtype (``np.result_type``), as a tensor stack is: two float32
        scalar Behaviors give a float32 array although each sample is a
        Python float.

        ``items`` is a sequence, or a dict whose insertion order gives the
        element order. Plain values are lifted to constants.
        """
        if missing not in ("none", "any"):
            raise ValueError(f'Behavior.stack: missing must be "none" or "any" (got {missing!r})')
        target_shape = _bv.stack_shape(shape)
        if isinstance(items, _MappingABC):
            names: Optional[Tuple[str, ...]] = tuple(items.keys())
            values = [Behavior._lift_value(v) for v in items.values()]
        else:
            names = None
            values = [Behavior._lift_value(v) for v in items]
        # Like a tensor stack, the result has the items' common dtype, and
        # rows of the items' static shape when every item is missing.
        metas = tuple(_meta(v) for v in values)
        dtype, _ = _bv.stack_meta(metas, target_shape)
        shapes = {m.shape for m in metas}
        item_shape = next(iter(shapes)) if len(shapes) == 1 else None

        def value_fn(*vs: Any) -> Any:
            return _bv.stack(
                vs, shape=target_shape, missing=missing, dtype=dtype, item_shape=item_shape
            )

        return Behavior._pointwise(
            "stack",
            value_fn,
            values,
            names=names,
            shape=target_shape,
            missing=missing,
        )

    def is_set(self) -> "Behavior[Any]":
        """Elementwise: the value is not missing (``None`` or masked) and not NaN."""
        return Behavior._pointwise("is_set", _bv.is_set, (self,))

    def is_missing(self) -> "Behavior[Any]":
        """Elementwise complement of :meth:`is_set`: missing (``None`` or masked) or NaN."""
        return Behavior._pointwise("is_missing", _bv.is_missing, (self,))

    def default(self, value: Any) -> "Behavior[Any]":
        """
        Replace missing elements (where :meth:`is_missing` is True) with ``value``.

        Like a tensor fill, the fill takes the value's static ``dtype`` and
        ``shape`` when they are known: a fill that holds in the dtype is cast
        to it (``0`` becomes ``0.0`` on a float stream), and a wholly missing
        array value gives the fill broadcast to the value's shape (with
        shape ``(3,)``, ``default(0.0)`` gives ``array([0., 0., 0.])``).
        Otherwise the fill is returned as it is.
        """
        fill = Behavior._lift_value(value)
        dtype, shape = _bv.default_meta(_meta(self), _meta(fill))

        def value_fn(v: Any, f: Any) -> Any:
            return _bv.default(v, f, dtype, shape)

        return Behavior._pointwise("default", value_fn, (self, fill))

    def single(self) -> "Behavior[Any]":
        """
        The one element (or row) of an array value whose first axis has
        length exactly one; missing otherwise.

        A missing value, a scalar value, an empty array and an array with
        two or more rows all give missing. So ``b[mask].single()`` is "the
        one selected item, or missing unless exactly one is selected".

        Example:
            names = Behavior.constant(np.array([10.0, 20.0, 30.0]))
            names[names > 25.0].single().at(0.0)   # 30.0
            names[names > 15.0].single().at(0.0)   # None: two selected
        """
        return Behavior._pointwise("single", _bv.single, (self,))

    @overload
    def maximum(self, other: EventStream[Any]) -> EventStream[Any]: ...
    @overload
    def maximum(self, other: _BehaviorOperand) -> Behavior[Any]: ...
    @overload
    def maximum(self, other: Any) -> Stream[Any]: ...
    def maximum(self, other: Any) -> "Stream[Any]":
        """Elementwise maximum with ``other``; missing in, missing out (as for arithmetic)."""
        return self._binary("maximum", _bv.maximum, other)

    @overload
    def minimum(self, other: EventStream[Any]) -> EventStream[Any]: ...
    @overload
    def minimum(self, other: _BehaviorOperand) -> Behavior[Any]: ...
    @overload
    def minimum(self, other: Any) -> Stream[Any]: ...
    def minimum(self, other: Any) -> "Stream[Any]":
        """Elementwise minimum with ``other``; missing in, missing out (as for arithmetic)."""
        return self._binary("minimum", _bv.minimum, other)

    def clip(self, lo: Any = None, hi: Any = None) -> "Behavior[Any]":
        """
        Elementwise ``min(max(x, lo), hi)``.

        A ``None`` bound is open. ``lo`` and ``hi`` may be numbers, arrays or
        Behaviors. Missing values follow the arithmetic rule: a missing
        value or a missing bound gives a missing result (elementwise).
        """
        operands: List[Any] = [self]
        if lo is not None:
            operands.append(lo)
        if hi is not None:
            operands.append(hi)
        has_lo, has_hi = lo is not None, hi is not None
        value_fn = functools.partial(_bv.clip_value, has_lo=has_lo, has_hi=has_hi)
        return Behavior._pointwise("clip", value_fn, operands, has_lo=has_lo, has_hi=has_hi)

    def apply(
        self,
        fn: Callable[..., Any],
        *others: Any,
        pass_missing: bool = False,
        missing: str = "none",
        dtype: Any = None,
        shape: Any = None,
    ) -> "Behavior[Any]":
        """
        Apply a function pointwise: the value at ``t`` is
        ``fn(self.at(t), *(o.at(t) for o in others))``.

        Like ``lift2`` and ``lift3``, but the result records its operands:
        ``expr`` is ``("apply", (self, *others), {"fn": fn, "pass_missing": ...})``,
        so an expression built with ``apply`` can still be inspected below
        it. ``others`` may be Behaviors or plain values.

        Missing values, chosen with ``missing``:

        - ``missing="none"`` (the default): if any operand value is wholly
          missing (``None``), the result is ``None`` and ``fn`` is not
          called. An array with some masked or NaN elements is not missing
          and is passed to ``fn``.
        - ``missing="any"``: if any operand value is missing or has any
          masked or NaN element (where :meth:`is_missing` is True), the
          result is ``None`` and ``fn`` is not called.

        With ``pass_missing=True``, ``fn`` is called with every value,
        including ``None``, and decides itself; it cannot be combined with
        ``missing="any"``. numpy scalars in the result become Python scalars.

        NaN is missing: ``fn`` gets a NaN scalar as ``None`` and the NaN
        elements of an array as masked elements (a ``numpy.ma.MaskedArray``).
        ``numpy.ma`` reductions inside ``fn`` (``a.sum()``, ``np.mean(a)``)
        skip masked elements, so they return a known value where the
        built-in ``.sum()`` or ``.mean()`` returns missing. Use
        ``missing="any"`` to keep "missing if any element is missing".

        Sampling schedule: the same rule as the other pointwise operations.

        The result's ``dtype`` and ``shape`` are unknown (``None``) unless
        given with ``dtype=`` / ``shape=``; they are not checked against the
        values ``fn`` returns.

        Example:
            angle = heading.apply(math.degrees)
            dist = a.apply(lambda p, q: math.dist(p, q), b)
            centre = points.apply(lambda p: p.mean(axis=0), missing="any")
        """
        if missing not in ("none", "any"):
            raise ValueError(f'Behavior.apply: missing must be "none" or "any" (got {missing!r})')
        if pass_missing and missing == "any":
            raise ValueError('Behavior.apply: pass_missing=True cannot be combined with missing="any"')
        masked = np_module().ma.masked
        any_missing = missing == "any"

        def value_fn(*values: Any) -> Any:
            values = tuple(_bv.nan_as_missing(v) for v in values)
            if any_missing:
                for v in values:
                    if _bv.has_missing(v):
                        return None
            elif not pass_missing:
                for v in values:
                    if v is None or v is masked:
                        return None
            return _samples.out(fn(*values))

        b = Behavior._pointwise("apply", value_fn, (self, *others))
        assert b.expr is not None  # _pointwise always records its StreamExpr
        return Behavior(
            b.sample,
            schedule=b.schedule,
            expr=StreamExpr(
                "apply",
                b.expr.operands,
                _params(fn=fn, pass_missing=pass_missing, missing=missing),
            ),
            dtype=dtype,
            shape=shape,
        )

    # ------------------------------------------------------------------
    # Memory: one time-aware fold over the sampling schedule
    # ------------------------------------------------------------------
    #
    # Memory methods sample this behavior at the times of its sampling
    # schedule (equal times are sampled once) and fold over the samples
    # with time <= t. Between scheduled times the value is the one after the
    # last scheduled time <= t. Before the first scheduled time the value is
    # the declared initial value, else missing (None). Each one keeps an
    # incremental cache, so sampling in order and sampling late give the
    # same answer.

    def _require_schedule(self, op: str) -> Schedule:
        if self.schedule is None:
            raise ValueError(
                f"Behavior.{op} needs a sampling schedule, and this behavior has none. "
                "Constants, Behavior.time(), opaque functions and behaviors combined from "
                "operands with different schedules have no schedule. Call "
                ".on(times | stream | behavior) to choose one."
            )
        return self.schedule

    def _with_reset(self, op: str, reset: Optional["Behavior[Any]"]) -> "Behavior[Any]":
        if reset is None:
            return self
        pair = Behavior._pointwise("pair", lambda v, r: (v, r), (self, reset))
        if pair.schedule is None and self.schedule is not None:
            raise ValueError(
                f"Behavior.{op}: the behavior and `reset` have different sampling schedules. "
                "Call .on(...) on one of them to use the other's schedule."
            )
        return pair

    def _scheduled_fold(
        self,
        op: str,
        start: Callable[[], Any],
        step: Callable[[Any, float, float, Any], Any],
        project: Optional[Callable[[Any], Any]],
        operands: Tuple["Behavior[Any]", ...],
        params: Mapping[str, Any],
        dtype: Any = None,
        shape: Optional[Tuple[int, ...]] = None,
    ) -> "Behavior[Any]":
        sched = self._require_schedule(op)
        sample = self.sample

        def tf_step(acc: Any, t: float, prev: Optional[float]) -> Any:
            dt = 0.0 if prev is None else t - prev
            return step(acc, t, dt, sample(t))

        tf = _bv.TimeFold(
            sched, key=_identity, start=start, step=tf_step, dedupe=True, what=f"Behavior.{op}"
        )
        if op in _GATE_FOLDS and shape:
            # Before the gate's first non-missing sample the state is a scalar
            # (False or 0.0 for every element); give it the gate's shape.
            base, full_shape = project, shape

            def gate_project(a: Any) -> Any:
                v = a if base is None else base(a)
                return _bv.fill_shape(v, full_shape)

            project = gate_project

        if project is None:
            sample_fn = tf.acc_at
        else:
            proj = project

            def sample_fn(t: float) -> Any:
                return proj(tf.acc_at(t))

        return Behavior(
            sample_fn,
            schedule=sched,
            expr=StreamExpr(op, operands, MappingProxyType(dict(params))),
            dtype=dtype,
            shape=shape,
            _value_clock=sched if isinstance(sched, _bv.EventTimes) else None,
        )

    def scan(self, initial: U, fn: Callable[[U, float, float, Any], U]) -> "Behavior[U]":
        """
        Fold this behavior over its sampling schedule.

        At each scheduled time ``s <= t`` (in order, equal times once):
        ``acc = fn(acc, s, dt, self.at(s))``, where ``dt`` is the time since
        the previous scheduled time (0.0 at the first). The value at ``t`` is
        ``acc`` after the last scheduled time ``<= t``; before the first it is
        ``initial``. ``fn`` should return a new accumulator, not mutate it.

        Missing values: ``fn`` receives the value with the NaN rule applied,
        as ``apply`` does: a missing or NaN scalar is ``None``, and NaN
        elements of an array are masked.

        Raises ``ValueError`` if this behavior has no sampling schedule
        (call ``.on(...)`` first).

        Example:
            # Seconds spent above 30 degrees
            hot_s = temperature.scan(0.0, lambda acc, t, dt, v: acc + (dt if v > 30 else 0.0))
        """
        def step(acc: Any, t: float, dt: float, v: Any) -> Any:
            return fn(acc, t, dt, _bv.nan_as_missing(v))

        return self._scheduled_fold(
            "scan",
            start=lambda: initial,
            step=step,
            project=None,
            operands=(self,),
            params={"initial": initial, "fn": fn},
        )

    def prev(self, initial: Any = None) -> "Behavior[Any]":
        """
        The value at the previous scheduled time.

        At the first scheduled time, and before it, the value is ``initial``
        (default ``None``, i.e. missing).
        """

        def step(acc: Any, t: float, dt: float, v: Any) -> Any:
            return (initial if acc is _START else acc[1], v)

        def project(acc: Any) -> Any:
            return initial if acc is _START else acc[0]

        return self._scheduled_fold(
            "prev",
            lambda: _START,
            step,
            project,
            (self,),
            {"initial": initial},
            *_samples.merge_initial(self.dtype, self.shape, initial),
        )

    def frozen_after(self, T: float, origin: float = 0.0) -> "Behavior[T]":
        """
        The value at ``min(t, origin + T)``.

        ``T`` is relative to the run's reset origin ``origin``. The value is
        sampled from this behavior at that exact time, which need not be on the
        sampling schedule. No fold is involved; the schedule is unchanged.
        """
        cutoff = origin + T
        sample = self.sample
        return Behavior(
            lambda t: sample(min(t, cutoff)),
            schedule=self.schedule,
            expr=StreamExpr("frozen_after", (self,), _params(T=T, origin=origin)),
            dtype=self.dtype,
            shape=self.shape,
        )

    def captured_at(
        self,
        T: float,
        origin: float = 0.0,
        eps: float = 0.0,
        *,
        skip_missing: bool = False,
    ) -> "Behavior[Any]":
        """
        The value at the first scheduled time at or after ``origin + T - eps``,
        kept from then on.

        Let ``s`` be the first scheduled time with ``s >= origin + T - eps``.
        Before ``s`` (and when there is no such time yet) the value is
        missing (``None``); from ``s`` on it is this behavior's value at
        ``s``. ``frozen_after`` gives the value at ``origin + T`` itself;
        ``captured_at`` waits for the first scheduled sample at or after it.
        ``eps`` lets a sample just before ``origin + T`` count.

        When ``skip_missing=True``, skips scheduled times whose value is wholly
        missing and captures the first scheduled time ``>= origin + T - eps``
        with a present value instead of locking onto ``None``. Wholly missing
        follows :meth:`is_missing`: ``None``, a NaN scalar, or an array whose
        every element is masked or NaN. An array with some present elements
        is captured as it is.

        In a Torch step program, the capture slot keeps its first dtype and
        shape. Batched rows share this dtype, so later captures cast to it.
        With ``skip_missing=True``, a column passed as ``None`` leaves the
        slot unset. Keep tensor sample shapes and dtypes consistent across
        wholly masked ticks, where only the device knows that no row captured.

        Raises ``ValueError`` if this behavior has no sampling schedule.

        Example:
            temp_at_2s = temperature.captured_at(2.0)   # first reading at or after 2.0
        """
        sched = self._require_schedule("captured_at")
        cutoff = origin + T - eps
        sample = self.sample
        np = np_module()

        def captured(t: float) -> Any:
            times = sched()
            if times is None:
                raise ValueError("Behavior.captured_at: the sampling schedule returned None (unknown)")
            if isinstance(times, np.ndarray):
                k = int(np.searchsorted(times, cutoff, side="left"))
            else:
                k = bisect.bisect_left(times, cutoff)
            n = len(times)
            if not skip_missing:
                if k >= n:
                    return None
                s = times[k]
                if s > t:
                    return None
                return sample(s)
            while k < n:
                s = times[k]
                if s > t:
                    return None
                val = sample(s)
                if not _bv.is_wholly_missing(val):
                    return val
                k += 1
                while k < n and times[k] == s:
                    k += 1
            return None

        params = (
            _params(T=T, origin=origin, eps=eps, skip_missing=True)
            if skip_missing
            else _params(T=T, origin=origin, eps=eps)
        )
        return Behavior(
            captured,
            schedule=sched,
            expr=StreamExpr("captured_at", (self,), params),
            dtype=self.dtype,
            shape=self.shape,
            _value_clock=sched if isinstance(sched, _bv.EventTimes) else None,
        )

    def last_when(self, gate: "Behavior[Any]", initial: Any = None) -> "Behavior[Any]":
        """
        Sample and hold: the value of this behavior at the last scheduled time
        at which ``gate`` was True.

        At each scheduled time where ``gate`` is True, the value of this
        behavior at that time is stored (also when that value is missing).
        Before the first such time the value is ``initial`` (default
        ``None``, i.e. missing). A False or missing gate does not sample.
        ``gate`` must be a scalar bool Behavior on the same schedule as this
        behavior (or with no schedule of its own); it raises ``TypeError``
        for an array gate.

        Raises ``ValueError`` if there is no sampling schedule, or if this
        behavior and ``gate`` have different schedules.

        Example:
            # Position of the item at the last time it was released
            drop_pos = position.last_when(released)
        """
        pair = Behavior._pointwise("pair", lambda v, g: (v, g), (self, gate))
        if pair.schedule is None and self.schedule is not None:
            raise ValueError(
                "Behavior.last_when: the behavior and `gate` have different sampling schedules. "
                "Call .on(...) on one of them to use the other's schedule."
            )

        def step(acc: Any, t: float, dt: float, value: Any) -> Any:
            v, g = value
            return v if _bv.truth_scalar(g, "Behavior.last_when") else acc

        return pair._scheduled_fold(
            "last_when",
            lambda: initial,
            step,
            None,
            (self, gate),
            {"initial": initial},
            *_samples.merge_initial(self.dtype, self.shape, initial),
        )

    def running_max(self) -> "Behavior[Any]":
        """
        Elementwise maximum over the scheduled samples with time ``<= t``.

        Missing samples (and missing elements) are ignored. Missing before
        the first non-missing sample.
        """
        return self._scheduled_fold(
            "running_max",
            lambda: None,
            lambda acc, t, dt, v: _bv.running_extreme("max", acc, v),
            None,
            (self,),
            {},
            self.dtype,
            self.shape,
        )

    def running_min(self) -> "Behavior[Any]":
        """
        Elementwise minimum over the scheduled samples with time ``<= t``.

        Missing samples (and missing elements) are ignored. Missing before
        the first non-missing sample.
        """
        return self._scheduled_fold(
            "running_min",
            lambda: None,
            lambda acc, t, dt, v: _bv.running_extreme("min", acc, v),
            None,
            (self,),
            {},
            self.dtype,
            self.shape,
        )

    def margin_above(self, bound: Any) -> "Behavior[Any]":
        """Signed margin ``self - bound``; missing/NaN stays missing/masked.

        The result is numeric, and float64 for integers. Compare it with zero using ``>=`` to obtain
        a Boolean predicate that includes the boundary.
        """
        return Behavior._pointwise(
            "margin_above",
            _bv.margin_above_value,
            (self, bound),
        )

    def margin_below(self, bound: Any) -> "Behavior[Any]":
        """Signed margin ``bound - self``; missing/NaN stays missing/masked.

        The result is numeric, and float64 for integers. Compare it with zero using ``>=`` to obtain
        a Boolean predicate that includes the boundary.
        """
        return Behavior._pointwise(
            "margin_below",
            _bv.margin_below_value,
            (self, bound),
        )

    def band_margin(
        self,
        lo: Any = None,
        hi: Any = None,
        tol: Any = 0.0,
    ) -> "Behavior[Any]":
        """Signed margin to the band ``[lo - tol, hi + tol]``.

        With both bounds this is the smaller of the two margins, which is
        missing if a reading or a bound is missing. A bound with a tolerance is
        calculated in floats.
        """
        if lo is None and hi is None:
            raise ValueError("Behavior.band_margin requires at least one of lo or hi")
        exact = tol is None or isinstance(tol, numbers.Real) and tol == 0
        parts = []
        if lo is not None:
            parts.append(self.margin_above(lo if exact else Behavior._lift_value(lo) * 1.0 - tol))
        if hi is not None:
            parts.append(self.margin_below(hi if exact else Behavior._lift_value(hi) * 1.0 + tol))
        return functools.reduce(Behavior.minimum, parts)

    def window_min(self, duration: float, eps: float = 0.0) -> "Behavior[Any]":
        """Causal trailing-window minimum over ``[t - duration + eps, t]``.

        A monotonic deque takes O(1) amortized time per sample.
        A missing reading makes the live numeric result missing for that
        channel. A Boolean ``False`` decides the result even with a gap.
        Missing before the first scheduled sample.
        """
        _bv.validate_window(duration, eps)
        out_dtype = self.dtype
        if out_dtype is not None and out_dtype.kind != "b":
            out_dtype = _bv.named_dtype("float64")

        def step(acc: Any, t: float, dt: float, v: Any) -> Any:
            state, _ = acc
            res = state.step(t, v, float(duration), float(eps))
            return state, res

        return self._scheduled_fold(
            "window_min",
            lambda: (_bv.WindowExtremeState("min"), None),
            step,
            lambda a: a[1],
            (self,),
            {"duration": float(duration), "eps": float(eps)},
            out_dtype,
            self.shape,
        )

    def window_max(self, duration: float, eps: float = 0.0) -> "Behavior[Any]":
        """Causal trailing-window maximum over ``[t - duration + eps, t]``.

        A monotonic deque takes O(1) amortized time per sample.
        A missing reading makes the live numeric result missing for that
        channel. A Boolean ``True`` decides the result even with a gap.
        Missing before the first scheduled sample.
        """
        _bv.validate_window(duration, eps)
        out_dtype = self.dtype
        if out_dtype is not None and out_dtype.kind != "b":
            out_dtype = _bv.named_dtype("float64")

        def step(acc: Any, t: float, dt: float, v: Any) -> Any:
            state, _ = acc
            res = state.step(t, v, float(duration), float(eps))
            return state, res

        return self._scheduled_fold(
            "window_max",
            lambda: (_bv.WindowExtremeState("max"), None),
            step,
            lambda a: a[1],
            (self,),
            {"duration": float(duration), "eps": float(eps)},
            out_dtype,
            self.shape,
        )

    def sustained_for(self, d: float, eps: float = 0.0) -> "Behavior[Any]":
        """Three-valued quantitative dwell over ``[j0 .. t]``.

        At each scheduled tick ``t``, let ``j0`` be the last scheduled tick
        ``<= t`` with ``times[j0] <= times[t] - d + eps``. If no such tick
        exists, the dwell is incomplete (``False`` or a margin of ``-inf``).
        Any missing reading masks the live numeric minimum. For Boolean
        inputs, a confirmed ``False`` decides the result even with a gap.
        Positive ``eps`` shortens the dwell. A non-positive effective duration
        uses only the current sample. Comparisons allow for timestamp rounding.
        """
        _bv.validate_window(d, eps)
        out_dtype = self.dtype
        if out_dtype is not None and out_dtype.kind != "b":
            out_dtype = _bv.named_dtype("float64")
        width = float(d) - float(eps)

        def step(acc: Any, t: float, dt: float, v: Any) -> Any:
            stamps, window, _ = acc
            stamps.append(t)
            # Dwell includes the last observation at or before the left edge.
            # Each timestamp enters and leaves the deque at most once.
            edge = t - width + _bv.time_rounding_tolerance(t, width, width)
            if width > 0.0:
                # The clock can be too coarse for the width. Time must still pass.
                edge = min(edge, math.nextafter(t, -math.inf))
            while len(stamps) > 1 and stamps[1] <= edge:
                stamps.popleft()
            result = window.step_since(t, v, stamps[0])
            if stamps[0] > edge:
                # An incomplete dwell is false. Preserve gaps in numeric channels.
                if window.flags or _holds_flags(self):
                    result = _bv.fill_shape(False, self.shape) if self.shape else False
                else:
                    result = _bv.binop(_bv.minimum, -math.inf, result)
            return stamps, window, result

        return self._scheduled_fold(
            "sustained_for",
            lambda: (deque(), _bv.WindowExtremeState("min"), None),
            step,
            lambda a: a[2],
            (self,),
            {"d": float(d), "eps": float(eps)},
            out_dtype,
            self.shape,
        )

    def latch(self, reset: Optional["Behavior[Any]"] = None) -> "Behavior[Any]":
        """
        For a bool behavior: True from the first scheduled time where it is True.

        Optional ``reset`` (a bool Behavior on the same schedule) clears the
        latch at a scheduled time where it is True. When the behavior and
        ``reset`` are both True at one time, set wins (the latch is True).
        A missing value does not set the latch and a missing reset does not
        clear it. Elementwise for arrays. Missing before the first scheduled
        time.

        Note: ``latch`` is a two-valued operator — it treats ``Unknown`` /
        missing values as non-setting (effectively ``False``) and must not be
        used under negation to certify a pass. Use
        ``retriever.temporal.eventually`` for three-valued latching.
        """
        has_reset = reset is not None
        source = self._with_reset("latch", reset)

        def step(acc: Any, t: float, dt: float, value: Any) -> Any:
            v, r = value if has_reset else (value, None)
            return _bv.latch_step(False if acc is _START else acc, v, r, has_reset)

        operands = (self,) if reset is None else (self, reset)
        return source._scheduled_fold(
            "latch",
            lambda: _START,
            step,
            lambda a: None if a is _START else a,
            operands,
            {},
            _bv.named_dtype("bool"),
            _bv.broadcast_shape(*(o.shape for o in operands)),
        )

    def accumulated_when(self, reset: Optional["Behavior[Any]"] = None) -> "Behavior[Any]":
        """
        For a bool behavior (a gate): seconds accumulated while it is True.

        At each scheduled time: if ``reset`` is True, set the total to 0
        first; then add ``dt`` (the time since the previous scheduled time)
        if the gate is True at this time. The first scheduled time adds 0. A
        missing gate adds nothing; a missing reset does not reset.
        Elementwise for arrays. Missing before the first scheduled time.
        """
        has_reset = reset is not None
        source = self._with_reset("accumulated_when", reset)

        def step(acc: Any, t: float, dt: float, value: Any) -> Any:
            v, r = value if has_reset else (value, None)
            return _bv.accumulate_step(0.0 if acc is _START else acc, dt, v, r, has_reset)

        operands = (self,) if reset is None else (self, reset)
        return source._scheduled_fold(
            "accumulated_when",
            lambda: _START,
            step,
            lambda a: None if a is _START else a,
            operands,
            {},
            _bv.named_dtype("float64"),
            _bv.broadcast_shape(*(o.shape for o in operands)),
        )

    def held_time(self) -> "Behavior[Any]":
        """
        For a bool behavior: seconds it has been True in the current unbroken
        True run, at each scheduled time.

        It tracks ``since``, the first scheduled time of the current run, and
        returns ``t - since`` while the value is True. The first True sample
        of a run gives 0.0. A False or missing sample ends the run and gives
        0.0. Between scheduled times the value is the one at the last
        scheduled time ``<= t``. Elementwise for arrays (the shape must not
        change). Missing before the first scheduled time.

        Example:
            on_s = door_open.held_time()      # 0.0, 0.5, 1.0, ... while open
        """

        def step(acc: Any, t: float, dt: float, v: Any) -> Any:
            since = math.nan if acc is _START else acc[0]
            since, held, _ = _bv.held_time_step(since, t, v)
            return since, _samples.out(held)

        return self._scheduled_fold(
            "held_time",
            lambda: _START,
            step,
            lambda a: None if a is _START else a[1],
            (self,),
            {},
            _bv.named_dtype("float64"),
            self.shape,
        )

    def held_for(self, d: float, eps: float = 0.0) -> "Behavior[Any]":
        """
        For a bool behavior: True at scheduled time ``t`` when it has been True
        at every scheduled time since some scheduled time ``s`` with
        ``t - s >= d - eps``.

        It is ``held_time() >= d - eps`` at each scheduled time, and False
        where the value is False or missing (this matters only when
        ``d - eps <= 0``). A False or missing sample ends the run, so the
        result is False until a full ``d`` has passed from the start of a run.
        Elementwise for arrays (the shape must not change). Missing before
        the first scheduled time.

        Note: ``held_for`` is a two-valued operator — it treats ``Unknown`` /
        missing values as breaking the dwell run (effectively ``False``) and
        must not be used under negation to certify a pass. Use
        :meth:`sustained_for` for three-valued quantitative dwell monitoring.
        """

        def step(acc: Any, t: float, dt: float, v: Any) -> Any:
            since = math.nan if acc is _START else acc[0]
            return _bv.held_step(since, t, v, d, eps)

        return self._scheduled_fold(
            "held_for",
            lambda: _START,
            step,
            lambda a: None if a is _START else a[1],
            (self,),
            {"d": d, "eps": eps},
            _bv.named_dtype("bool"),
            self.shape,
        )

    def rising(self) -> "EventStream[bool]":
        """
        Rising edges of a scalar bool behavior, as an EventStream.

        One event ``(s, True)`` at each scheduled time ``s`` where the value
        is True and the previous scheduled sample was False, missing, or
        absent (``s`` is the first scheduled time). Raises ``TypeError`` for
        an array value.
        """
        sched = self._require_schedule("rising")
        sample = self.sample

        def step(acc: Any, t: float, prev: Optional[float]) -> Any:
            cur = _bv.truth_scalar(sample(t), "Behavior.rising")
            if cur and not acc[0]:
                acc[1].append(t)
            acc[0] = cur
            return acc

        tf = _bv.TimeFold(
            sched,
            key=_identity,
            start=lambda: [False, []],
            step=step,
            dedupe=True,
            what="Behavior.rising",
        )

        def edges() -> TimedBuffer[bool]:
            acc = tf.acc_at(math.inf)
            return TimedBuffer([(t, True) for t in list(acc[1])])

        return EventStream(
            edges, dtype=_bv.named_dtype("bool"), shape=(), expr=StreamExpr("rising", (self,), _params()),
            _value_clock=sched if isinstance(sched, _bv.EventTimes) else None,
        )


def _refuse_number(op: str, rule: Behavior, note: str = "") -> NoReturn:
    what, declare = "one operand", ""
    if rule.expr is not None and rule.expr.op == "input":
        what = f"signal {rule.expr.params['source']!r}"
        declare = "Declare a signal of flags with dtype=bool. "
    raise TypeError(
        f"{op} needs flags, but {what} is a number. {note}{declare}Write m >= 0 for a "
        "margin or x.ne(0) for a 0/1 signal"
    )


_COMPARISONS = frozenset({"lt", "le", "gt", "ge", "eq", "ne"})
_SELECTIONS = frozenset({
    "on", "prev", "minimum", "maximum", "running_min", "running_max", "window_min", "window_max", "sustained_for",
})


def _holds_flags(rule: Behavior) -> bool:
    """Whether a stream holds flags. A comparison does, also on operands without a known type."""
    if rule.dtype is not None:
        return rule.dtype.kind == "b"
    expr = rule.expr
    if expr is None:
        return False
    return expr.op in _COMPARISONS or (expr.op in _SELECTIONS and _holds_flags(expr.operands[0]))


def _flag(op: str, rule: Any) -> Behavior:
    """Give an operand of flags. A stream without a known type is checked at each sample."""
    rule = Behavior._lift_value(rule)
    if rule.dtype is not None:
        return rule if rule.dtype.kind == "b" else _refuse_number(op, rule)

    def check(value: Any, _: Any) -> Any:
        value = _bv.norm(value)
        if not _bv.is_flag(value) and not _bv.is_wholly_missing(value):
            _refuse_number(op, rule)
        return value

    return Behavior._pointwise("and", check, (rule, True))


def _all_so_far(expr: Behavior) -> Behavior:
    """The unbounded ``always``, in the operators that ``step_program`` compiles."""
    no_failure = ~(~expr).latch()
    all_known = ~expr.is_missing().latch()
    return no_failure & (all_known | Behavior.constant(None))


def _recording_only(t: float) -> NoReturn:
    """The sample function of a rule that cannot run live."""
    raise RuntimeError(
        "this rule needs the finished recording, as each rule with until, first or "
        "first_before does. Check it with retriever.temporal.evaluate_batch(rule, signals, times)"
    )


def _record(rule: Behavior, op: str, expr: Behavior, **params: float) -> Behavior:
    """Give ``rule`` the name that a batch evaluator reads."""
    return replace(rule, expr=StreamExpr(op, (expr,), _params(**params)))


def always(expr: Behavior, within: Optional[float] = None, eps: float = 0.0) -> Behavior:
    """True if ``expr`` held at every sample so far (missing before the first).

    A false observation latches failure. A missing observation leaves the
    verdict unknown until a failure proves it false.

    With ``within``, only the observations in ``[t - within + eps, t]`` count.
    A non-positive ``within - eps`` leaves only the current one.

    The result is Boolean. A nonzero number counts as true, as in ``&``, also
    when it is negative. Write ``always(m >= 0)`` for a margin. A batch refuses
    numbers. ``step_program`` compiles only the form without ``within``.
    """
    if within is None:
        return _record(_all_so_far(expr), "always", expr)
    rule = (expr & True).window_min(within, eps)
    return _record(rule, "always", expr, within=float(within), eps=float(eps))


def sequence(*stages: Behavior) -> Behavior:
    """Latch completion of ordered stages, at most one stage per sample.

    Stages are level predicates on the same schedule. Missing observations
    never advance a stage; a completed stage remains complete.

    Note: ``sequence`` uses two-valued :meth:`Behavior.latch` internally — it
    treats ``Unknown`` / missing observations as non-advancing (effectively
    ``False``) and must not be used under negation to certify a pass. Use
    ``retriever.temporal.in_order`` for a three-valued sequence.
    """
    if not stages:
        raise ValueError("sequence requires at least one stage")
    complete = stages[0].latch()
    for stage in stages[1:]:
        complete = (complete.prev(False) & stage).latch()
    return complete


def stream(
    value: Any,
    *,
    times: Any = None,
    initial: Any = None,
    kind: Optional[Literal["auto", "behavior", "events"]] = "auto",
    dtype: Any = None,
    shape: Any = None,
) -> Stream[Any]:
    """
    Create a :class:`Stream` (``Behavior`` or ``EventStream``) from a value.

    Dispatch on the arguments (like ``torch.tensor(...)``):

    - a ``Behavior``: returned unchanged (unless ``times``/``initial``/``kind="events"``);
    - an ``EventStream`` (including a ``TimedBuffer``): returned unchanged,
      or held as ``Behavior.hold(initial, value)`` when ``kind="behavior"``;
    - ``times`` given: a sampled ``Behavior.sampled(times, value, initial=initial)``,
      or an ``EventStream`` when ``kind="events"``;
    - a callable: ``Behavior(value)``;
    - ``kind="events"`` with an iterable of ``(t, v)`` pairs (sorted by
      ``t``): an ``EventStream``;
    - anything else (number, bool, string, numpy array, list, including a
      list of 2-tuples): a constant ``Behavior.constant(value)``.

    The default ``kind="auto"`` never guesses events from plain data: a
    list of ``(t, v)`` pairs is a constant unless you pass ``kind="events"``.
    Events come only from an ``EventStream`` value or ``kind="events"``.

    ``dtype`` and ``shape`` declare the metadata of one sample value (see
    :class:`Stream`); use them where it cannot be known, such as a callable
    or a lazy ``EventStream``. They are checked once, here, against the
    metadata already known for the result: a known shape must be equal,
    and a known dtype must be equal (a Python number may take a dtype of
    its kind that holds it exactly, e.g. ``stream(1.0, dtype="float32")``,
    but not ``stream(1, dtype="float32")`` or ``stream(0.1,
    dtype="float32")``). A mismatch raises ``ValueError``. Values are never converted, and sampled values
    are not checked. With a declaration, an ``EventStream`` or
    ``TimedBuffer`` value is wrapped in a new lazy ``EventStream`` and a
    ``Behavior`` value is copied, since streams are read-only.

    :func:`behavior` and :func:`event_stream` make one kind each, with the
    same rules.
    """
    result = _stream_from(value, times=times, initial=initial, kind=kind)
    if dtype is None and shape is None:
        return result
    return _declare_meta(result, dtype, shape, value)


def behavior(
    value: Any,
    *,
    times: Any = None,
    initial: Any = None,
    dtype: Any = None,
    shape: Any = None,
) -> Behavior[Any]:
    """
    Create a :class:`Behavior` from a value: ``stream(value, kind="behavior", ...)``.

    - a ``Behavior``: returned unchanged;
    - an ``EventStream``: held, ``Behavior.hold(initial, value)``;
    - ``times`` given: a sampled series, ``Behavior.sampled(times, value, initial=initial)``;
    - a callable: ``Behavior(value)``;
    - anything else (number, array, list, including a list of pairs): a
      constant ``Behavior.constant(value)``.

    ``dtype`` and ``shape`` are checked as in :func:`stream`.
    """
    result = _stream_from(value, times=times, initial=initial, kind="behavior", what="behavior()")
    if dtype is not None or shape is not None:
        result = _declare_meta(result, dtype, shape, value, what="behavior()")
    return cast("Behavior[Any]", result)  # kind="behavior" always gives a Behavior


def event_stream(
    value: Any,
    *,
    times: Any = None,
    dtype: Any = None,
    shape: Any = None,
) -> EventStream[Any]:
    """
    Create an :class:`EventStream` from a value: ``stream(value, kind="events", ...)``.

    - ``(t, v)`` pairs in time order: one event per pair (pairs out of time
      order raise ``ValueError``);
    - values with ``times=``: one event per ``(time, value)`` pair, values
      kept as given (a boolean array gives one event per sample, not one per
      rising edge; use ``behavior(...).rising()`` for edges);
    - an ``EventStream`` (or ``TimedBuffer``): returned unchanged.

    A single value that is not a sequence of pairs (a number, a string, an
    array, a callable, a ``Behavior``) raises ``TypeError``.
    ``dtype`` and ``shape`` are checked as in :func:`stream`.
    """
    what = "event_stream()"
    if isinstance(value, Behavior):
        raise TypeError(
            f"{what}: got a Behavior, which has a value at every time. "
            "Use .rising() or .filter_map(...) to make events from it."
        )
    if times is None and not isinstance(value, EventStream):
        if (
            callable(value)
            or isinstance(value, (str, bytes, _MappingABC))
            or hasattr(value, "__array__")
            or not isinstance(value, Iterable)
        ):
            raise TypeError(
                f"{what}: expected (timestamp, value) pairs in time order, or values "
                f"with times= (got {type(value).__name__}). For one value at every "
                "time use retriever.behavior(value)."
            )
    result = _stream_from(value, times=times, initial=None, kind="events", what=what)
    if dtype is not None or shape is not None:
        result = _declare_meta(result, dtype, shape, value, what=what)
    return cast("EventStream[Any]", result)  # kind="events" always gives an EventStream


def _declare_meta(
    result: Stream[Any], dtype: Any, shape: Any, value: Any, what: str = "stream()"
) -> Stream[Any]:
    """Return ``result`` with declared ``dtype`` / ``shape`` (see :func:`stream`)."""
    d = _bv.as_dtype(dtype, what)
    s = _bv.as_shape(shape, what)
    known_d, known_s = result.dtype, result.shape  # type: ignore[attr-defined]
    if s is not None and known_s is not None and s != known_s:
        raise ValueError(f"{what}: shape={s} does not match the value's shape {known_s}")
    if d is not None and known_d is not None and not _samples.same_dtype(d, known_d):
        # A Python number is returned as it is; it may carry a narrower dtype
        # that holds it exactly (1.0 as float32), not another kind (1 as float).
        weak_ok = (
            isinstance(result, Behavior)
            and _bv.is_weak_scalar(value)
            and _samples.value_agrees(value, d)
        )
        if not weak_ok:
            note = (
                "; a Python number takes only a dtype of its own kind that holds it exactly"
                if _bv.is_weak_scalar(value)
                else ""
            )
            raise ValueError(
                f"{what}: dtype={d} does not match the value's dtype {known_d}{note}"
            )
    new_d = d if d is not None else known_d
    new_s = s if s is not None else known_s
    if isinstance(result, Behavior):
        return replace(result, dtype=new_d, shape=new_s)
    return EventStream(result.events, dtype=new_d, shape=new_s)  # type: ignore[attr-defined]


def _stream_from(
    value: Any, *, times: Any, initial: Any, kind: Any, what: str = "stream()"
) -> Stream[Any]:
    if kind not in ("auto", None, "behavior", "events"):
        raise ValueError(
            f'stream(): kind must be "auto", "behavior", or "events" (got {kind!r})'
        )

    if isinstance(value, Behavior):
        if times is not None:
            raise TypeError(
                f"{what}: times= makes a sampled series from values; got a Behavior. "
                "Pass an array or a sequence of values with times=."
            )
        if initial is not None:
            raise TypeError(
                f"{what}: initial= applies to an EventStream or a sampled series (times=); "
                "got a Behavior."
            )
        if kind == "events":
            raise TypeError(
                "stream(): cannot convert a total Behavior with kind='events'; "
                "use .rising() or .filter_map(...) instead."
            )
        return value

    if isinstance(value, EventStream):
        if times is not None:
            raise TypeError(
                f"{what}: times= makes a sampled series from values; got an EventStream."
            )
        if kind == "behavior":
            return Behavior.hold(initial, value)
        if initial is not None:
            raise TypeError(
                "stream(): initial= converts an EventStream to a held Behavior; "
                "pass kind='behavior' or call .hold(initial)."
            )
        return value

    if times is not None:
        if callable(value):
            raise TypeError(
                f"{what}: times= makes a sampled series from values; got a callable. "
                "Pass an array or a sequence of values with times=."
            )
        if kind == "events":
            if initial is not None:
                raise TypeError(
                    "stream(): initial= only applies to Behavior, not kind='events'."
                )
            arr, is_array = _validate_sampled_times_values(times, value, what)
            pairs = tuple(
                (float(t), _samples.out(v) if is_array else v)
                for t, v in zip(arr, value)
            )
            dtype, shape = _samples.sampled_meta(value)
            return EventStream(_RecordedEvents(pairs), dtype=dtype, shape=shape)
        return Behavior.sampled(times, value, initial=initial)

    if callable(value):
        if initial is not None:
            raise TypeError(
                f"{what}: initial= applies to an EventStream or a sampled series (times=); "
                "got a callable."
            )
        if kind == "events":
            raise TypeError(
                "stream(): cannot create kind='events' from a callable without timestamps."
            )
        return Behavior(value)

    if kind == "events":
        if initial is not None:
            raise TypeError(
                "stream(): initial= only applies to Behavior, not kind='events'."
            )
        if isinstance(value, (str, bytes, _MappingABC)) or hasattr(value, "__array__"):
            raise TypeError(
                f"stream(..., kind='events'): expected a sequence of (timestamp, value) pairs "
                f"or pass times= (got {type(value).__name__})."
            )
        if not isinstance(value, Iterable):
            raise TypeError(
                f"stream(..., kind='events'): expected an iterable of (timestamp, value) pairs "
                f"(got {type(value).__name__})."
            )
        return _pairs_to_event_stream(value, what)

    if initial is not None:
        raise TypeError(
            f"{what}: initial= applies to an EventStream or a sampled series (times=); "
            "got a constant."
        )
    return Behavior.constant(value)


def behavior_from_events(stream: EventStream[T], adapter: "Adapter[T]") -> Behavior[T]:
    """Create a behavior by sampling an event stream with an adapter."""
    return Behavior(lambda t: stream.sample(adapter, now=t))
