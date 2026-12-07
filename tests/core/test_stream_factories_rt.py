"""retriever.behavior(...) and retriever.event_stream(...): one stream kind each.

Both follow the rules of retriever.stream(...); behavior(...) is
stream(..., kind="behavior") and event_stream(...) is stream(..., kind="events")
with a clear TypeError for a single value that is not a sequence of pairs.
"""

from __future__ import annotations

import typing

import pytest

np = pytest.importorskip("numpy")

import retriever  # noqa: E402
from retriever import Behavior, EventStream, Stream, behavior, event_stream, stream  # noqa: E402
from retriever.flow.types import TimedBuffer  # noqa: E402

T3 = [0.0, 1.0, 2.0]
TIMES = (-1.0, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0)


def values(s, times=TIMES):
    return [s.at(t) for t in times]


def events(ev):
    return list(ev.events())


def test_exported_beside_stream():
    assert {"Stream", "Behavior", "EventStream", "stream", "behavior", "event_stream"} <= set(
        retriever.__all__
    )
    assert retriever.behavior is behavior and retriever.event_stream is event_stream


# ---------------------------------------------------------------------------
# behavior(...) == stream(..., kind="behavior")
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "value, kwargs",
    [
        (2.5, {}),
        (np.array([1.0, 2.0]), {}),
        ([(0.0, 1.0), (1.0, 2.0)], {}),  # a list of pairs is a constant
        (lambda t: t * 2.0, {}),
        (np.array([1.0, 2.0, 3.0]), {"times": T3}),
        (np.array([1.0, 2.0, 3.0]), {"times": T3, "initial": -1.0}),
        ([1, None, 3], {"times": T3}),
    ],
)
def test_behavior_is_stream_kind_behavior(value, kwargs):
    b = behavior(value, **kwargs)
    s = stream(value, kind="behavior", **kwargs)
    assert type(b) is Behavior
    for x, y in zip(values(b), values(s)):
        assert np.array_equal(x, y) if isinstance(x, np.ndarray) else x == y
    assert (b.dtype, b.shape) == (s.dtype, s.shape)


def test_behavior_returns_a_behavior_unchanged():
    b = Behavior.constant(1.0)
    assert behavior(b) is b


def test_behavior_holds_an_event_stream_with_initial():
    ev = event_stream([(0.0, "closed"), (2.0, "open")])
    held = behavior(ev, initial="unknown")
    assert type(held) is Behavior
    assert values(held) == ["unknown", "closed", "closed", "closed", "closed", "open", "open"]
    assert behavior(ev).at(-1.0) is None
    assert values(behavior(TimedBuffer([(1.0, 5)]), initial=0), (0.0, 1.0)) == [0, 5]


@pytest.mark.parametrize(
    "value, kwargs, match",
    [
        (Behavior.constant(1.0), {"times": T3}, "behavior\\(\\): times="),
        (Behavior.constant(1.0), {"initial": 0.0}, "behavior\\(\\): initial="),
        (event_stream([(0.0, 1)]), {"times": T3}, "behavior\\(\\): times="),
        (lambda t: t, {"times": T3}, "behavior\\(\\): times="),
        (lambda t: t, {"initial": 0.0}, "behavior\\(\\): initial="),
        (3.0, {"initial": 0.0}, "behavior\\(\\): initial="),
    ],
)
def test_behavior_rejects_what_stream_rejects(value, kwargs, match):
    with pytest.raises(TypeError, match=match):
        behavior(value, **kwargs)
    with pytest.raises(TypeError):
        stream(value, kind="behavior", **kwargs)


# ---------------------------------------------------------------------------
# event_stream(...)
# ---------------------------------------------------------------------------


def test_event_stream_from_pairs_in_time_order():
    ev = event_stream([(0.0, "a"), (1.0, "b"), (1.0, "c"), (2.5, "d")])
    assert type(ev) is EventStream
    assert events(ev) == [(0.0, "a"), (1.0, "b"), (1.0, "c"), (2.5, "d")]
    assert events(ev) == events(stream([(0.0, "a"), (1.0, "b"), (1.0, "c"), (2.5, "d")], kind="events"))
    assert events(event_stream([])) == []
    assert events(event_stream(iter([(0, 1), (1, 2)]))) == [(0.0, 1), (1.0, 2)]


def test_event_stream_pairs_out_of_order_raise():
    with pytest.raises(ValueError, match="event_stream\\(\\): times must be sorted"):
        event_stream([(1.0, "a"), (0.0, "b")])
    with pytest.raises(ValueError, match="sorted"):
        stream([(1.0, "a"), (0.0, "b")], kind="events")


def test_event_stream_from_values_and_times_keeps_each_value():
    flags = np.array([False, True, True, False])
    ev = event_stream(flags, times=[0.0, 1.0, 2.0, 3.0])
    assert type(ev) is EventStream
    # One event per (time, value) pair; a flag array is not turned into edges.
    assert events(ev) == [(0.0, False), (1.0, True), (2.0, True), (3.0, False)]
    assert (ev.dtype, ev.shape) == (np.dtype(bool), ())
    assert events(ev) == events(stream(flags, times=[0.0, 1.0, 2.0, 3.0], kind="events"))
    names = ["a", "b", "c"]
    assert events(event_stream(names, times=T3)) == list(zip([0.0, 1.0, 2.0], names))
    rows = np.arange(6.0).reshape(3, 2)
    ev_rows = event_stream(rows, times=T3)
    assert (ev_rows.dtype, ev_rows.shape) == (np.dtype("float64"), (2,))
    assert all(np.array_equal(v, r) for (_, v), r in zip(ev_rows.events(), rows))


def test_event_stream_values_and_times_errors():
    with pytest.raises(ValueError, match="event_stream\\(\\): times must be sorted"):
        event_stream([1, 2], times=[1.0, 0.0])
    with pytest.raises(ValueError, match="event_stream\\(\\): values has length 2"):
        event_stream([1, 2], times=T3)
    with pytest.raises(TypeError, match="event_stream\\(\\): times="):
        event_stream(lambda t: t, times=T3)
    with pytest.raises(TypeError, match="event_stream\\(\\): times="):
        event_stream(event_stream([(0.0, 1)]), times=T3)


@pytest.mark.parametrize(
    "value",
    [5, 2.5, True, None, "abc", b"ab", {"a": 1}, np.array([1.0, 2.0]), np.float64(1.0), lambda t: t],
)
def test_event_stream_of_a_single_value_raises_type_error(value):
    with pytest.raises(TypeError, match="event_stream\\(\\): expected \\(timestamp, value\\) pairs"):
        event_stream(value)


def test_event_stream_of_non_pairs_raises_type_error():
    with pytest.raises(TypeError, match="event_stream\\(\\): expected \\(timestamp, value\\) pairs"):
        event_stream([1, 2, 3])
    with pytest.raises(TypeError, match="event_stream\\(\\)"):
        event_stream((1.0, 2.0))  # one pair, not a sequence of pairs


def test_event_stream_of_a_behavior_raises_type_error():
    with pytest.raises(TypeError, match="event_stream\\(\\): got a Behavior"):
        event_stream(Behavior.constant(1.0))


def test_event_stream_returns_an_event_stream_unchanged():
    ev = event_stream([(0.0, 1)])
    assert event_stream(ev) is ev
    buf = TimedBuffer([(0.0, 1), (1.0, 2)])
    assert event_stream(buf) is buf


# ---------------------------------------------------------------------------
# dtype= and shape= go through the checks of stream()
# ---------------------------------------------------------------------------


def test_behavior_dtype_and_shape():
    assert behavior(1.0, dtype="float32").dtype == np.dtype("float32")
    declared = behavior(lambda t: np.full(3, t), dtype="float64", shape=3)
    assert (declared.dtype, declared.shape) == (np.dtype("float64"), (3,))
    assert type(declared) is Behavior
    sampled = behavior(np.zeros((3, 2), "f4"), times=T3, shape=(2,))
    assert (sampled.dtype, sampled.shape) == (np.dtype("float32"), (2,))
    with pytest.raises(ValueError, match="behavior\\(\\): dtype=float32 does not match"):
        behavior(1, dtype="float32")
    with pytest.raises(ValueError, match="behavior\\(\\): shape=\\(4,\\) does not match"):
        behavior(np.zeros(3), shape=4)
    with pytest.raises(ValueError):
        stream(np.zeros(3), kind="behavior", shape=4)


def test_event_stream_dtype_and_shape():
    ev = event_stream([(0.0, 1.0), (1.0, 2.0)], dtype="float64", shape=())
    assert (ev.dtype, ev.shape) == (np.dtype("float64"), ())
    lazy = EventStream(lambda: TimedBuffer([(0.0, np.zeros(2))]))
    wrapped = event_stream(lazy, dtype="float64", shape=2)
    assert type(wrapped) is EventStream and wrapped is not lazy
    assert (wrapped.dtype, wrapped.shape) == (np.dtype("float64"), (2,))
    assert events(wrapped)[0][0] == 0.0
    flags = event_stream(np.array([True, False]), times=[0.0, 1.0], dtype=bool)
    assert flags.dtype == np.dtype(bool)
    with pytest.raises(ValueError, match="event_stream\\(\\): dtype=int64 does not match"):
        event_stream(np.array([True, False]), times=[0.0, 1.0], dtype="int64")
    with pytest.raises(ValueError, match="event_stream\\(\\): shape=\\(3,\\) does not match"):
        event_stream([(0.0, np.zeros(2))], shape=3)


# ---------------------------------------------------------------------------
# Operator return types are annotations only
# ---------------------------------------------------------------------------


def test_operator_annotations_do_not_change_runtime_methods():
    for name in ("__add__", "__radd__", "__sub__", "__mul__", "__truediv__", "__lt__",
                 "__ge__", "eq", "ne", "__and__", "__ror__"):
        assert getattr(Behavior, name) is getattr(Stream, name)
        assert getattr(EventStream, name) is getattr(Stream, name)
    b = behavior(np.array([100.0, 200.0, 200.0]), times=[0.0, 1.0, 130.0])
    held = (b >= 180.0).held_for(120.0)
    assert type(held) is Behavior and held.at(130.0) is True
    ev = event_stream([(0.0, 1.0)])
    assert type(b + ev) is EventStream and type(b.maximum(ev)) is EventStream
    assert type(b + 1.0) is Behavior and type(b.minimum(b)) is Behavior
    assert type(b == ev) is EventStream and type(b != 1.0) is Behavior


@pytest.mark.skipif(not hasattr(typing, "get_overloads"), reason="typing.get_overloads needs Python 3.11")
def test_runtime_defined_operators_have_overloads():
    for name in ("__eq__", "__ne__", "maximum", "minimum"):
        assert len(typing.get_overloads(getattr(Behavior, name))) == 3
