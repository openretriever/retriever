from __future__ import annotations

from retriever import Behavior, EventStream
from retriever.flow.types import TimedBuffer


def test_timed_buffer_merge_takes_a_lazy_event_stream():
    buf = TimedBuffer([(0.0, "a"), (2.0, "c")])
    lazy = EventStream(lambda: TimedBuffer([(1.0, "b")]))
    merged = buf.merge(lazy)
    assert list(merged.events()) == [(0.0, "a"), (1.0, "b"), (2.0, "c")]


def test_timed_buffer_merge_with_a_lazy_stream_stays_lazy():
    buf = TimedBuffer([(0.0, "a")])
    source = [(1.0, "b")]
    merged = buf.merge(EventStream(lambda: TimedBuffer(source)))
    source.append((2.0, "c"))
    assert list(merged.events()) == [(0.0, "a"), (1.0, "b"), (2.0, "c")]


def test_timed_buffer_merge_with_a_buffer_is_eager():
    merged = TimedBuffer([(0.0, "a"), (2.0, "c")]).merge(TimedBuffer([(1.0, "b")]))
    assert isinstance(merged, TimedBuffer)
    assert merged == [(0.0, "a"), (1.0, "b"), (2.0, "c")]


def test_timed_buffer_merge_with_a_plain_sequence_is_eager():
    buf = TimedBuffer([(0.0, "a"), (2.0, "c")])
    for other in ([(1.0, "b")], ((1.0, "b"),)):
        merged = buf.merge(other)
        assert isinstance(merged, TimedBuffer)
        assert merged == [(0.0, "a"), (1.0, "b"), (2.0, "c")]


def test_filter_map_events_are_a_timed_buffer():
    stream = Behavior(lambda t: 2.0).filter_map(lambda v: v + 1.0)
    events = stream.events()
    assert isinstance(events, TimedBuffer)
    assert [v for _, v in events.map(lambda v: v * 10.0)] == [30.0]
