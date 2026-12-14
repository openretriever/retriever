"""Causal adapter reads, expiry and reset behavior."""
import itertools

import pytest

from retriever.flow import Flow, Hold, Latest, Pipeline, Prev, Rate, Window, io
from retriever.flow.adapter import Chunking, Events, Exact, Linear
from retriever.flow.types import TimedBuffer
from retriever.rt.buffer_engine import PythonBufferEngine, visible_for


@io
class Value:
    value: int


class Relay(Flow[Value, Value]):
    def step(self, inputs):
        return Value(value=inputs.value)


def _engine(events, buffer_size=8):
    eng = PythonBufferEngine(buffer_size=buffer_size)
    for ts, value in events:
        eng.push(ts, value)
    return eng


# --- Arrival notifications follow the retained values -------------------------

def test_debounced_hold_drops_a_cached_value_from_a_later_time():
    eng = _engine([(1.0, "a"), (2.0, "b")])
    hold = Hold(buffer_size=8, debounce=0.5)
    assert eng.sample(hold, now=2.0) == "b"
    assert eng.sample(hold, now=1.0) == "a"  # rewind: "b" is not visible at 1.0


def test_debounced_hold_rewind_clears_a_cached_none_even_without_visible_samples():
    eng = _engine([(1.0, None), (1.25, "next")])
    hold = Hold(buffer_size=8, debounce=0.5)
    assert eng.sample(hold, now=1.0) is None
    assert eng.sample(hold, now=1.25) is None
    with pytest.raises(IndexError):
        eng.sample(hold, now=0.75)
    assert eng.sample(hold, now=1.25) == "next"


_counter = itertools.count(1)


class RunningSource(Flow[None, Value]):
    """Keeps counting across pipeline resets, so each run emits new values."""

    def step(self, _):
        return Value(value=next(_counter))


def test_reset_clears_stateful_sync_policies():
    with Pipeline() as pipe:
        src = (RunningSource() @ Rate(10)).named("src")
        sink = (Relay() @ Rate(10)).named("sink")
        src.then(sink, sync=Hold(debounce=10.0))

    pipe.run_logical(0.3)
    pipe.reset()
    second = pipe.run_logical(0.3)
    first_tick = second[0]
    # After reset, the held value comes from this run, not the previous one.
    assert first_tick.inputs["sink"].value == first_tick.outputs["src"].value


# --- Direct reads match runtime reads ----------------------------------------------

MIXED = TimedBuffer([(0.1, 1), (0.6, 16)])


def test_direct_reads_never_see_the_future():
    assert Hold()(MIXED, now=0.5) == 1
    assert list(Events(buffer_size=4)(MIXED, now=0.5)) == [(0.1, 1)]
    with pytest.raises(IndexError):
        Hold()(TimedBuffer([(0.6, 16)]), now=0.5)


@pytest.mark.parametrize("events", [[], [(0.6, [1, 2, 3])]])
def test_chunking_raises_when_no_chunk_is_visible(events):
    chunking = Chunking(dt=0.1)
    with pytest.raises(IndexError):
        chunking(TimedBuffer(events), now=0.5)
    with pytest.raises(IndexError):
        _engine(events).sample(chunking, now=0.5)


def test_linear_and_exact_agree_with_the_engine_on_unsorted_input():
    unsorted = [(0.0, 0.0), (0.4, 9.0), (0.2, 8.0)]
    assert Linear()(TimedBuffer(unsorted), now=0.5) == 9.0
    assert _engine(unsorted).sample(Linear(), now=0.5) == 9.0
    assert Exact(tolerance=0.2)(TimedBuffer(unsorted), now=0.5) == 9.0
    assert _engine(unsorted).sample(Exact(tolerance=0.2), now=0.5) == 9.0


def test_exact_with_only_future_events_gives_no_signal_both_ways():
    future = [(0.6, 16)]
    with pytest.raises(IndexError):
        Exact()(TimedBuffer(future), now=0.5)
    with pytest.raises(IndexError):
        _engine(future).sample(Exact(), now=0.5)


# --- run_logical starts a fresh rate cursor --------------------------------------


def test_latest_max_age_and_default_ir_tag():
    from retriever.flow.adapter import adapter_tag

    buf = TimedBuffer([(2.0, 11), (1.0, 10), (2.0, 12), (3.0, 13)])
    latest = Latest(max_age=0.5)
    assert latest(buf, now=2.5) == 12
    assert _engine(buf).sample(latest, now=2.5) == 12
    with pytest.raises(IndexError):
        latest(buf, now=2.6)
    with pytest.raises(IndexError):
        _engine(buf).sample(latest, now=2.6)
    assert Latest()(buf, now=2.6) == 12
    assert adapter_tag(Latest()) == {"Latest": {"buffer_size": 1}}
    assert adapter_tag(latest)["Latest"]["max_age"] == 0.5


@pytest.mark.parametrize("age", [-1.0, float("nan"), float("inf")])
def test_latest_rejects_invalid_age(age):
    from retriever.error import FlowError

    with pytest.raises(FlowError, match="finite and non-negative"):
        Latest(max_age=age)


def test_default_window_holds_only_visible_values_outside_the_window():
    window = Window(buffer_size=4, duration=0.1)
    assert window.agg == "last"
    assert window(TimedBuffer([(1.0, 1), (3.0, 3)]), now=2.0) == 1
    with pytest.raises(IndexError):
        window(TimedBuffer([(3.0, 3)]), now=2.0)


def test_runtime_visibility_preserves_prev_initial_and_strict_cutoff():
    past_and_future = [(2.0, 12), (3.0, 13)]
    assert visible_for(Latest(), past_and_future, 2.0) == [(2.0, 12)]
    prev = Prev(initial=7)
    assert visible_for(prev, past_and_future, 2.0) == past_and_future
    assert _engine(past_and_future).sample(prev, now=2.0) == 7
    assert _engine(past_and_future).sample(prev, now=3.0) == 12
