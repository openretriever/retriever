"""Logical-time stepping: each Rate flow keeps its own rate (Pipeline.run_logical)."""
import pytest

from retriever.flow import Flow, Hybrid, Latest, Pipeline, Prev, Rate, Trigger, io
from retriever.registry.pipeline import build_pipeline_flow, register_pipeline


@io
class Value:
    value: int


class Source(Flow[None, Value]):
    def reset(self):
        self.i = 0

    def step(self, _):
        self.i += 1
        return Value(value=self.i)


class Relay(Flow[Value, Value]):
    def step(self, inputs):
        return Value(value=inputs.value)


def _counts(results, node):
    return sum(node in r.executed for r in results)


def test_run_logical_keeps_each_rate():
    with Pipeline() as pipe:
        fast = (Source() @ Rate(30)).named("fast")
        slow = (Relay() @ Rate(10)).named("slow")
        fast.then(slow, sync=Latest())
    res = pipe.run_logical(1.0)
    assert len(res) == 30  # covering ticks of Rate(30) ∪ Rate(10) in [0, 1)
    assert _counts(res, "fast") == 30
    assert _counts(res, "slow") == 10
    slow_times = [r.now for r in res if "slow" in r.executed]
    assert slow_times == pytest.approx([k / 10 for k in range(10)])
    # Same tick, dependency order: slow reads the value fast emitted at that tick.
    assert [r.inputs["slow"].value for r in res if "slow" in r.executed] == [1 + 3 * k for k in range(10)]


@pytest.mark.parametrize("honor_rates", [False, True])
def test_manual_step_can_honor_rates(honor_rates):
    with Pipeline() as pipe:
        fast = (Source() @ Rate(20)).named("fast")
        slow = (Relay() @ Rate(10)).named("slow")
        fast.then(slow, sync=Latest())
    results = [pipe.step(now=i / 20, honor_rates=honor_rates) for i in range(6)]
    assert _counts(results, "fast") == 6
    assert _times(results, "slow") == (
        [0., .1, .2] if honor_rates else [0., .05, .1, .15, .2, .25]
    )


def test_manual_step_coalesces_crossed_rate_ticks():
    with Pipeline() as pipe:
        (Source() @ Rate(10)).named("src")
    results = [pipe.step(now=t, honor_rates=True) for t in (0., .25, .26, .35)]
    assert _times(results, "src") == [0., .25, .35]
    assert [r.outputs["src"].value for r in results if "src" in r.executed] == [1, 2, 3]


def test_run_logical_is_repeatable():
    def trace():
        with Pipeline() as pipe:
            fast = (Source() @ Rate(20)).named("fast")
            slow = (Relay() @ Rate(7)).named("slow")
            fast.then(slow, sync=Latest())
        return [(round(r.now, 9), tuple(r.executed),
                 r.outputs["slow"].value if "slow" in r.outputs else None)
                for r in pipe.run_logical(2.0)]

    assert trace() == trace()


def test_trigger_flow_runs_on_arrivals_in_logical_time():
    with Pipeline() as pipe:
        fast = (Source() @ Rate(10)).named("fast")
        echo = (Relay() @ Trigger("value")).named("echo")
        fast.then(echo, sync=Latest())
    res = pipe.run_logical(1.0)
    assert _counts(res, "echo") == 10


def test_feedback_with_prev_in_logical_time():
    class Acc(Flow[Value, Value]):
        def step(self, inputs):
            return Value(value=(inputs.value or 0) + 1)

    with Pipeline() as pipe:
        a = (Acc() @ Rate(10)).named("a")
        b = (Relay() @ Rate(5)).named("b")
        a.then(b, sync=Latest())
        b.then(a, sync=Prev(initial=0))
    res = pipe.run_logical(1.0)
    assert _counts(res, "a") == 10 and _counts(res, "b") == 5


@pytest.mark.parametrize(("inner_hz", "wrapper_hz", "expected_times"), [
    (5, 10, [0.0, 0.2, 0.4, 0.6, 0.8]),
    (10, 2, [tick / 10 for tick in range(10)]),
])
def test_nested_group_keeps_inner_rate(inner_hz, wrapper_hz, expected_times):
    @register_pipeline("logical_time_inner_group", overwrite=True)
    def build():
        with Pipeline("inner") as inner:
            (Source() @ Rate(inner_hz)).named("src")
        return inner

    with Pipeline() as pipe:
        (build_pipeline_flow("logical_time_inner_group") @ Rate(wrapper_hz)).named("group")
        (Relay() @ Rate(4)).named("other")
    res = pipe.run_logical(1.0)
    inner_steps = [
        r for r in res if "group" in r.outputs and r.outputs["group"] is not None
        and r.outputs["group"]._has_signal("value")
    ]
    assert [r.now for r in inner_steps] == pytest.approx(expected_times)
    assert [r.outputs["group"].value for r in inner_steps] == list(range(1, len(expected_times) + 1))


def _times(results, node):
    return [round(r.now, 9) for r in results if node in r.executed]


def test_hybrid_fallback_keeps_its_rate_in_logical_time():
    # The source emits at 0.0 and 0.5 (Rate 2); an unrelated Rate(10) flow makes
    # the covering clock tick every 0.1 s. The Hybrid flow runs on its own 5 Hz
    # grid plus on each trigger arrival, and at no other covering tick.
    with Pipeline() as pipe:
        src = (Source() @ Rate(2)).named("src")
        hyb = (Relay() @ Hybrid(5, trigger=["value"])).named("hyb")
        (Source() @ Rate(10)).named("ticker")
        src.then(hyb, sync=Latest())
    res = pipe.run_logical(1.0)
    assert _times(res, "hyb") == pytest.approx([0.0, 0.2, 0.4, 0.5, 0.6, 0.8])


def test_run_logical_offgrid_start_runs_flows_only_on_their_grid():
    with Pipeline() as pipe:
        fast = (Source() @ Rate(20)).named("fast")
        slow = (Relay() @ Rate(10)).named("slow")
        fast.then(slow, sync=Latest())
    res = pipe.run_logical(0.3, start=0.05)
    assert _times(res, "slow") == pytest.approx([0.1, 0.2])
    assert _times(res, "fast") == pytest.approx([0.05, 0.1, 0.15, 0.2, 0.25])


def test_run_logical_keeps_every_1khz_tick_at_large_logical_times():
    with Pipeline() as pipe:
        (Source() @ Rate(1000)).named("source")
        (Source() @ Rate(2000)).named("cover")

    res = pipe.run_logical(100_002.0005, start=100_000.0005)

    assert len(res) == 4000
    source_times = [r.now for r in res if "source" in r.executed]
    expected = [tick / 1000 for tick in range(100_000_001, 100_002_001)]
    assert source_times == pytest.approx(expected, rel=0.0, abs=1e-9)


def test_reset_between_logical_runs_gives_equal_traces():
    with Pipeline() as pipe:
        fast = (Source() @ Rate(20)).named("fast")
        slow = (Relay() @ Rate(7)).named("slow")
        fast.then(slow, sync=Latest())

    def trace():
        return [(round(r.now, 9), tuple(r.executed),
                 r.outputs["slow"].value if "slow" in r.outputs else None)
                for r in pipe.run_logical(1.0)]

    first = trace()
    pipe.reset()
    assert trace() == first


def test_trigger_waits_for_future_stamped_arrival():
    with Pipeline() as pipe:
        (Source() @ Rate(10)).named("ticker")
        (Relay() @ Trigger("value")).named("echo")
    pipe.inject_input("echo", "value", 7, timestamp=0.35)
    res = pipe.run_logical(1.0)
    assert _times(res, "echo") == pytest.approx([0.4])
    echo = next(r for r in res if "echo" in r.executed)
    assert echo.inputs["echo"].value == 7


def test_channel_new_arrival_respects_now():
    from retriever.rt.stepper import InMemoryChannel

    ch = InMemoryChannel(buffer_size=4)
    ch.put_one(7, 0.35)
    assert ch.take_visible_arrival(0.3) is False
    assert ch.take_visible_arrival(0.35) is True
    assert ch.take_visible_arrival(0.4) is False
    # Default mode (no `now`) is unchanged: any arrival counts once.
    ch.put_one(8, 0.9)
    assert ch.new_arrival() is True
    assert ch.new_arrival() is False


def test_default_step_still_runs_every_rate_flow():
    with Pipeline() as pipe:
        fast = (Source() @ Rate(30)).named("fast")
        slow = (Relay() @ Rate(10)).named("slow")
        fast.then(slow, sync=Latest())
    res = [pipe.step(now=k / 30) for k in range(6)]
    assert all(r.executed == ["fast", "slow"] for r in res)


def test_run_logical_respects_timestamped_replay_and_trigger_arrivals():
    with Pipeline() as pipe:
        recorded = (Source() @ Rate(10)).named("recorded")
        sink = (Relay() @ Trigger("value")).named("sink")
        recorded.then(sink, sync=Latest())
    pipe.replay(recorded, buffer=[(0.15, Value(value=5)), (0.35, Value(value=9))],
                timestamped=True)

    result = pipe.run_logical(0.5)

    assert _times(result, "sink") == pytest.approx([0.2, 0.4])
    assert [r.outputs["sink"].value for r in result if "sink" in r.executed] == [5, 9]


def test_run_logical_carries_prev_across_wrapper_without_waking_trigger():
    @register_pipeline("logical_prev_wrapper", overwrite=True)
    def build():
        with Pipeline("inner") as inner:
            (Relay() @ Trigger("value")).named("sink")
        return inner

    with Pipeline() as pipe:
        source = (Source() @ Rate(10)).named("source")
        group = (build_pipeline_flow("logical_prev_wrapper") @ Rate(10)).named("group")
        source.then(group, sync=Prev(initial=8))

    trace = pipe.run_logical(0.5)

    assert len(trace) == 5
    assert all(not r.outputs["group"]._has_signal("value") for r in trace)
