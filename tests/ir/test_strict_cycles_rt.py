import warnings
from time import perf_counter

import pytest

from retriever.error import FlowError
from retriever.flow import Flow, Hybrid, Latest, Pipeline, Prev, Rate, Trigger, io
from retriever.flow.graph import PipelineEdge
from retriever.ir.core import IR
from retriever.registry.pipeline import build_pipeline_flow, register_pipeline
from retriever.rt.stepper import replay_flow


@io
class Value:
    value: int


@io
class Inputs:
    value: int
    extra: int


class Add(Flow[Inputs, Value]):
    def step(self, inputs):
        return Value(value=(inputs.value or 0) + (inputs.extra or 0) + 1)


class Both(Flow[Inputs, Inputs]):
    def step(self, inputs):
        return inputs


class Source(Flow[None, Value]):
    def reset(self):
        self.i = 0

    def step(self, _):
        self.i += 1
        return Value(value=self.i)


class Relay(Flow[Value, Value]):
    def step(self, inputs):
        return Value(value=inputs.value)


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("sample_only_trigger", [False, True])
def test_prev_feedback_across_pipeline_flow_boundary(reverse, sample_only_trigger):
    trace = []
    resets = []

    class Consumer(Flow[Value, Value]):
        def reset(self):
            resets.append("consumer")

        def step(self, inputs):
            trace.append(("consumer", inputs.value))
            return Value(value=(inputs.value or 0) + 1)

    class Producer(Flow[Value, Value]):
        def step(self, inputs):
            trace.append(("producer", inputs.value))
            return Value(value=(inputs.value or 0) + 10)

    clock = Trigger("value") if sample_only_trigger else Rate(10)

    @register_pipeline("strict_boundary_consumer", overwrite=True)
    def build():
        with Pipeline("consumer_group") as inner:
            (Consumer() @ clock).named("consumer")
        return inner

    def run(wrapped):
        with Pipeline(cycles="strict") as pipe:
            def make_consumer():
                flow = build_pipeline_flow("strict_boundary_consumer") if wrapped else Consumer()
                return (flow @ (Rate(10) if wrapped else clock)).named("consumer")

            if reverse:
                producer = (Producer() @ Rate(30)).named("producer")
                consumer = make_consumer()
            else:
                consumer = make_consumer()
                producer = (Producer() @ Rate(30)).named("producer")
            consumer.then(producer, sync=Latest())
            producer.then(consumer, sync=Prev(initial=7))

        result = []
        try:
            # Parent-owned history survives inner initialization, but not a parent reset.
            pipe.inject_input(consumer, "value", 90, timestamp=-1)
            trace.clear()
            resets.clear()
            pipe.step(now=0)
            assert resets == ["consumer"]
            assert trace == ([("producer", None)] if sample_only_trigger else
                             [("consumer", 90), ("producer", 91)])
            pipe.reset_stepper()
            for t in (0, 1 / 30, 2 / 30, 0.1, 3 / 30, 4 / 30):
                trace.clear()
                pipe.step(now=t)
                result.append(trace.copy())
        finally:
            pipe.close_stepper()
        return result

    flat = run(False)
    if sample_only_trigger:
        assert flat == [[("producer", None)]] * 6
    else:
        assert flat == [[("consumer", v), ("producer", v + 1)] for v in (7, 18, 29, 40, 40, 51)]
    assert run(True) == flat


def feedback(*, reverse=False, shape=False, delay=True, mode="strict"):
    pipe = Pipeline(cycles=mode)
    a, b = [(Add() @ Rate(10)).named(n) for n in ("A", "B")]
    edges = [(a, b, Latest()), (b, a, Prev() if delay else Latest())]
    for src, dst, sync in (reversed(edges) if reverse else edges):
        pipe.connect(src, dst, sync=sync)
    if shape:
        # A second feedback route: B -> C -> A. C reads B without a delay.
        c = (Add() @ Rate(10)).named("C")
        pipe.connect(b, c, sync=Latest())
        pipe.connect(c, a, map={"value": "extra"}, sync=Prev() if delay else Latest())
    return pipe, a, b


def test_reject_same_tick_cycle():
    pipe, _, _ = feedback(delay=False)
    with pytest.raises(FlowError, match=r"A -> B -> A.*Prev\(\)"):
        pipe.validate()


def test_warn_per_group_and_keep_legacy_order():
    pipe, _, _ = feedback(delay=False, shape=True, mode="warn")
    with pytest.warns(UserWarning) as seen:
        pipe.validate()
    assert len(seen) == 1
    assert "A -> B -> A" in str(seen[0].message)
    pair, _, _ = feedback(delay=False, mode="warn")
    with pytest.warns(UserWarning) as pair_warnings:
        assert pair.step(now=1).executed == ["B", "A"]
    message = str(pair_warnings[0].message)
    assert "backward edges in the legacy step order (candidates for sync=Prev())" in message
    assert "A.value -> B.value: pipe.connect(a, b, sync=Prev())" in message
    assert "pipe.connect(b, a" not in message


def loop_hint(clock_a, clock_b, *, mode="strict", back=None, parallel=False, relay=False):
    """Build A -> B -> A and return the pipeline with the cycle message, if any."""
    pipe = Pipeline(cycles=mode)
    a, b = (Add() @ clock_a).named("A"), (Add() @ clock_b).named("B")
    pipe.connect(a, b, sync=Latest())
    if parallel:
        pipe.connect(a, b, map={"value": "extra"}, sync=Latest())
    pipe.connect(b, a, sync=back or Latest())
    if relay:
        c = (Relay() @ Trigger("value")).named("C")
        pipe.connect(b, c, sync=Latest())
        pipe.connect(c, b, map={"value": "extra"}, sync=Latest())
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        try:
            pipe.validate()
        except FlowError as err:
            return pipe, str(err)
    return pipe, str(seen[0].message) if seen else None


@pytest.mark.parametrize("mode", ["warn", "strict"])
@pytest.mark.parametrize("trigger, parallel", [
    (Trigger("value"), False),
    # An unconnected trigger port may stay silent, so it does not make A -> B safe.
    (Trigger("value", "extra"), False),
    # Two edges into one Trigger node: each looks safe alone, but not together.
    (Trigger("value", "extra"), True),
])
def test_cycle_hint_keeps_the_trigger_node_running(mode, trigger, parallel):
    _, message = loop_hint(Rate(10), trigger, mode=mode, parallel=parallel)
    assert "B.value -> A.value: pipe.connect(b, a, sync=Prev())" in message
    assert "pipe.connect(a, b" not in message
    fixed, message = loop_hint(Rate(10), trigger, mode=mode, back=Prev(), parallel=parallel)
    assert message is None
    assert [fixed.step(now=t).executed for t in (1, 2)] == [["A", "B"]] * 2


def test_cycle_hint_ignores_a_trigger_input_that_depends_on_the_same_node():
    # C runs only after B, so C cannot wake B once A -> B is delayed.
    _, message = loop_hint(Rate(10), Trigger("value", "extra"), mode="warn", relay=True)
    assert "pipe.connect(b, a, sync=Prev())" in message
    assert "pipe.connect(a, b" not in message


def test_cycle_hint_counts_two_sources_of_one_trigger_port_as_one_input():
    def loop(back):
        pipe = Pipeline(cycles="strict")
        a, b = (Add() @ Rate(10)).named("A"), (Add() @ Trigger("value")).named("B")
        c = (Source() @ Rate(10)).named("C")
        pipe.connect(a, b, sync=Latest())
        pipe.connect(c, b, sync=Latest())
        pipe.connect(b, a, sync=back)
        pipe.connect(c, a, sync=back)
        return pipe

    # Edges into one port share one sync policy, so C -> B cannot stay Latest() alone.
    with pytest.raises(FlowError) as err:
        loop(Latest()).validate()
    assert "pipe.connect(a, b" not in str(err.value)
    assert "pipe.connect(b, a, sync=Prev())" in str(err.value)
    assert "pipe.connect(c, a, sync=Prev())" in str(err.value)
    assert set(loop(Prev()).step(now=1).executed) == {"A", "B", "C"}


def test_cycle_hint_says_when_no_single_edge_is_safe():
    _, message = loop_hint(Trigger("value"), Trigger("value"), mode="warn")
    assert "each edge of this cycle can trigger its consumer" in message
    assert "clock-driven" in message
    assert "pipe.connect(" not in message


def test_cycle_hint_names_no_edge_into_a_shared_trigger_port():
    pipe = Pipeline()
    a, b = (Add() @ Trigger("value")).named("A"), (Add() @ Trigger("value")).named("B")
    c = (Source() @ Rate(10)).named("C")
    pipe.connect(a, b, sync=Latest())
    pipe.connect(c, a, sync=Latest())
    pipe.connect(b, a, sync=Latest())
    with pytest.warns(UserWarning) as seen:
        pipe.validate()
    message = str(seen[0].message)
    assert "each edge of this cycle can trigger its consumer" in message
    assert "pipe.connect(" not in message


def test_strict_asks_for_a_clock_inside_a_loop_that_an_outside_clock_feeds():
    def loop(mode, back):
        pipe = Pipeline(cycles=mode)
        a, b = (Add() @ Trigger("value", "extra")).named("A"), (Add() @ Trigger("value")).named("B")
        c = (Source() @ Rate(10)).named("C")
        pipe.connect(a, b, sync=Latest())
        pipe.connect(b, a, sync=back)
        pipe.connect(c, a, map={"value": "extra"}, sync=Latest())
        return pipe

    with pytest.warns(UserWarning) as seen:
        loop("warn", Latest()).validate()
    assert "where another input still triggers the consumer" in str(seen[0].message)
    assert set(loop("warn", Prev()).step(now=1).executed) == {"A", "B", "C"}
    # That edge is safe, so strict mode must not say otherwise when it rejects the loop.
    for back in (Latest(), Prev()):
        with pytest.raises(FlowError) as err:
            loop("strict", back).validate()
        assert "A, B needs a clock-driven node inside the loop" in str(err.value)
        assert "even if an edge uses sync=Prev()" in str(err.value)
        assert "safe" not in str(err.value)


def test_cycle_hint_prefers_an_edge_that_wakes_no_node():
    def loop(back, forward=None):
        pipe = Pipeline(cycles="strict")
        a = (Add() @ Rate(10)).named("A")
        b = (Add() @ Trigger("value", "extra")).named("B")
        c = (Add() @ Trigger("value")).named("C")
        d = (replay_flow([(0, Value(42))], output_type=Value) @ Rate(10)).named("D")
        pipe.connect(a, b, sync=forward or Latest())
        pipe.connect(b, c, sync=Latest())
        pipe.connect(c, a, sync=back)
        pipe.connect(d, b, map={"value": "extra"}, sync=Latest())
        return pipe

    with pytest.raises(FlowError) as err:
        loop(Latest()).validate()
    assert "pipe.connect(c, a, sync=Prev())" in str(err.value)
    # D also wakes B, but D has one item only, so A -> B must stay live.
    assert "pipe.connect(a, b" not in str(err.value)
    fixed = loop(Prev())
    assert all(set(fixed.step(now=t).executed) == {"A", "B", "C", "D"} for t in range(1, 6))


def test_cycle_hint_counts_the_trigger_of_a_hybrid_clock():
    ran = []

    class Counted(Add):
        def step(self, inputs):
            ran.append(inputs.value)
            return super().step(inputs)

    def loop(forward, back):
        pipe = Pipeline(cycles="strict")
        a = (Add() @ Rate(10)).named("A")
        b = (Counted() @ Hybrid(hz=1, trigger=["value"])).named("B")
        pipe.connect(a, b, sync=forward)
        pipe.connect(b, a, map={"value": "extra"}, sync=back)
        return pipe

    with pytest.raises(FlowError) as err:
        loop(Latest(), Latest()).validate()
    assert "pipe.connect(b, a, map={'value': 'extra'}, sync=Prev())" in str(err.value)
    assert "pipe.connect(a, b" not in str(err.value)

    def runs(pipe):
        ran.clear()
        pipe.run_logical(1.0)
        return len(ran)

    assert runs(loop(Latest(), Prev())) >= 9
    assert runs(loop(Prev(), Latest())) <= 2  # A no longer wakes B


def test_cycle_hint_counts_every_input_of_a_nested_composite():
    @register_pipeline("cycle_hint_nested", overwrite=True)
    def inner_pipe():
        with Pipeline("group") as inner:
            (Relay() @ Trigger("value")).named("relay")
        return inner

    pipe = Pipeline(cycles="strict")
    n = (Add() @ Rate(10)).named("N")
    v = (build_pipeline_flow("cycle_hint_nested") @ Rate(10)).named("V")
    pipe.connect(n, v, sync=Latest())
    pipe.connect(v, n, sync=Latest())
    # A pipeline that is nested in another one is checked before V is replaced by its nodes.
    with pytest.raises(FlowError) as err:
        pipe.validate(lower_composite_flows=False)
    assert "pipe.connect(v, n, sync=Prev())" in str(err.value)
    assert "pipe.connect(n, v" not in str(err.value)


@pytest.mark.parametrize("loop_port, side_port", [("value", "extra"), ("extra", "value")])
def test_cycle_hint_guesses_no_port_of_a_composite(loop_port, side_port):
    """The port of the composite and the port of the node inside it can have different names."""
    ran = []

    class Side(Flow[Value, Value]):
        def step(self, inputs):
            ran.append(inputs.value)
            return Value(value=inputs.value)

    class Emit(Flow[Inputs, Inputs]):
        def step(self, inputs):
            return Inputs(value=1, extra=1)

    @register_pipeline("cycle_hint_ports", overwrite=True, surface_policy="explicit",
                       input_ports={loop_port: "loop.value", side_port: "side.value"},
                       output_ports={"value": "loop.value"})
    def inner_pipe():
        with Pipeline("group") as inner:
            (Add() @ Rate(10)).named("loop")
            (Side() @ Trigger("value")).named("side")
        return inner

    def loop(sync, mode="strict"):
        pipe = Pipeline(cycles=mode)
        a = (Emit() @ Trigger("value")).named("A")
        group = (build_pipeline_flow("cycle_hint_ports") @ Rate(10)).named("G")
        pipe.connect(a, group, sync=sync)
        pipe.connect(group, a, sync=Latest())
        return pipe

    with pytest.raises(FlowError) as err:
        loop(Latest()).validate()
    message = str(err.value)
    assert f"A.{loop_port} -> G__loop.value: this input is inside a composite flow" in message
    assert "find the port of the composite flow that feeds it" in message
    assert "set Prev() for" not in message and "pipe.connect(" not in message

    def side_runs(sync):
        ran.clear()
        loop(sync).validate()
        with pytest.warns(UserWarning):  # a run checks the group as one node and still finds a loop
            loop(sync, "warn").run_logical(1.0)
        return len(ran)

    assert side_runs({loop_port: Prev(), "*": Latest()}) >= 8
    for wrong in ({side_port: Prev(), "*": Latest()}, Prev()):  # both stop Side
        ran.clear()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            loop(wrong, "warn").run_logical(1.0)
        assert not ran


def test_cycle_hint_keeps_node_names_that_differ_only_in_case_apart():
    pipe = Pipeline(cycles="strict")
    upper = (Add() @ Rate(10)).named("A")
    lower = (Add() @ Trigger("value")).named("a")
    pipe.connect(upper, lower, sync=Latest())
    pipe.connect(lower, upper, sync=Latest())
    with pytest.raises(FlowError) as err:
        pipe.validate()
    assert "pipe.connect(pipe.get_handle_for_node('a'), pipe.get_handle_for_node('A'), sync=Prev())" in str(err.value)


def test_cycle_hint_names_no_handle_for_a_node_inside_a_composite():
    @register_pipeline("cycle_hint_composite", overwrite=True)
    def inner_pipe():
        with Pipeline("group") as inner:
            (Relay() @ Trigger("value")).named("relay")
        return inner

    pipe = Pipeline(cycles="strict")
    a = (Add() @ Rate(10)).named("A")
    group = (build_pipeline_flow("cycle_hint_composite") @ Rate(10)).named("group_one")
    pipe.connect(a, group, sync=Latest())
    pipe.connect(group, a, sync=Latest())
    with pytest.raises(FlowError) as err:
        pipe.validate()
    message = str(err.value)
    assert "group_one__relay.value -> A.value: set Prev() for port 'value' in the connect() call into A" in message
    assert "pipe.connect(" not in message and "get_handle_for_node" not in message


@pytest.mark.parametrize("composite", [False, True])
def test_cycle_hint_maps_the_port_when_a_composite_is_elsewhere_in_the_pipeline(composite):
    @register_pipeline("cycle_hint_elsewhere", overwrite=True)
    def inner_pipe():
        with Pipeline("group") as inner:
            (Relay() @ Trigger("value")).named("relay")
        return inner

    pipe = Pipeline(cycles="strict")
    a, b = (Both() @ Rate(10)).named("A"), (Both() @ Trigger("value")).named("B")
    c = (Source() @ Rate(10)).named("C")
    pipe.connect(a, b, map={"value": "value"}, sync=Latest())
    pipe.connect(b, a, map={"value": "value"}, sync=Latest())
    pipe.connect(c, a, map={"value": "value"}, sync=Latest())
    if composite:
        pipe.connect(c, (build_pipeline_flow("cycle_hint_elsewhere") @ Rate(10)).named("group_one"), sync=Latest())
    with pytest.raises(FlowError) as err:
        pipe.validate()
    # Without map=, connect() would also join the "extra" ports.
    assert "B.value -> A.value: pipe.connect(b, a, map={'value': 'value'}, sync=Prev())" in str(err.value)
    assert "C.value -> A.value: pipe.connect(c, a, sync=Prev())" in str(err.value)


def test_unmarked_cycle_still_builds_and_steps_as_before():
    class Counter(Flow[Value, Value]):
        def reset(self):
            self.k = 0

        def step(self, inputs):
            self.k += 1
            return Value(value=10 * self.k)

    class Echo(Flow[Value, Value]):
        def step(self, inputs):
            return Value(value=-1 if inputs.value is None else inputs.value + 1)

    with Pipeline("legacy_loop") as pipe:
        a = (Counter() @ Rate(10)).named("A")
        b = (Echo() @ Rate(10)).named("B")
        a.then(b, sync=Latest())
        b.then(a, sync=Latest())

    steps = [pipe.step(now=k * 0.1) for k in range(4)]
    assert [s.inputs["B"].value for s in steps] == [None, 10, 20, 30]
    assert [s.inputs["A"].value for s in steps] == [-1, 11, 21, 31]


def test_dense_feedback_group_reports_one_witness(monkeypatch):
    def complete_graph(mode):
        pipe = Pipeline(cycles=mode)
        nodes = [(Add() @ Rate(10)).named(f"N{i:02}") for i in range(12)]
        for src in nodes:
            for dst in nodes:
                if src is not dst:
                    pipe.connect(src, dst, sync=Latest())
        return pipe

    messages = []

    def capture(message, *args, **kwargs):
        # Fail on the second warning rather than collecting millions on regression.
        assert not messages, "more than one warning for a single feedback group"
        messages.append(str(message))

    legacy = complete_graph("warn")
    with warnings.catch_warnings():
        warnings.simplefilter("always")
        monkeypatch.setattr(warnings, "showwarning", capture)
        start = perf_counter()
        ir = legacy.validate()
        assert perf_counter() - start < 5
    assert len(ir.nodes) == 12 and len(ir.edges) == 132
    assert len(messages) == 1 and "N00 -> N01 -> N00" in messages[0]

    strict = complete_graph("strict")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(FlowError, match=r"N00 -> N01 -> N00.*Prev\(\)"):
            strict.validate()


def test_cycle_hint_work_on_a_long_trigger_ring_is_not_cubic(monkeypatch):
    def edge_reads(n):
        pipe = Pipeline()
        nodes = [(Add() @ (Trigger("value") if i else Rate(10))).named(f"N{i:03}") for i in range(n)]
        for src, dst in zip(nodes, nodes[1:] + nodes[:1], strict=True):
            pipe.connect(src, dst, sync=Latest())
        reads = 0

        def read(edge, name):
            nonlocal reads
            reads += 1
            return object.__getattribute__(edge, name)

        with monkeypatch.context() as patch, pytest.warns(UserWarning, match=f"N{n - 1:03}.value -> N000.value: "):
            patch.setattr(PipelineEdge, "__getattribute__", read)
            pipe.validate()
        return reads

    # Twice the nodes: 4 times the reads for one linear pass per edge, 8 times for a cubic search.
    assert edge_reads(160) < 5 * edge_reads(80)


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("shape", [False, True])
def test_feedback_uses_only_earlier_commits(reverse, shape):
    pipe, _, _ = feedback(reverse=reverse, shape=shape)
    ir = pipe.validate()
    assert IR.from_json(ir.to_json()).topology == ir.topology
    # Two calls at the same timestamp must not advance the delay.
    got = [pipe.step(now=t) for t in (1, 1, 2, 3)]
    expected = [(1, 2), (1, 2), (6, 7), (16, 17)] if shape else [(1, 2), (1, 2), (3, 4), (5, 6)]
    assert [(s.outputs["A"].value, s.outputs["B"].value) for s in got] == expected
    assert [s.inputs["A"].value for s in got] == [None, None, 2, expected[2][1]]


def test_prev_requires_consumer_time_even_with_an_empty_buffer():
    for events in ([], [(1, 11)]):
        with pytest.raises(ValueError, match="explicit consumer time"):
            Prev()(events)
    with pytest.raises(IndexError, match="no event before"):
        Prev()([(1, 11)], now=1)


def test_delayed_trigger_and_strict_timestamp_cutoff():
    p = Pipeline(cycles="strict")
    a = (Source() @ Rate(10)).named("A")
    b = (Add() @ Trigger("value")).named("B")
    p.connect(a, b, sync=Prev())
    assert [p.step(now=t).executed for t in (1, 1, 2)] == [["A"], ["A"], ["A"]]
    assert Prev()([(3, 30), (1, 10), (1, 11), (2, 20)], now=2) == 11


def test_prev_subclass_supplies_initial_without_triggering():
    from retriever.flow.adapter import register_adapter

    @register_adapter("fixture_initialized_delay")
    class InitializedDelay(Prev):
        pass

    pipe = Pipeline(cycles="strict")
    a = (Add() @ Rate(10)).named("A")
    b = (Add() @ Trigger("value")).named("B")
    pipe.connect(a, b, sync=Latest())
    pipe.connect(b, a, sync=InitializedDelay(initial=0))
    steps = [pipe.step(now=t) for t in (1, 2)]
    assert [s.executed for s in steps] == [["A", "B"], ["A", "B"]]
    assert [s.inputs["A"].value for s in steps] == [0, 2]


def test_strict_rejects_feedback_with_no_clock_driven_node():
    pipe = Pipeline(cycles="strict")
    a, b = [(Add() @ Trigger("value")).named(n) for n in ("A", "B")]
    pipe.connect(a, b, sync=Latest())
    pipe.connect(b, a, sync=Prev(initial=3))
    with pytest.raises(FlowError, match="A, B needs a clock-driven node"):
        pipe.validate()


def test_record_replay_recomputes_both_feedback_nodes(tmp_path):
    def wired(reverse):
        p, a, _ = feedback(reverse=reverse)
        src = (Source() @ Rate(10)).named("drive")
        p.connect(src, a, map={"value": "extra"}, sync=Latest())
        return p, src

    live, src = wired(False)
    path = tmp_path / "drive.pkl.gz"
    live.record(src, path, steps=4, dt=0.1)
    reference, _ = wired(False)
    replay, src = wired(True)
    replay.replay(src, path=path)
    for expected in [(2, 3), (6, 7), (11, 12), (17, 18)]:
        for p in (reference, replay):
            outputs = p.step(dt=0.1).outputs
            assert (outputs["A"].value, outputs["B"].value) == expected


def test_self_connection_remains_invalid():
    pipe = Pipeline(cycles="strict")
    a = Add() @ Rate(10)
    with pytest.raises(FlowError, match="itself"):
        pipe.connect(a, a, sync=Prev())


def test_marking_one_cycle_does_not_hide_another_in_the_same_group():
    p, a, b = feedback()
    c = (Add() @ Rate(10)).named("C")
    p.connect(b, c, sync=Latest())
    p.connect(c, a, map={"value": "extra"}, sync=Latest())
    with pytest.raises(FlowError, match="A -> B -> C -> A"):
        p.validate()


@pytest.mark.parametrize("relay", [False, True])
@pytest.mark.parametrize("reverse", [False, True])
def test_equivalent_feedback_paths_give_the_same_trace(relay, reverse):
    p = Pipeline(cycles="strict")
    a, b = [(Add() @ Rate(10)).named(n) for n in ("A", "B")]
    edges = [(a, b, Latest())]
    if relay:
        c = (Relay() @ Rate(10)).named("C")
        edges += [(b, c, Latest()), (c, a, Prev())]
    else:
        edges.append((b, a, Prev()))
    for src, dst, sync in reversed(edges) if reverse else edges:
        p.connect(src, dst, sync=sync)
    for t in range(4):
        s = p.step(now=t)
        assert (s.outputs["A"].value, s.outputs["B"].value) == (2*t + 1, 2*t + 2)


def test_injected_prev_never_wakes_and_reads_only_earlier_commits():
    p = Pipeline(cycles="strict")
    silent = (Add() @ Trigger("extra")).named("silent")
    sink = (Add() @ Trigger("value", "extra")).named("sink")
    p.connect(silent, sink, sync=Prev(buffer_size=1, initial=-7))

    def read(t, expected):
        p.inject_input(sink, "extra", 1, timestamp=t)
        s = p.step(now=t)
        assert s.executed == ["sink"]
        assert (s.inputs["sink"].value, s.inputs["sink"].extra) == (expected, 1)

    assert p.step(now=0).executed == []
    for t in (10, 11, 12):
        p.inject_input(sink, "value", t, timestamp=t)
    assert p.step(now=1).executed == []
    read(1, -7)
    p.inject_input(sink, "value", 5, timestamp=0.5)
    read(1, -7)  # Backdated, but committed at this tick.
    read(2, 5)
    for i in range(20):
        p.inject_input(sink, "value", i, timestamp=2)
    read(2, 5)  # A same-tick burst cannot evict the eligible sample.
    assert p.step(now=3).executed == []
    read(3, 19)
    read(10, 19)
    assert p.step(now=11).executed == []
    read(11, 10)
    p.reset()
    assert p.step(now=0).executed == []
    read(13, -7)  # Neither pending nor already-visible values survive reset.


def test_rate_10_and_rate_30_coincident_logical_ticks():
    p = Pipeline(cycles="strict")
    fast = (Source() @ Rate(30)).named("fast")
    slow = (Relay() @ Rate(10)).named("slow")
    p.connect(fast, slow, sync=Prev(buffer_size=1))
    # Rate flows execute per step here. Supply the two clocks' representations
    # of their shared instant explicitly, in both raw floating-point orders.
    ticks = (8 / 30, 9 / 30, 3 * 0.1, 9 / 30, 10 / 30)
    samples = [p.step(now=t) for t in ticks]
    assert all(s.executed == ["fast", "slow"] for s in samples)
    assert [s.inputs["slow"].value for s in samples] == [None, 1, 1, 1, 4]


@pytest.mark.parametrize("delay_return", [True, False])
def test_parallel_ports_keep_distinct_same_tick_dependencies(delay_return):
    p = Pipeline(cycles="strict")
    a, b = [(Add() @ Rate(10)).named(n) for n in ("A", "B")]
    p.connect(a, b, map={"value": "extra"}, sync=Prev())
    p.connect(a, b, sync=Latest())
    p.connect(b, a, sync=Prev() if delay_return else Latest())
    if not delay_return:
        with pytest.raises(FlowError, match="A -> B -> A"):
            p.validate()
        return
    steps = [p.step(now=t) for t in range(3)]
    assert all(s.executed == ["A", "B"] for s in steps)
    assert [(s.inputs["B"].value, s.inputs["B"].extra) for s in steps] == [
        (1, None), (3, 1), (6, 3),
    ]


@pytest.mark.parametrize("branch", [False, True])
def test_two_loops_sharing_one_node_keep_groups_and_trace(branch):
    p, a, b = feedback()
    c = (Add() @ Rate(10)).named("C")
    p.connect(a, c, sync=Latest())
    p.connect(c, a, map={"value": "extra"}, sync=Prev())
    if branch:
        sink = (Relay() @ Rate(10)).named("observer")
        p.connect(b, sink, sync=Latest())
    graph = p.graph()
    loops = {frozenset(g) for g in graph.get_cycles()}
    assert loops == {frozenset(("A", "B", "C"))}
    assert loops == {frozenset(g) for g in graph.get_topological_groups() if len(g) > 1}
    assert graph.get_topological_groups() == p.validate().topology.groups
    for t, expected in enumerate(((1, 2, 2), (5, 6, 6), (13, 14, 14))):
        s = p.step(now=t)
        assert set(s.executed) == ({"A", "B", "C", "observer"} if branch else {"A", "B", "C"})
        assert tuple(s.outputs[n].value for n in ("A", "B", "C")) == expected


@pytest.mark.parametrize("backend", ["multiprocessing", "dora"])
def test_prev_rejected_before_starting_async_backend(backend):
    from retriever.rt.runtime import execute_ir

    pipe, _, _ = feedback()
    ir = pipe.validate()
    with pytest.raises(NotImplementedError, match="Prev.*requires the in-process stepper"):
        execute_ir(ir, backend=backend, duration=0)


def test_prev_tags_require_the_new_ir_version():
    from retriever.error import IRError

    pipe, _, _ = feedback()
    ir = pipe.validate()
    assert ir.version == "1.1.0"
    assert IR.from_json(ir.to_json()).version == "1.1.0"
    ir.version = "1.0.0"
    with pytest.raises(IRError, match="Prev.*requires 1.1.0"):
        IR.from_json(ir.to_json())
