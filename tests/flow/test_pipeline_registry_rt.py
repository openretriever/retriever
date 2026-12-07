from __future__ import annotations

import pytest

from retriever.error import FlowError, IRError
from retriever.flow import Flow, Hold, Pipeline, PipelineBuilder, Rate, Trigger, Window, io, Latest
from retriever.ir.core import IR
from retriever.registry.pipeline import (
    build_ir,
    build_pipeline_flow,
    build_pipeline_surface,
    register_pipeline,
)
from retriever.rt.runtime import execute_ir


@io
class SourceOut:
    value: int


@io
class ProcOut:
    value: int


class Source(Flow[None, SourceOut]):
    def step(self, _):  # type: ignore[override]
        return SourceOut(value=1)


class Proc(Flow[SourceOut, ProcOut]):
    def step(self, input: SourceOut) -> ProcOut:
        return ProcOut(value=input.value + 1)


class Sink(Flow[ProcOut, None]):
    def step(self, input: ProcOut) -> None:
        return None


@io
class RichOut:
    value: int
    aux: int


@io
class RichIn:
    value: int
    bias: int


@io
class BiasOut:
    bias: int



class RichSource(Flow[None, RichOut]):
    def step(self, _):  # type: ignore[override]
        return RichOut(value=1, aux=9)


class CountingRichSource(Flow[None, RichOut]):
    def reset(self) -> None:
        self.count = 0

    def step(self, _):  # type: ignore[override]
        self.count += 1
        return RichOut(value=self.count, aux=9)


class RichProc(Flow[RichIn, ProcOut]):
    def step(self, input: RichIn) -> ProcOut:
        return ProcOut(value=input.value + input.bias)


class ReplacementProc(Flow[RichIn, ProcOut]):
    def step(self, input: RichIn) -> ProcOut:
        return ProcOut(value=input.value + input.bias + 10)


class BiasSource(Flow[None, BiasOut]):
    def __init__(self, *, bias: int):
        super().__init__()
        self.bias = bias

    def init_config(self) -> dict:
        return {"bias": self.bias}

    def step(self, _):  # type: ignore[override]
        return BiasOut(bias=self.bias)



def test_pipeline_registry_factory_returns_irstruct():
    @register_pipeline("test_pipeline_registry_factory_returns_irstruct", overwrite=True)
    def build():
        with PipelineBuilder("test_pipeline_registry_factory_returns_irstruct") as ctx:
            src = Source() @ Rate(hz=10)
            proc = Proc() @ Rate(hz=10)
            sink = Sink() @ Rate(hz=10)

            src.then(proc, sync=Latest())
            proc.then(sink, sync=Latest())

            return ctx.validate()

    ir = build_ir("test_pipeline_registry_factory_returns_irstruct")
    assert ir.metadata.name == "test_pipeline_registry_factory_returns_irstruct"
    assert len(ir.nodes) == 3
    assert len(ir.edges) == 2


def test_pipeline_registry_factory_returns_flowcontext():
    @register_pipeline("test_pipeline_registry_factory_returns_flowcontext", overwrite=True)
    def build():
        with PipelineBuilder("test_pipeline_registry_factory_returns_flowcontext") as ctx:
            src = Source() @ Rate(hz=10)
            proc = Proc() @ Rate(hz=10)
            sink = Sink() @ Rate(hz=10)

            src.then(proc, sync=Latest())
            proc.then(sink, sync=Latest())

            return ctx

    ir = build_ir("test_pipeline_registry_factory_returns_flowcontext")
    assert ir.metadata.name == "test_pipeline_registry_factory_returns_flowcontext"
    assert len(ir.nodes) == 3
    assert len(ir.edges) == 2


def test_pipeline_registry_auto_surface_exposes_unused_ports():
    @register_pipeline("test_pipeline_registry_auto_surface", overwrite=True)
    def build():
        with PipelineBuilder("test_pipeline_registry_auto_surface") as ctx:
            src = RichSource() @ Rate(hz=10)
            proc = RichProc() @ Rate(hz=10)
            src.then(proc, map={"value": "value"}, sync=Latest())
            return ctx

    surface = build_pipeline_surface("test_pipeline_registry_auto_surface")
    assert {(port.node_type, port.port) for port in surface.inputs} == {("RichProc", "bias")}
    assert {(port.node_type, port.port) for port in surface.outputs} == {
        ("RichSource", "aux"),
        ("RichProc", "value"),
    }
    assert [port.external_name for port in surface.inputs] == ["bias"]
    assert sorted(port.external_name for port in surface.outputs) == ["aux", "value"]


def test_pipeline_registry_explicit_surface_selectors_support_named_flow_ids():
    @register_pipeline(
        "test_pipeline_registry_explicit_surface",
        surface_policy="explicit",
        input_ports=["processor.bias"],
        output_ports=["source.aux"],
        overwrite=True,
    )
    def build():
        with PipelineBuilder("test_pipeline_registry_explicit_surface") as ctx:
            src = (RichSource() @ Rate(hz=10)).named("source")
            proc = (RichProc() @ Rate(hz=10)).named("processor")
            src.then(proc, map={"value": "value"}, sync=Latest())
            return ctx

    surface = build_pipeline_surface("test_pipeline_registry_explicit_surface")
    assert [port.node_id for port in surface.inputs] == ["processor"]
    assert [port.port for port in surface.inputs] == ["bias"]
    assert [port.node_id for port in surface.outputs] == ["source"]
    assert [port.port for port in surface.outputs] == ["aux"]
    assert [port.external_name for port in surface.inputs] == ["bias"]
    assert [port.external_name for port in surface.outputs] == ["aux"]


def test_pipeline_select_flow_and_get_flow_dict_use_stable_ids():
    pipe = Pipeline("test_pipeline_select_flow")
    with pipe:
        src = (RichSource() @ Rate(hz=10)).named("source")
        proc = (RichProc() @ Rate(hz=10)).named("processor")
        src.then(proc, map={"value": "value"}, sync=Latest())

    assert set(pipe.get_flow_dict()) == {"source", "processor"}
    assert pipe.select_flow("source") is src
    assert pipe.select_flow("processor") is proc
    assert pipe.select_flow("RichProc") is proc


def test_pipeline_replace_preserves_flow_selector_by_default():
    pipe = Pipeline("test_pipeline_replace_keeps_selector")
    with pipe:
        src = (CountingRichSource() @ Rate(hz=10)).named("source")
        proc = (RichProc() @ Rate(hz=10)).named("processor")
        src.then(proc, map={"value": "value"}, sync=Latest())

    replacement = ReplacementProc() @ Rate(hz=10)
    pipe.replace(proc, replacement)

    pipe.inject_input("processor", "bias", 4, timestamp=0.0)
    result = pipe.step(now=0.0)

    assert pipe.select_flow("processor") is replacement
    assert pipe.get_node_id(replacement) == "processor"
    assert result.outputs["processor"].value == 15

    ir = pipe.validate()
    assert any(node.id == "processor" and node.type == "ReplacementProc" for node in ir.nodes)



def test_pipeline_registry_can_build_flow_wrapper_from_surface():
    @register_pipeline("test_pipeline_registry_flow_wrapper", overwrite=True)
    def build():
        with PipelineBuilder("test_pipeline_registry_flow_wrapper") as ctx:
            src = (CountingRichSource() @ Rate(hz=10)).named("source")
            proc = (RichProc() @ Rate(hz=10)).named("processor")
            src.then(proc, map={"value": "value"}, sync=Latest())
            return ctx

    flow = build_pipeline_flow("test_pipeline_registry_flow_wrapper")
    out1 = flow.step(flow.input_type(bias=4))
    out2 = flow.step(flow.input_type(bias=4))
    flow.finalize()

    assert out1.value == 5
    assert out1.aux == 9
    assert out2.value == 6
    assert out2.aux == 9
    assert [port.external_name for port in flow.surface.inputs] == ["bias"]


def test_pipeline_registry_flow_wrapper_can_be_nested_in_outer_pipeline(monkeypatch):
    from retriever.rt.stepper import PipelineStepper

    step_calls: list[float | None] = []
    original_step = PipelineStepper.step

    def spy_step(self, *, now=None, dt=None):
        step_calls.append(now)
        return original_step(self, now=now, dt=dt)

    monkeypatch.setattr(PipelineStepper, "step", spy_step)

    @register_pipeline("test_pipeline_registry_nested_wrapper", overwrite=True)
    def build():
        with PipelineBuilder("test_pipeline_registry_nested_wrapper") as ctx:
            src = (CountingRichSource() @ Rate(hz=10)).named("source")
            proc = (RichProc() @ Rate(hz=10)).named("processor")
            src.then(proc, map={"value": "value"}, sync=Latest())
            return ctx

    outer = Pipeline("test_pipeline_registry_outer")
    with outer:
        bias = (BiasSource(bias=4) @ Rate(hz=10)).named("bias")
        stage = (build_pipeline_flow("test_pipeline_registry_nested_wrapper") @ Rate(hz=10)).named("stage")
        bias.then(stage, sync=Latest())

    try:
        ir = outer.validate()
        assert all(not node.config.get("in_process_only") for node in ir.nodes)
        assert "stage" not in {node.id for node in ir.nodes}
        assert {"bias", "stage__source", "stage__processor"} <= {node.id for node in ir.nodes}
        assert any(
            edge.source.node == "bias"
            and edge.destination.node == "stage__processor"
            and edge.destination.port == "bias"
            for edge in ir.edges
        )

        result = outer.step(now=7.0)
        assert result.outputs["stage"].value == 5
        assert result.outputs["stage"].aux == 9
        assert len(step_calls) >= 2
        assert all(call == 7.0 for call in step_calls)
    finally:
        outer.close_stepper()


def test_pipeline_registry_flow_wrapper_uses_outer_step_time_zero():
    @register_pipeline("test_pipeline_registry_nested_wrapper_t0", overwrite=True)
    def build():
        with PipelineBuilder("test_pipeline_registry_nested_wrapper_t0") as ctx:
            src = (CountingRichSource() @ Rate(hz=10)).named("source")
            proc = (RichProc() @ Rate(hz=10)).named("processor")
            src.then(proc, map={"value": "value"}, sync=Latest())
            return ctx

    outer = Pipeline("test_pipeline_registry_outer_t0")
    with outer:
        bias = (BiasSource(bias=4) @ Rate(hz=10)).named("bias")
        stage = (build_pipeline_flow("test_pipeline_registry_nested_wrapper_t0") @ Rate(hz=10)).named("stage")
        bias.then(stage, sync=Latest())

    try:
        # now=0.0 must be used as the inner step time, not replaced by wall-clock time;
        # otherwise the values held at t=0 look like future events at t=0.1.
        values = [outer.step(now=t).outputs["stage"].value for t in (0.0, 0.1)]
    finally:
        outer.close_stepper()
    assert values == [5, 6]


def _add_shared_latest_processor(name, *, proc_type=RichProc, clock=None):
    src = (PulseOnce() @ Rate(hz=10)).named("source")
    bias = (BiasSource(bias=4) @ Rate(hz=10)).named("bias")
    proc = (proc_type() @ (clock if clock is not None else Rate(hz=10))).named(name)
    src.then(proc, map={"go": "value"}, sync=Latest())
    bias.then(proc, sync=Latest())
    return proc


def _shared_latest_wrapper(name, *, proc_type=RichProc, clock=None):
    @register_pipeline(
        name,
        surface_policy="explicit",
        input_ports=["processor.value"],
        output_ports=["processor.value"],
        overwrite=True,
    )
    def build():
        with PipelineBuilder(name) as ctx:
            _add_shared_latest_processor("processor", proc_type=proc_type, clock=clock)
            return ctx

    return build_pipeline_flow(name)


def test_pipeline_registry_flow_wrapper_lowering_normalizes_exposed_connected_inputs():
    outer = Pipeline("test_pipeline_registry_outer_connected_input")
    with outer:
        external = (BiasSource(bias=100) @ Rate(hz=10)).named("external")
        wrapper = _shared_latest_wrapper("test_pipeline_registry_flow_wrapper_connected_input")
        stage = (wrapper @ Rate(hz=10)).named("stage")
        external.then(stage, map={"bias": "value"}, sync=Latest())

    ir = outer.validate()
    value_edges = [
        edge
        for edge in ir.edges
        if edge.destination.node == "stage__processor"
        and IR.get_logical_port(edge.destination.port) == "value"
    ]

    assert len(value_edges) == 2
    assert {edge.source.node for edge in value_edges} == {"external", "stage__source"}
    assert all(IR.is_fan_in_port(edge.destination.port) for edge in value_edges)
    first, second = _collect_values(outer, "stage", steps=2)
    # Equal timestamps resolve according to backend-specific arrival order.
    assert first in {5, 104}
    assert second == 104


@pytest.mark.parametrize(
    ("timestamp", "expected"),
    [(-0.5, [5, 5, 5]), (0.05, [5, 1004, 1004])],
    ids=["older-than-internal", "newer-than-internal"],
)
def test_pipeline_flow_wrapper_matches_flat_shared_latest_injection(timestamp, expected):
    injections = [None, (1000, timestamp), None]
    assert _step_shared_latest_inputs(nested=False, injections=injections) == expected
    assert _step_shared_latest_inputs(nested=True, injections=injections) == expected


def _step_shared_latest_inputs(*, nested, injections, proc_type=RichProc, clock=None):
    pipe = Pipeline("test_shared_latest_injection")
    with pipe:
        if nested:
            wrapper = _shared_latest_wrapper(
                "test_shared_latest_injection_inner", proc_type=proc_type, clock=clock
            )
            (wrapper @ Rate(hz=10)).named("stage")
        else:
            _add_shared_latest_processor("stage", proc_type=proc_type, clock=clock)

    try:
        values = []
        for index, injection in enumerate(injections):
            if injection is not None:
                value, timestamp = injection
                pipe.inject_input("stage", "value", value, timestamp=timestamp)
            output = pipe.step(now=index / 10).outputs.get("stage")
            values.append(output.value if output is not None else None)
        return values
    finally:
        pipe.close_stepper()


@pytest.mark.parametrize(
    ("clock", "expected"),
    [(Rate(hz=10), [5, 5, 5, 5]), (Trigger("value"), [5, 5, None, None])],
    ids=["rate", "trigger"],
)
def test_pipeline_flow_wrapper_does_not_redeliver_latest_after_discard(clock, expected):
    injections = [(1000, 0.0), (7, -0.5), None, None]
    assert _step_shared_latest_inputs(nested=False, injections=injections, clock=clock) == expected
    assert _step_shared_latest_inputs(nested=True, injections=injections, clock=clock) == expected


def test_pipeline_flow_wrapper_delivers_a_second_event_with_the_same_timestamp():
    injections = [(1000, 0.0), (7, 0.0), None, None]
    expected = [5, 11, 11, 11]
    assert _step_shared_latest_inputs(nested=False, injections=injections) == expected
    assert _step_shared_latest_inputs(nested=True, injections=injections) == expected


def test_pipeline_flow_wrapper_holds_internal_sample_until_shared_future_input_is_visible():
    class MissingValueProc(RichProc):
        def step(self, input: RichIn) -> ProcOut:
            value = input.value if input.value is not None else -1000
            return ProcOut(value=value + input.bias)

    injections = [None, (1000, 0.25), None, None]
    flat = _step_shared_latest_inputs(nested=False, injections=injections, proc_type=MissingValueProc)
    nested = _step_shared_latest_inputs(nested=True, injections=injections, proc_type=MissingValueProc)
    assert flat == [5, -996, -996, 1004]
    assert nested == [5, 5, 5, 1004]


def test_pipeline_registry_flow_wrapper_lowering_rejects_adapter_mismatch():
    @register_pipeline(
        "test_pipeline_registry_flow_wrapper_connected_input_mismatch",
        surface_policy="explicit",
        input_ports=["processor.value"],
        output_ports=["processor.value"],
        overwrite=True,
    )
    def build():
        with PipelineBuilder("test_pipeline_registry_flow_wrapper_connected_input_mismatch") as ctx:
            src = (CountingRichSource() @ Rate(hz=10)).named("source")
            bias = (BiasSource(bias=4) @ Rate(hz=10)).named("bias")
            proc = (RichProc() @ Rate(hz=10)).named("processor")
            src.then(proc, map={"value": "value"}, sync=Latest())
            bias.then(proc, sync=Latest())
            return ctx

    outer = Pipeline("test_pipeline_registry_outer_connected_input_mismatch")
    with outer:
        external = (Source() @ Rate(hz=10)).named("external")
        stage = (
            build_pipeline_flow("test_pipeline_registry_flow_wrapper_connected_input_mismatch")
            @ Rate(hz=10)
        ).named("stage")
        external.then(stage, sync=Hold())

    with pytest.raises(IRError, match="Fan-in adapter mismatch"):
        outer.validate()


def test_pipeline_flow_wrapper_rejects_window_on_shared_input_when_stepped():
    name = "test_pipeline_flow_wrapper_shared_window"

    @register_pipeline(
        name, surface_policy="explicit", input_ports=["processor.value"],
        output_ports=["processor.value"], overwrite=True,
    )
    def build():
        with PipelineBuilder(name) as ctx:
            source = CountingRichSource() @ Rate(hz=1)
            bias = BiasSource(bias=4) @ Rate(hz=1)
            proc = (RichProc() @ Rate(hz=1)).named("processor")
            source.then(proc, map={"value": "value"}, sync=Window(duration=1.5, buffer_size=8))
            bias.then(proc, sync=Latest())
            return ctx

    outer = Pipeline("shared_window")
    with outer:
        upstream = Source() @ Rate(hz=1)
        stage = (build_pipeline_flow(name) @ Rate(hz=1)).named("stage")
        upstream.then(stage, sync=Window(duration=1.5, buffer_size=8))

    outer.validate()  # The flattened graph can combine both raw input streams.
    try:
        with pytest.raises(FlowError, match=r"'stage'.*'value'.*Window.*requires Latest"):
            outer.step(now=0.0)
    finally:
        outer.close_stepper()


def test_pipeline_registry_flow_wrapper_runs_on_multiprocessing_backend():
    @register_pipeline("test_pipeline_registry_flow_wrapper_mp", overwrite=True)
    def build():
        with PipelineBuilder("test_pipeline_registry_flow_wrapper_mp") as ctx:
            src = (CountingRichSource() @ Rate(hz=10)).named("source")
            proc = (RichProc() @ Rate(hz=10)).named("processor")
            src.then(proc, map={"value": "value"}, sync=Latest())
            return ctx

    outer = Pipeline("test_pipeline_registry_outer_mp")
    with outer:
        bias = (BiasSource(bias=4) @ Rate(hz=10)).named("bias")
        stage = (build_pipeline_flow("test_pipeline_registry_flow_wrapper_mp") @ Rate(hz=10)).named("stage")
        bias.then(stage, sync=Latest())

    outer.run(backend="multiprocessing", duration=0.05)


def test_pipeline_registry_flow_wrapper_unlowered_ir_stays_backend_guarded():
    @register_pipeline("test_pipeline_registry_flow_wrapper_guarded", overwrite=True)
    def build():
        with PipelineBuilder("test_pipeline_registry_flow_wrapper_guarded") as ctx:
            src = (CountingRichSource() @ Rate(hz=10)).named("source")
            proc = (RichProc() @ Rate(hz=10)).named("processor")
            src.then(proc, map={"value": "value"}, sync=Latest())
            return ctx

    outer = Pipeline("test_pipeline_registry_outer_guarded")
    with outer:
        bias = (BiasSource(bias=4) @ Rate(hz=10)).named("bias")
        stage = (build_pipeline_flow("test_pipeline_registry_flow_wrapper_guarded") @ Rate(hz=10)).named(
            "stage"
        )
        bias.then(stage, sync=Latest())

    ir = outer.validate(lower_composite_flows=False)
    with pytest.raises(ValueError, match="stage"):
        execute_ir(ir, backend="multiprocessing", duration=0.01)


def test_pipeline_registry_flow_wrapper_respects_explicit_surface():
    @register_pipeline(
        "test_pipeline_registry_flow_wrapper_explicit",
        surface_policy="explicit",
        input_ports=["processor.bias"],
        output_ports=["source.aux"],
        overwrite=True,
    )
    def build():
        pipe = Pipeline("test_pipeline_registry_flow_wrapper_explicit")
        with pipe:
            src = (RichSource() @ Rate(hz=10)).named("source")
            proc = (RichProc() @ Rate(hz=10)).named("processor")
            src.then(proc, map={"value": "value"}, sync=Latest())
        return pipe

    flow = build_pipeline_flow("test_pipeline_registry_flow_wrapper_explicit")
    out = flow.step(flow.input_type(bias=3))
    flow.finalize()

    assert set(flow.input_type.__dataclass_fields__.keys()) == {"bias"}
    assert set(flow.output_type.__dataclass_fields__.keys()) == {"aux"}
    assert out.aux == 9


def test_pipeline_registry_flow_wrapper_rejects_ir_only_factories():
    @register_pipeline("test_pipeline_registry_flow_wrapper_ir_only", overwrite=True)
    def build():
        with PipelineBuilder("test_pipeline_registry_flow_wrapper_ir_only") as ctx:
            src = RichSource() @ Rate(hz=10)
            return ctx.validate()

    with pytest.raises(TypeError, match="requires a live Pipeline or PipelineBuilder"):
        build_pipeline_flow("test_pipeline_registry_flow_wrapper_ir_only")


# A nested Pipeline-Flow must behave like its flattened inner Flows when stepped
# in-process: held boundary inputs must not re-trigger inner Trigger flows, and
# outputs must only carry values the inner flows produced in that step.


@io
class GoOut:
    go: int


@io
class GateOut:
    value: int


class PulseOnce(Flow[None, GoOut]):
    """Emits one event on its first step and nothing afterwards."""

    def reset(self) -> None:
        self.count = 0

    def step(self, _):  # type: ignore[override]
        self.count += 1
        return GoOut(go=1) if self.count == 1 else None


class Gate(Flow[GoOut, GateOut]):
    def step(self, input: GoOut) -> GateOut:
        return GateOut(value=input.go)


class CountArrivals(Flow[GateOut, None]):
    def step(self, input: GateOut) -> None:
        return None


def _register_gate_pipeline(name: str) -> None:
    @register_pipeline(name, overwrite=True)
    def build():
        with PipelineBuilder(name) as ctx:
            (Gate() @ Trigger("go")).named("gate")
            return ctx


def _count_executions(outer: Pipeline, node_id: str, steps: int) -> tuple[list[int], list[bool]]:
    """Step `outer` in-process; return how often `node_id` ran and whether `stage`/`gate` emitted."""
    ran: list[int] = []
    emitted: list[bool] = []
    try:
        for k in range(steps):
            result = outer.step(now=0.1 * k)
            ran.append(int(node_id in result.executed))
            out = result.outputs.get("stage", result.outputs.get("gate"))
            emitted.append(out is not None and out._has_signal("value"))
    finally:
        outer.close_stepper()
    return ran, emitted


@pytest.mark.parametrize("wrapper_clock", [Rate(hz=10), Trigger("go")])
def test_pipeline_flow_wrapper_matches_flattened_flows_in_process(wrapper_clock):
    _register_gate_pipeline("test_pipeline_flow_wrapper_gate")

    flat = Pipeline("test_pipeline_flow_wrapper_gate_flat")
    with flat:
        pulse = (PulseOnce() @ Rate(hz=10)).named("pulse")
        gate = (Gate() @ Trigger("go")).named("gate")
        counter = (CountArrivals() @ Trigger("value")).named("counter")
        pulse.then(gate, sync=Latest())
        gate.then(counter, sync=Latest())

    grouped = Pipeline("test_pipeline_flow_wrapper_gate_grouped")
    with grouped:
        pulse = (PulseOnce() @ Rate(hz=10)).named("pulse")
        stage = (build_pipeline_flow("test_pipeline_flow_wrapper_gate") @ wrapper_clock).named("stage")
        counter = (CountArrivals() @ Trigger("value")).named("counter")
        pulse.then(stage, sync=Latest())
        stage.then(counter, sync=Latest())

    flat_ran, flat_emitted = _count_executions(flat, "counter", steps=5)
    grouped_ran, grouped_emitted = _count_executions(grouped, "counter", steps=5)

    assert flat_ran == [1, 0, 0, 0, 0]
    assert flat_emitted == [True, False, False, False, False]
    assert grouped_ran == flat_ran
    assert grouped_emitted == flat_emitted


class BiasOnce(Flow[None, BiasOut]):
    """Emits bias=4 on its first step and nothing afterwards."""

    def reset(self) -> None:
        self.count = 0

    def step(self, _):  # type: ignore[override]
        self.count += 1
        return BiasOut(bias=4) if self.count == 1 else None


def _collect_values(outer: Pipeline, node_id: str, steps: int) -> list[int | None]:
    values: list[int | None] = []
    try:
        for k in range(steps):
            out = outer.step(now=0.1 * k).outputs.get(node_id)
            values.append(out.value if out is not None and out._has_signal("value") else None)
    finally:
        outer.close_stepper()
    return values


def test_pipeline_flow_wrapper_keeps_inner_rate_clocks_under_trigger_wrapper():
    @register_pipeline("test_pipeline_flow_wrapper_inner_rate", overwrite=True)
    def build():
        with PipelineBuilder("test_pipeline_flow_wrapper_inner_rate") as ctx:
            src = (CountingRichSource() @ Rate(hz=10)).named("source")
            proc = (RichProc() @ Rate(hz=10)).named("processor")
            src.then(proc, map={"value": "value"}, sync=Latest())
            return ctx

    flat = Pipeline("test_pipeline_flow_wrapper_inner_rate_flat")
    with flat:
        bias = (BiasOnce() @ Rate(hz=10)).named("bias")
        src = (CountingRichSource() @ Rate(hz=10)).named("source")
        proc = (RichProc() @ Rate(hz=10)).named("processor")
        src.then(proc, map={"value": "value"}, sync=Latest())
        bias.then(proc, sync=Latest())

    grouped = Pipeline("test_pipeline_flow_wrapper_inner_rate_grouped")
    with grouped:
        bias = (BiasOnce() @ Rate(hz=10)).named("bias")
        stage = (build_pipeline_flow("test_pipeline_flow_wrapper_inner_rate") @ Trigger("bias")).named(
            "stage"
        )
        bias.then(stage, sync=Latest())

    # The inner Rate flows keep running after the one bias event; the bias is held.
    assert _collect_values(flat, "processor", steps=5) == [5, 6, 7, 8, 9]
    assert _collect_values(grouped, "stage", steps=5) == [5, 6, 7, 8, 9]


def test_pipeline_flow_wrapper_direct_step_returns_only_fresh_outputs():
    _register_gate_pipeline("test_pipeline_flow_wrapper_gate_direct")
    flow = build_pipeline_flow("test_pipeline_flow_wrapper_gate_direct")
    try:
        first = flow.step(flow.input_type(go=1))
        second = flow.step(None)
    finally:
        flow.finalize()

    assert first.value == 1
    assert not second._has_signal("value")


def _hold_outputs(clock, debounce, *, nested):
    from retriever.flow.types import TimedBuffer
    from retriever.rt.stepper import replay_flow

    name = "test_pipeline_flow_wrapper_hold"

    @register_pipeline(name, overwrite=True)
    def build():
        with PipelineBuilder(name) as ctx:
            (RichProc() @ clock).named("processor")
            return ctx

    times = (0.0, 0.5, 0.75, 1.0, 1.25)
    values = TimedBuffer(zip(times, (
        SourceOut(value=100), SourceOut(), SourceOut(value=102), SourceOut(), SourceOut(value=104),
    )))
    biases = TimedBuffer((now, BiasOut(bias=2 * index)) for index, now in enumerate(times, 1))
    pipe = Pipeline(name)
    with pipe:
        value = replay_flow(values, output_type=SourceOut) @ Rate(hz=1)
        bias = replay_flow(biases, output_type=BiasOut) @ Rate(hz=1)
        if nested:
            proc = (build_pipeline_flow(name) @ Rate(hz=1)).named("stage")
        else:
            proc = (RichProc() @ clock).named("stage")
        value.then(proc, sync=Latest())
        bias.then(proc, sync=Hold(debounce=debounce))

    try:
        outputs = [pipe.step(now=now).outputs.get("stage") for now in times]
        return [output.value if output is not None else None for output in outputs]
    finally:
        pipe.close_stepper()


def test_pipeline_flow_wrapper_rejects_debounced_hold_on_non_trigger_port():
    assert _hold_outputs(Trigger("value"), 0.5, nested=False) == [102, None, 108, None, 114]
    with pytest.raises(FlowError, match=r"'stage'.*'bias'.*Hold.*Trigger\('value'\)"):
        _hold_outputs(Trigger("value"), 0.5, nested=True)


@pytest.mark.parametrize(
    ("clock", "debounce", "expected"),
    [
        (Trigger("value"), 0.0, [102, None, 108, None, 114]),
        (Trigger("bias"), 0.5, [102, 104, 106, 110, 112]),
        (Rate(hz=1), 0.5, [102, 104, 106, 110, 112]),
    ],
    ids=["zero-debounce", "same-field-trigger", "rate"],
)
def test_pipeline_flow_wrapper_matches_flat_on_supported_hold_ports(clock, debounce, expected):
    assert _hold_outputs(clock, debounce, nested=False) == expected
    assert _hold_outputs(clock, debounce, nested=True) == expected


class TwoBiasEvents(Flow[None, BiasOut]):
    def reset(self) -> None:
        self.index = 0

    def step(self, _):
        self.index += 1
        return BiasOut(bias=2 * self.index) if self.index <= 2 else None


@pytest.mark.parametrize("replay", [False, True], ids=["live", "replay"])
@pytest.mark.parametrize("triggered", [False, True], ids=["rate", "trigger"])
def test_pipeline_flow_wrapper_matches_flat_window_sampling(replay, triggered):
    from retriever.flow.types import TimedBuffer
    from retriever.rt.stepper import replay_flow

    name = "test_pipeline_flow_wrapper_window"
    clock = Trigger("bias") if triggered else Rate(hz=1)

    def add_processor():
        source = (CountingRichSource() @ Rate(hz=1)).named("source")
        proc = (RichProc() @ clock).named("processor")
        source.then(proc, map={"value": "value"}, sync=Latest())
        return proc

    @register_pipeline(name, overwrite=True)
    def build():
        with PipelineBuilder(name) as ctx:
            add_processor()
            return ctx

    def outputs(nested):
        pipe = Pipeline(f"{name}_{'nested' if nested else 'flat'}")
        with pipe:
            if replay:
                buffer = TimedBuffer([(0.0, BiasOut(bias=2)), (1.0, BiasOut(bias=4))])
                bias_flow = replay_flow(buffer, output_type=BiasOut)
            else:
                bias_flow = TwoBiasEvents()
            bias = (bias_flow @ Rate(hz=1)).named("bias")
            if nested:
                stage = (build_pipeline_flow(name) @ Rate(hz=1)).named("stage")
            else:
                stage = add_processor()
            bias.then(stage, sync=Window(duration=1.5, agg="first", buffer_size=8))

        node_id = "stage" if nested else "processor"
        values = []
        try:
            for now in (0.0, 1.0, 2.0):
                result = pipe.step(now=now)
                output = result.outputs.get(node_id)
                values.append(output.value if output is not None else None)
        finally:
            pipe.close_stepper()
        return values

    expected = [3, 4, None] if triggered else [3, 4, 7]
    assert outputs(nested=False) == expected
    assert outputs(nested=True) == expected


def _step_gate_injections(*, nested, injections, times=(0.0, 1.0, 2.0)):
    name = "test_pipeline_flow_wrapper_gate_injections"
    pipe = Pipeline(name)
    with pipe:
        if nested:
            _register_gate_pipeline(name)
            (build_pipeline_flow(name) @ Rate(hz=10)).named("stage")
        else:
            (Gate() @ Trigger("go")).named("stage")

    try:
        values = []
        for now, injection in zip(times, injections, strict=True):
            if injection is not None:
                value, timestamp = injection
                pipe.inject_input("stage", "go", value, timestamp=timestamp)
            output = pipe.step(now=now).outputs.get("stage")
            values.append(output.value if output is not None else None)
        return values
    finally:
        pipe.close_stepper()


def test_pipeline_flow_wrapper_matches_flat_when_insert_discards_arrival():
    injections = [(1, 0.0), (2, -1.0), None]
    assert _step_gate_injections(nested=False, injections=injections) == [1, 1, None]
    assert _step_gate_injections(nested=True, injections=injections) == [1, 1, None]


@pytest.mark.parametrize("timestamp", [0.5, 1.0])
def test_pipeline_flow_wrapper_forwards_input_when_its_timestamp_becomes_visible(timestamp):
    injections = [(1, timestamp), None, None]
    # Flat Trigger consumes the raw arrival at t=0, before Latest can sample it.
    assert _step_gate_injections(nested=False, injections=injections) == [None, None, None]
    assert _step_gate_injections(nested=True, injections=injections) == [None, 1, None]


def test_pipeline_flow_wrapper_waits_for_default_timestamp_after_rewind():
    times = (5.0, 5.5, 1.0, 2.0, 6.0)
    injections = [None, None, (7, None), None, None]
    assert _step_gate_injections(nested=False, injections=injections, times=times) == [None] * 5
    assert _step_gate_injections(nested=True, injections=injections, times=times) == [None] * 4 + [7]


@pytest.mark.parametrize("debounce", [0.0, 0.5, None], ids=["hold", "debounced-hold", "linear"])
def test_pipeline_flow_wrapper_defers_future_arrival_for_hold_and_linear(debounce):
    from retriever.flow.adapter import Linear
    from retriever.flow.types import TimedBuffer
    from retriever.rt.stepper import replay_flow

    name = "test_pipeline_flow_wrapper_future_sample"

    @register_pipeline(name, overwrite=True)
    def build():
        with PipelineBuilder(name) as ctx:
            (RichProc() @ Trigger("bias")).named("processor")
            return ctx

    times = (0.0, 0.5, 0.75, 1.0, 1.25)

    def outputs(*, nested):
        pipe = Pipeline(name)
        with pipe:
            values = TimedBuffer(
                (now, SourceOut(value=100 + index)) for index, now in enumerate(times)
            )
            source = replay_flow(values, output_type=SourceOut) @ Rate(hz=1)
            bias = replay_flow(TimedBuffer(), output_type=BiasOut) @ Rate(hz=1)
            consumer = build_pipeline_flow(name) @ Rate(hz=1) if nested else RichProc() @ Trigger("bias")
            consumer.named("stage")
            source.then(consumer, sync=Latest())
            bias.then(consumer, sync=Linear() if debounce is None else Hold(debounce=debounce))

        try:
            pipe.inject_input("stage", "bias", 50, timestamp=0.6)
            samples = [pipe.step(now=now).outputs.get("stage") for now in times]
            return [sample.value if sample is not None else None for sample in samples]
        finally:
            pipe.close_stepper()

    assert outputs(nested=False) == [150, None, None, None, None]
    assert outputs(nested=True) == [None, None, 152, None, None]


def test_direct_wrapper_call_does_not_inherit_another_wrappers_input_state():
    _register_gate_pipeline("test_direct_wrapper_call_inside_step")
    gate = build_pipeline_flow("test_direct_wrapper_call_inside_step")

    class CallGate(Flow[None, GateOut]):
        def step(self, _):
            result = gate.step(gate.input_type(go=7))
            return GateOut(value=result.value) if result._has_signal("value") else None

    @register_pipeline("test_wrapper_containing_direct_call", overwrite=True)
    def build():
        with PipelineBuilder("test_wrapper_containing_direct_call") as ctx:
            (CallGate() @ Rate(hz=10)).named("caller")
            return ctx

    outer = Pipeline("test_wrapper_direct_call_outer")
    with outer:
        (build_pipeline_flow("test_wrapper_containing_direct_call") @ Rate(hz=10)).named("stage")

    try:
        assert _collect_values(outer, "stage", steps=2) == [7, 7]
    finally:
        gate.finalize()
