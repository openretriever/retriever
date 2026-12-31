from __future__ import annotations

import pytest

from retriever.error import ErrCode, FlowError
from retriever.flow import Flow, Latest, Pipeline, Trigger, io
from retriever.flow.clock import AdaptiveRate, EventClock, TimelineClock
from retriever.flow.types import EventStream
from retriever.ir.core import IRNode
from retriever.rt.backend.dora.scheduler import DoraScheduler
from retriever.rt.backend.multiprocessing.scheduler import MPScheduler


@io
class Value:
    x: int


class Source(Flow[None, Value]):
    def step(self, _):
        return Value(x=1)


class Copy(Flow[Value, Value]):
    def step(self, value):
        return value


CLOCKS = {
    "AdaptiveRate": lambda: AdaptiveRate(target=10, min=1, max=20),
    "EventClock": lambda: EventClock(EventStream.empty()),
    "TimelineClock": lambda: TimelineClock([0.1]),
}
clocks = pytest.mark.parametrize("name", CLOCKS)


def make_pipeline(clock) -> Pipeline:
    pipe = Pipeline("unsupported_clock")
    pipe.connect(Source() @ clock, Copy() @ Trigger("x"), sync=Latest())
    return pipe


def assert_unsupported(excinfo, name: str) -> None:
    assert excinfo.value.code == ErrCode.FLOW_CLOCK_INVALID
    assert f"{name} is not supported by any execution backend" in str(excinfo.value)


@clocks
def test_validate_rejects(name) -> None:
    with pytest.raises(FlowError) as excinfo:
        make_pipeline(CLOCKS[name]()).validate()
    assert_unsupported(excinfo, name)


@clocks
@pytest.mark.parametrize("backend", ["multiprocessing", "dora", "in-process"])
def test_run_rejects_before_launch(name, backend, monkeypatch) -> None:
    def launched(*args, **kwargs):
        raise AssertionError("backend launched")

    monkeypatch.setattr("retriever.rt.runtime.execute_ir", launched)
    with pytest.raises(FlowError) as excinfo:
        make_pipeline(CLOCKS[name]()).run(backend=backend, duration=0.1, blocking=True)
    assert_unsupported(excinfo, name)


@clocks
def test_step_rejects(name) -> None:
    with pytest.raises(FlowError) as excinfo:
        make_pipeline(CLOCKS[name]()).step(dt=0.1)
    assert_unsupported(excinfo, name)


@clocks
@pytest.mark.parametrize("scheduler", [MPScheduler, DoraScheduler])
def test_scheduler_rejects(name, scheduler) -> None:
    with pytest.raises(FlowError) as excinfo:
        scheduler(CLOCKS[name]()).next({})
    assert_unsupported(excinfo, name)


@clocks
def test_ir_clock_load_rejects(name) -> None:
    with pytest.raises(FlowError) as excinfo:
        IRNode.instantiate_clock({"clock": {name: {}}})
    assert_unsupported(excinfo, name)


@clocks
def test_nested_pipeline_rejects_inner_clock(name) -> None:
    inner = Pipeline("inner")
    copy = Copy() @ CLOCKS[name]()
    sink = Copy() @ Trigger("x")
    inner.connect(copy, sink, sync=Latest())
    with pytest.raises(FlowError) as excinfo:
        inner.as_flow(
            input_ports={"x": f"{inner.get_node_id(copy)}.x"},
            output_ports={"y": f"{inner.get_node_id(sink)}.x"},
        )
    assert_unsupported(excinfo, name)
