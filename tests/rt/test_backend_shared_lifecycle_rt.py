"""Regression tests for shared backend worker lifecycle helpers."""

import pytest

from retriever.flow.clock import Rate
from retriever.ir.core import IRNode
from retriever.rt.backend._shared import ensure_runtime_flow_initialized
from retriever.rt.backend.multiprocessing.executor import MPExecutor


class _FailingInitFlow:
    def __init__(self) -> None:
        self.reset_called = False
        self.finalized = False

    def reset(self) -> None:
        self.reset_called = True
        raise RuntimeError("boom in reset")

    def finalize(self) -> None:
        self.finalized = True


def _dummy_ir_node() -> IRNode:
    return IRNode(
        id="n1",
        type="DummyFlow",
        module="dummy",
        init_config={},
        config={},
        viz_policy=None,
        inputs={},
        outputs={},
        successors=[],
        predecessors=[],
        service_handlers=[],
        service_callers=[],
    )


def test_ensure_runtime_flow_initialized_sets_flow_before_initialize(monkeypatch):
    flow = _FailingInitFlow()
    monkeypatch.setattr(
        "retriever.rt.backend._shared.instantiate_flow_from_node",
        lambda _node: flow,
    )

    class _DummyExecutor:
        node_id = "n1"
        flow = None
        flow_node = _dummy_ir_node()
        _is_controllable = False

    ex = _DummyExecutor()
    with pytest.raises(RuntimeError, match="boom in reset"):
        ensure_runtime_flow_initialized(ex)

    assert ex.flow is flow
    assert flow.reset_called is True


def test_mp_executor_finalizes_flow_when_initialize_raises(monkeypatch):
    flow = _FailingInitFlow()
    monkeypatch.setattr(
        "retriever.rt.backend._shared.instantiate_flow_from_node",
        lambda _node: flow,
    )

    executor = MPExecutor(
        node_id="n1",
        clock=Rate(10.0),
        flow_node=_dummy_ir_node(),
    )
    executor.run()

    assert executor.flow is flow
    assert flow.reset_called is True
    assert flow.finalized is True


def test_dora_executor_finalizes_flow_when_initialize_raises(monkeypatch):
    pytest.importorskip("dora")
    pytest.importorskip("pyarrow")
    from retriever.rt.backend.dora.executor import DoraExecutor

    flow = _FailingInitFlow()
    monkeypatch.setattr(
        "retriever.rt.backend._shared.instantiate_flow_from_node",
        lambda _node: flow,
    )

    executor = DoraExecutor(
        node_id="n1",
        clock=Rate(10.0),
        flow_node=_dummy_ir_node(),
    )
    executor.run()

    assert executor.flow is flow
    assert flow.reset_called is True
    assert flow.finalized is True
