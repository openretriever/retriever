from __future__ import annotations

import pytest

from retriever.flow import Flow, FlowConfig, Latest, Pipeline, Rate, io
from retriever.flow.config import ResourceSpec


@io
class Value:
    x: int


class Source(Flow[None, Value]):
    def step(self, _):
        return Value(x=1)


class Sink(Flow[Value, None]):
    def step(self, value):
        return None


def partitions(a, b, policy="strict"):
    clock = Rate(hz=10)
    pipe = Pipeline("resources")
    src = Source() @ FlowConfig(clock=clock, resources=a)
    dst = Sink() @ FlowConfig(clock=clock, resources=b)
    pipe.connect(src, dst, sync=Latest())
    return len(pipe.build_execution(policy=policy).partitions)


@pytest.mark.parametrize(
    ("a", "b", "count"),
    [
        (None, None, 1),
        (ResourceSpec(priority=1), ResourceSpec(priority=1), 1),
        (ResourceSpec(priority=1), ResourceSpec(priority=2), 2),
        (ResourceSpec(host_affinity=["a", "b"]), ResourceSpec(host_affinity=["b"]), 1),
        (ResourceSpec(host_affinity=["a"]), ResourceSpec(host_affinity=["b"]), 2),
        (ResourceSpec(host_affinity=["a"]), ResourceSpec(), 1),
    ],
)
def test_strict_policy_compares_resource_spec(a, b, count) -> None:
    assert partitions(a, b) == count


def test_aggressive_policy_ignores_resources() -> None:
    assert partitions(ResourceSpec(priority=1), ResourceSpec(priority=2), "aggressive") == 1
