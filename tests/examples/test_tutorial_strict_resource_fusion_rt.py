from __future__ import annotations

from importlib import import_module

import pytest


@pytest.mark.parametrize(
    ("case", "partitions"),
    [
        ("compatible", [["Source", "Scale", "Sink"]]),
        ("priority_mismatch", [["Source"], ["Scale"], ["Sink"]]),
        ("affinity_mismatch", [["Source"], ["Scale"], ["Sink"]]),
    ],
)
def test_strict_policy_respects_resources(case, partitions) -> None:
    module = import_module("examples.tutorial.e_resource_and_sync.04_strict_resource_fusion")
    graph = module.build_pipeline(case).build_execution(policy="strict")
    assert [p.node_ids for p in graph.partitions] == partitions
