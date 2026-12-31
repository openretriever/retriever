from __future__ import annotations

from importlib import import_module


def test_full_pipeline_builds() -> None:
    module = import_module("examples.tutorial.a_flow_fundamentals.04_full_pipeline")
    ir = module.build_pipeline().validate()
    windows = [e.adapter["Window"] for e in ir.edges if "Window" in e.adapter]
    assert [(w["buffer_size"], w["duration"], w["agg"]) for w in windows] == [(10, 2.0, "mean")]
