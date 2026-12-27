"""Regression tests for the narrowed top-level `retriever` public API surface."""

import subprocess
import sys
from importlib import import_module

import pytest

import retriever
from retriever import Flow, Pipeline, Rate, io


EXPECTED_CORE_ALL = {
    "Flow",
    "Rate",
    "Clock",
    "Trigger",
    "Hybrid",
    "Tick",
    "Latest",
    "Prev",
    "Hold",
    "Window",
    "Events",
    "Pipeline",
    "RecordConfig",
    "VizConfig",
    "io",
    "compose",
    "select",
    "TemporalFlow",
    "PipelineBuilder",
    "Stream",
    "stream",
    "behavior",
    "event_stream",
    "Behavior",
    "EventStream",
}


def test_top_level_all_is_compact_and_exact():
    assert set(retriever.__all__) == EXPECTED_CORE_ALL
    assert len(retriever.__all__) <= 26


@pytest.mark.parametrize("name,target", sorted(retriever._DEPRECATED_EXPORTS.items()))
def test_deprecated_top_level_exports_warn_and_resolve(name: str, target: tuple[str, str]):
    mod_name, attr_name = target
    canonical = getattr(import_module(mod_name), attr_name)
    with pytest.warns(DeprecationWarning, match=mod_name):
        resolved = getattr(retriever, name)
    assert resolved is canonical


def test_a_star_import_of_flow_needs_no_numpy():
    # NumPy is optional. None in sys.modules makes its import fail.
    code = "import sys; sys.modules['numpy'] = None\nfrom retriever.flow import *\nFlow, always"
    subprocess.run([sys.executable, "-B", "-c", code], check=True)


def test_unknown_top_level_attribute_raises():
    with pytest.raises(AttributeError):
        _ = retriever.definitely_not_a_retriever_symbol


@pytest.mark.parametrize(
    "submodule_name",
    ["registry", "storage", "sim", "temporal", "verify", "rt", "config", "recording"],
)
def test_lazy_submodule_namespaces_resolve_without_warning(submodule_name: str, recwarn):
    resolved = getattr(retriever, submodule_name)
    assert resolved is import_module(f"retriever.{submodule_name}")
    assert submodule_name not in retriever.__all__
    dep_warnings = [w for w in recwarn if issubclass(w.category, DeprecationWarning)]
    assert not dep_warnings


def test_dir_exposes_core_and_lazy_submodules_without_eager_import():
    names = set(dir(retriever))
    assert set(retriever.__all__) <= names
    assert retriever._LAZY_SUBMODULES <= names
    assert "__version__" in names
    assert "register_flow" not in names


@io
class _DummyOut:
    v: int


class _DummySrc(Flow[None, _DummyOut]):
    def step(self, _):  # type: ignore[override]
        return _DummyOut(v=1)


def test_pipeline_deprecated_aliases_warn(tmp_path):
    pipe = Pipeline("deprecated_aliases")
    with pipe:
        src = _DummySrc() @ Rate(hz=10)

    with pytest.warns(DeprecationWarning, match="graph\\(\\)"):
        graph = pipe.get_graph()
    assert graph is pipe.graph()

    rec_path = tmp_path / "rec.pkl.gz"
    with pytest.warns(DeprecationWarning, match="record\\(\\)"):
        buf = pipe.record_to(src, rec_path, steps=2)
    assert len(buf) == 2

    with pytest.warns(DeprecationWarning, match="replay\\(\\)"):
        pipe.replay_from(rec_path, [src])
