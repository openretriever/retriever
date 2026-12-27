"""Central conceptual entrance for Retriever.

`retriever` re-exports the core authoring and execution entry points directly so
scripts and notebooks stay terse, while providing lazy namespace access to all
package layers from one unified front door:

- `retriever.flow` for authoring `Flow`, `Pipeline`, and stream compositions
- `retriever.temporal` for rules over time, live and on recordings
- `retriever.verify` for named checks, stage protocols, and reports on recordings
- `retriever.rt` for runtime and backend execution
- `retriever.sim` for closed-loop simulator workflows
- `retriever.storage` for tabular/tensor dataset storage
- `retriever.recording` for MCAP, Rerun, and recorded-run artifacts
- `retriever.registry` for discoverable flows, pipelines, and types
- `retriever.types` for shared payload and contract definitions
- `retriever.config` for process-wide defaults (`init`, `set_global_config`)
- `retriever.hub` for module/package hub helpers
"""

from importlib import import_module
from importlib.metadata import (
    PackageNotFoundError,
    packages_distributions as _packages_distributions,
    version as _package_version,
)
from types import ModuleType
from typing import TYPE_CHECKING, Any
import warnings

if TYPE_CHECKING:
    from retriever import config, hub, recording, registry, rt, sim, storage, temporal, verify


def _resolve_version() -> str:
    # Resolve the version from whichever installed distribution provides the
    # `retriever` import package, rather than assuming one dist name. Fall back
    # to a source-tree marker when running uninstalled.
    candidates: list[str] = []
    try:
        candidates = list(_packages_distributions().get("retriever", []))
    except Exception:
        candidates = []
    for dist in [*candidates, "retriever-core"]:
        try:
            return _package_version(dist)
        except PackageNotFoundError:
            continue
    return "0.0.0+local"


__version__ = _resolve_version()

from retriever.config import RecordConfig, VizConfig
from retriever.flow import (
    Clock,
    Flow,
    Hybrid,
    Pipeline,
    PipelineBuilder,
    Rate,
    TemporalFlow,
    Tick,
    Trigger,
    compose,
    io,
    select,
)
from retriever.flow.adapter import Events, Hold, Latest, Prev, Window
from retriever.flow.types import Behavior, EventStream, Stream, behavior, event_stream, stream

# Import built-in shared schema types so registry lookups are stable after plain `import retriever`.
from retriever.types import ClockDomain as _ClockDomain, SchemaRef as _SchemaRef, StreamId as _StreamId  # noqa: F401
# Import built-in domain typing packages so registry lookups are stable after plain `import retriever`.
from retriever.types import data as _data  # noqa: F401
from retriever.types import spatial as _spatial  # noqa: F401

_LAZY_SUBMODULES: frozenset[str] = frozenset(
    {"hub", "registry", "rt", "sim", "temporal", "verify", "storage", "config", "recording"}
)

_DEPRECATED_EXPORTS: dict[str, tuple[str, str]] = {
    # Process-wide default-pipeline / REPL helpers
    "connect": ("retriever.flow.pipeline", "connect"),
    "default_pipeline": ("retriever.flow.pipeline", "default_pipeline"),
    "reset_default_pipeline": ("retriever.flow.pipeline", "reset_default_pipeline"),
    "clear_default_pipeline": ("retriever.flow.pipeline", "clear_default_pipeline"),
    "run": ("retriever.flow.pipeline", "run"),
    "step": ("retriever.flow.pipeline", "step"),
    "reset": ("retriever.flow.pipeline", "reset"),
    "view": ("retriever.flow.pipeline", "view"),
    "init": ("retriever.config", "init"),
    "set_global_config": ("retriever.config", "set_global_config"),
    # Registry helpers
    "register_flow": ("retriever.registry", "register_flow"),
    "get_flow": ("retriever.registry", "get_flow"),
    "get_flow_class": ("retriever.registry", "get_flow_class"),
    "list_flows": ("retriever.registry", "list_flows"),
    "find_flows": ("retriever.registry", "find_flows"),
    "register_pipeline": ("retriever.registry", "register_pipeline"),
    "get_pipeline": ("retriever.registry", "get_pipeline"),
    "get_pipeline_factory": ("retriever.registry", "get_pipeline_factory"),
    "list_pipelines": ("retriever.registry", "list_pipelines"),
    "find_pipelines": ("retriever.registry", "find_pipelines"),
    "build_ir": ("retriever.registry", "build_ir"),
    "build_pipeline_flow": ("retriever.registry", "build_pipeline_flow"),
    "build_pipeline_surface": ("retriever.registry", "build_pipeline_surface"),
    "get_type_info": ("retriever.registry", "get_type_info"),
    "get_registered_types": ("retriever.registry", "get_registered_types"),
    "register_type": ("retriever.registry", "register_type"),
    "get_type": ("retriever.registry", "get_type"),
    "list_types": ("retriever.registry", "list_types"),
    "find_types": ("retriever.registry", "find_types"),
    "get_type_name": ("retriever.registry", "get_type_name"),
    "resolve_schema_ref": ("retriever.registry", "resolve_schema_ref"),
}


def __getattr__(name: str) -> Any:
    """Load submodule namespaces lazily or warn on deprecated top-level exports."""
    if name in _LAZY_SUBMODULES:
        module: ModuleType = import_module(f"retriever.{name}")
        globals()[name] = module
        return module

    target = _DEPRECATED_EXPORTS.get(name)
    if target is not None:
        mod_name, attr_name = target
        warnings.warn(
            f"retriever.{name} is deprecated at top level; import {attr_name} from {mod_name} instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        return getattr(import_module(mod_name), attr_name)

    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    """Expose core exports and lazy submodule namespaces for interactive discovery."""
    return sorted(set(__all__) | _LAZY_SUBMODULES | {"__version__"})


__all__ = [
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
]
