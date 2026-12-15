"""Registry for discoverable pipeline factories.

Pipeline factories are IR-first: they should return either a `Pipeline`/builder
that validates to IR, or an IR directly. The registry can also infer a
flow-like external surface from a pipeline so composed pipelines can be wrapped
and reused locally.
"""

from __future__ import annotations

import keyword
import logging
import re
import time
from collections.abc import Mapping
from dataclasses import dataclass, field, make_dataclass, replace
from typing import Any, Callable, Dict, Optional, Union, Iterable, Sequence, Tuple, Literal, Type

from retriever.flow.builder import PipelineBuilder
from retriever.ir import IR
from retriever._internal import load_plugins

PipelineFactory = Callable[..., Union[IR, PipelineBuilder]]
PortSelectors = Iterable[str] | Mapping[str, str]
logger = logging.getLogger(__name__)
_plugins_load_warning_emitted = False


def _ensure_plugins_loaded() -> None:
    global _plugins_load_warning_emitted
    # Best-effort plugin loading: enables external packages to register pipelines.
    try:
        load_plugins()
    except Exception:
        if not _plugins_load_warning_emitted:
            logger.warning(
                "Failed to load retriever pipeline plugins; continuing with local registry only.",
                exc_info=True,
            )
            _plugins_load_warning_emitted = True


@dataclass(frozen=True)
class PipelineInfo:
    """Metadata for a registered pipeline."""

    name: str
    factory: PipelineFactory
    category: str = "general"
    description: str = ""
    tags: Tuple[str, ...] = field(default_factory=tuple)
    surface_policy: Literal["auto_unused", "explicit", "none"] = "auto_unused"
    input_ports: Tuple[str, ...] | Mapping[str, str] = field(default_factory=tuple)
    output_ports: Tuple[str, ...] | Mapping[str, str] = field(default_factory=tuple)


@dataclass(frozen=True)
class PipelineSurfacePort:
    """One externally visible port on a registered pipeline surface."""

    node_id: str
    node_type: str
    port: str
    type: str
    direction: Literal["input", "output"]
    external_name: str = ""


@dataclass(frozen=True)
class PipelineSurface:
    """Flow-like external port surface for a registered pipeline."""

    inputs: Tuple[PipelineSurfacePort, ...] = field(default_factory=tuple)
    outputs: Tuple[PipelineSurfacePort, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class PipelineSurfaceBinding:
    """Resolved runtime binding for one surfaced port."""

    surface_port: PipelineSurfacePort
    python_type: Type[Any] | Any = Any


class PipelineRegistry:
    """Registry of named pipeline factories and their exposed external surfaces."""

    def __init__(self) -> None:
        self._pipelines: Dict[str, PipelineInfo] = {}

    def register(
        self,
        name: str,
        factory: PipelineFactory,
        *,
        category: str = "general",
        description: str = "",
        tags: Optional[Iterable[str]] = None,
        surface_policy: Literal["auto_unused", "explicit", "none"] = "auto_unused",
        input_ports: Optional[PortSelectors] = None,
        output_ports: Optional[PortSelectors] = None,
        overwrite: bool = False,
    ) -> None:
        if name in self._pipelines and not overwrite:
            raise ValueError(f"Pipeline '{name}' already registered (set overwrite=True to replace)")

        info = PipelineInfo(
            name=name,
            factory=factory,
            category=category,
            description=description,
            tags=tuple(tags or ()),
            surface_policy=surface_policy,
            input_ports=dict(input_ports) if isinstance(input_ports, Mapping) else tuple(input_ports or ()),
            output_ports=dict(output_ports) if isinstance(output_ports, Mapping) else tuple(output_ports or ()),
        )
        self._pipelines[name] = info

    def get(self, name: str) -> PipelineInfo:
        _ensure_plugins_loaded()
        try:
            return self._pipelines[name]
        except KeyError:
            available = sorted(self._pipelines.keys())
            raise ValueError(f"Pipeline '{name}' not found. Available: {available}") from None

    def list(self, *, category: Optional[str] = None) -> Dict[str, PipelineInfo]:
        _ensure_plugins_loaded()
        if category is None:
            return dict(self._pipelines)
        return {name: info for name, info in self._pipelines.items() if info.category == category}

    def build_ir(self, name: str, **kwargs: Any) -> IR:
        """Build an IR for a registered pipeline."""
        info = self.get(name)
        return _resolve_pipeline_ir(info.factory(**kwargs), name, lower_composite_flows=True)

    def build_surface(self, name: str, **kwargs: Any) -> PipelineSurface:
        """Build the inferred external input/output surface for a registered pipeline."""
        info = self.get(name)
        ir = _resolve_pipeline_ir(info.factory(**kwargs), name, lower_composite_flows=False)
        return _build_pipeline_surface_from_ir(
            ir,
            surface_policy=info.surface_policy,
            input_selectors=info.input_ports,
            output_selectors=info.output_ports,
        )

    def build_flow(self, name: str, **kwargs: Any):
        """Build a composite Flow wrapper from a registered pipeline.

        A local step runs its live inner flows. Backend validation lowers the
        wrapper to the inner graph.
        """
        info = self.get(name)
        live_ctx = _build_live_pipeline_context(info, **kwargs)
        return _build_live_pipeline_flow(
            name,
            live_ctx,
            surface_policy=info.surface_policy,
            input_selectors=info.input_ports,
            output_selectors=info.output_ports,
        )


_global_pipeline_registry = PipelineRegistry()


def register_pipeline(
    name: str,
    *,
    category: str = "general",
    description: str = "",
    tags: Optional[Iterable[str]] = None,
    surface_policy: Literal["auto_unused", "explicit", "none"] = "auto_unused",
    input_ports: Optional[PortSelectors] = None,
    output_ports: Optional[PortSelectors] = None,
    overwrite: bool = False,
) -> Callable[[PipelineFactory], PipelineFactory]:
    """
    Decorator to register a pipeline factory.

    Surface controls:
      - `surface_policy="auto_unused"`: expose unconnected non-internal ports
      - `surface_policy="explicit"`: expose only selectors from `input_ports`
        / `output_ports`, using `flow_id.port`. A mapping names each external port
        explicitly.
      - `surface_policy="none"`: do not expose a flow-like surface

    Example:
        @register_pipeline("perception_demo", category="examples")
        def build() -> Pipeline:
            pipe = Pipeline("perception_demo")
            ...
            return pipe
    """

    def decorator(factory: PipelineFactory) -> PipelineFactory:
        _global_pipeline_registry.register(
            name,
            factory,
            category=category,
            description=description,
            tags=tags,
            surface_policy=surface_policy,
            input_ports=input_ports,
            output_ports=output_ports,
            overwrite=overwrite,
        )
        return factory

    return decorator


def get_pipeline_info(name: str) -> PipelineInfo:
    """Return pipeline metadata for a registered pipeline."""
    return _global_pipeline_registry.get(name)


def list_pipelines(category: Optional[str] = None) -> Dict[str, PipelineInfo]:
    """List registered pipelines."""
    return _global_pipeline_registry.list(category=category)


def build_ir(name: str, **kwargs: Any) -> IR:
    """Build and validate a registered pipeline into IR."""
    return _global_pipeline_registry.build_ir(name, **kwargs)


def build_pipeline_surface(name: str, **kwargs: Any) -> PipelineSurface:
    """Infer the external input/output surface for a registered pipeline."""
    return _global_pipeline_registry.build_surface(name, **kwargs)


def build_pipeline_flow(name: str, **kwargs: Any):
    """Build an in-process-only composite Flow wrapper from a registered pipeline."""
    return _global_pipeline_registry.build_flow(name, **kwargs)


def get_pipeline(name: str, **kwargs: Any) -> IR:
    """
    Backward-compatible alias for `build_ir`.

    Historically, `get_pipeline(...)` returned a "pipeline instance" in an older
    API. In the refactored runtime, pipelines are built as `IR`.
    """
    return build_ir(name, **kwargs)


def get_pipeline_factory(name: str) -> PipelineFactory:
    """Return the underlying pipeline factory callable."""
    return _global_pipeline_registry.get(name).factory


def find_pipelines(
    *,
    category: Optional[str] = None,
    tags: Optional[Iterable[str]] = None,
) -> Dict[str, PipelineInfo]:
    """Find pipelines by simple metadata filters."""
    pipelines = list_pipelines(category=category)
    if not tags:
        return pipelines

    wanted = set(tags)
    return {name: info for name, info in pipelines.items() if wanted.issubset(set(info.tags))}


def run_pipeline(
    name: str,
    *,
    backend: str = "multiprocessing",
    duration: Optional[float] = None,
    blocking: bool = True,
    backend_config: Optional[Dict[str, Any]] = None,
    **kwargs: Any,
):
    """Convenience helper: build IR then execute it."""
    from retriever.rt.runtime import execute_ir

    ir = build_ir(name, **kwargs)
    return execute_ir(
        ir,
        backend=backend,
        duration=duration,
        blocking=blocking,
        backend_config=backend_config,
    )


def get_global_pipeline_registry() -> PipelineRegistry:
    return _global_pipeline_registry


def _resolve_pipeline_ir(result: Any, name: str, *, lower_composite_flows: bool) -> IR:
    if isinstance(result, IR):
        return result
    if isinstance(result, PipelineBuilder) or (
        hasattr(result, "validate") and hasattr(result, "_build_ir")
    ):
        return result.validate(lower_composite_flows=lower_composite_flows)
    raise TypeError(
        f"Pipeline factory '{name}' returned unsupported type: {type(result)} "
        "(expected IR, PipelineBuilder, or Pipeline)"
    )


def _build_live_pipeline_flow(
    name: str,
    ctx: Any,
    *,
    surface_policy: Literal["auto_unused", "explicit", "none"],
    input_selectors: PortSelectors,
    output_selectors: PortSelectors,
):
    # Bind the authored ports. Lowering moves them to the corresponding leaf ports.
    ir = ctx.validate(lower_composite_flows=False)
    surface = _build_pipeline_surface_from_ir(
        ir,
        surface_policy=surface_policy,
        input_selectors=input_selectors,
        output_selectors=output_selectors,
    )
    return _build_pipeline_flow_from_surface(name, ctx, surface, ir)


def _build_pipeline_surface_from_ir(
    ir: IR,
    *,
    surface_policy: Literal["auto_unused", "explicit", "none"],
    input_selectors: PortSelectors,
    output_selectors: PortSelectors,
) -> PipelineSurface:
    if surface_policy == "none":
        return PipelineSurface()

    if surface_policy == "explicit":
        return PipelineSurface(
            inputs=_select_surface_ports(ir, input_selectors, direction="input"),
            outputs=_select_surface_ports(ir, output_selectors, direction="output"),
        )

    incoming = {
        (edge.destination.node, IR.get_logical_port(edge.destination.port))
        for edge in ir.edges
        if not IR.get_logical_port(edge.destination.port).startswith("_")
    }
    outgoing = {
        (edge.source.node, IR.get_logical_port(edge.source.port))
        for edge in ir.edges
        if not IR.get_logical_port(edge.source.port).startswith("_")
    }

    inputs: list[PipelineSurfacePort] = []
    outputs: list[PipelineSurfacePort] = []
    for node in ir.nodes:
        for port, port_type in node.inputs.items():
            if port.startswith("_"):
                continue
            if (node.id, port) not in incoming:
                inputs.append(
                    PipelineSurfacePort(
                        node_id=node.id,
                        node_type=node.type,
                        port=port,
                        type=port_type,
                        direction="input",
                    )
                )
        for port, port_type in node.outputs.items():
            if port.startswith("_"):
                continue
            if (node.id, port) not in outgoing:
                outputs.append(
                    PipelineSurfacePort(
                        node_id=node.id,
                        node_type=node.type,
                        port=port,
                        type=port_type,
                        direction="output",
                    )
                )
    return _with_external_names(PipelineSurface(inputs=tuple(inputs), outputs=tuple(outputs)))


def _select_surface_ports(
    ir: IR, selectors: PortSelectors, *, direction: Literal["input", "output"]
) -> Tuple[PipelineSurfacePort, ...]:
    if not isinstance(selectors, Mapping):
        named = _assign_external_names(tuple(
            _resolve_surface_selector(ir, selector, direction=direction)
            for selector in selectors
        ))
        _check_one_name_per_input(named, direction)
        return named

    named = []
    for name, selector in selectors.items():
        if (
            not isinstance(name, str)
            or not name.isidentifier()
            or name.startswith("_")
            or keyword.iskeyword(name)
        ):
            raise ValueError(f"Invalid external pipeline port name {name!r}")
        port = _resolve_surface_selector(ir, selector, direction=direction)
        named.append(replace(port, external_name=name))
    _check_one_name_per_input(named, direction)
    return tuple(named)


def _check_one_name_per_input(
    ports: Sequence[PipelineSurfacePort], direction: Literal["input", "output"]
) -> None:
    # Two external inputs bound to one inner port would overwrite each other.
    if direction == "input" and len({(p.node_id, p.port) for p in ports}) != len(ports):
        raise ValueError("Each pipeline input port can have only one external name")


def _resolve_surface_selector(
    ir: IR,
    selector: str,
    *,
    direction: Literal["input", "output"],
) -> PipelineSurfacePort:
    if not isinstance(selector, str) or "." not in selector:
        raise ValueError(
            f"Invalid pipeline surface selector '{selector}'. "
            "Expected 'flow_id.port'. Named flow selectors like 'camera.image' are preferred; "
            "a bare FlowClass fallback only works when unique."
        )
    node_selector, port = selector.rsplit(".", 1)
    direct_match: PipelineSurfacePort | None = None
    fallback_matches = []
    for node in ir.nodes:
        port_map = node.inputs if direction == "input" else node.outputs
        if port not in port_map:
            continue
        surface_port = PipelineSurfacePort(
            node_id=node.id,
            node_type=node.type,
            port=port,
            type=port_map[port],
            direction=direction,
        )
        if node.id == node_selector:
            direct_match = surface_port
            break
        if node.type == node_selector:
            fallback_matches.append(surface_port)
    if direct_match is not None:
        return direct_match
    if len(fallback_matches) == 1:
        return fallback_matches[0]
    if not fallback_matches:
        available = sorted(node.id for node in ir.nodes)
        raise ValueError(
            f"Pipeline surface selector '{selector}' did not match any {direction} port. "
            f"Available flow ids: {available}"
        )
    raise ValueError(
        f"Pipeline surface selector '{selector}' is ambiguous. "
        f"Matches: {[match.node_id for match in fallback_matches]}. "
        "Use a stable flow id/name in the selector."
    )


def _with_external_names(surface: PipelineSurface) -> PipelineSurface:
    return PipelineSurface(
        inputs=_assign_external_names(surface.inputs),
        outputs=_assign_external_names(surface.outputs),
    )


def _assign_external_names(
    ports: Tuple[PipelineSurfacePort, ...],
) -> Tuple[PipelineSurfacePort, ...]:
    taken: set[str] = set()
    named: list[PipelineSurfacePort] = []

    for port in ports:
        raw = port.port.replace(".", "__")
        candidates = [
            _sanitize_identifier(raw),
            _sanitize_identifier(f"{port.node_id}__{raw}"),
            _sanitize_identifier(f"{port.node_type}__{raw}"),
        ]
        chosen = ""
        for candidate in candidates:
            if candidate and candidate not in taken:
                chosen = candidate
                break
        if not chosen:
            base = candidates[-1] or "port"
            suffix = 2
            chosen = base
            while chosen in taken:
                chosen = f"{base}__{suffix}"
                suffix += 1
        taken.add(chosen)
        named.append(replace(port, external_name=chosen))

    return tuple(named)


def _sanitize_identifier(name: str) -> str:
    candidate = re.sub(r"\W", "_", name)
    if not candidate:
        candidate = "port"
    if candidate[0].isdigit():
        candidate = f"_{candidate}"
    if keyword.iskeyword(candidate):
        candidate = f"{candidate}_"
    return candidate


def _build_live_pipeline_context(info: PipelineInfo, **kwargs: Any):
    result = info.factory(**kwargs)
    if isinstance(result, IR):
        raise TypeError(
            f"Pipeline factory '{info.name}' returned IR only. "
            "build_pipeline_flow(...) requires a live Pipeline or PipelineBuilder."
        )
    if isinstance(result, PipelineBuilder):
        return result
    if (
        hasattr(result, "validate")
        and hasattr(result, "get_handle_for_node")
        and hasattr(result, "get_node_id")
    ):
        return result
    raise TypeError(
        f"Pipeline factory '{info.name}' returned unsupported type for flow wrapping: {type(result)}. "
        "Expected PipelineBuilder or Pipeline-like object."
    )


def _get_builder(ctx: Any) -> PipelineBuilder:
    builder = getattr(ctx, "_builder", ctx)
    if not hasattr(builder, "_extract_ports"):
        raise TypeError("Live pipeline context does not expose builder port extraction.")
    return builder


def _build_surface_bindings(
    ctx: Any,
    surface: PipelineSurface,
) -> Tuple[Tuple[PipelineSurfaceBinding, ...], Tuple[PipelineSurfaceBinding, ...]]:
    builder = _get_builder(ctx)
    input_bindings: list[PipelineSurfaceBinding] = []
    output_bindings: list[PipelineSurfaceBinding] = []

    for port in surface.inputs:
        handle = ctx.get_handle_for_node(port.node_id)
        port_types = builder._extract_ports(handle.flow.input_types)
        input_bindings.append(
            PipelineSurfaceBinding(surface_port=port, python_type=port_types.get(port.port, Any))
        )

    for port in surface.outputs:
        handle = ctx.get_handle_for_node(port.node_id)
        port_types = builder._extract_ports(handle.flow.output_types)
        output_bindings.append(
            PipelineSurfaceBinding(surface_port=port, python_type=port_types.get(port.port, Any))
        )

    return tuple(input_bindings), tuple(output_bindings)


def _build_pipeline_viz_metadata(name: str, ir: IR, surface: PipelineSurface) -> Dict[str, Any]:
    internal_edges = [
        {
            "source": edge.source.node,
            "source_port": IR.get_logical_port(edge.source.port),
            "destination": edge.destination.node,
            "destination_port": IR.get_logical_port(edge.destination.port),
        }
        for edge in ir.edges
        if not IR.get_logical_port(edge.source.port).startswith("_")
        and not IR.get_logical_port(edge.destination.port).startswith("_")
    ]
    return {
        "kind": "pipeline",
        "pipeline_name": name,
        "summary": {
            "node_count": len(ir.nodes),
            "edge_count": len(internal_edges),
        },
        "surface": {
            "inputs": [
                {
                    "external_name": port.external_name,
                    "node_id": port.node_id,
                    "node_type": port.node_type,
                    "port": port.port,
                    "type": port.type,
                }
                for port in surface.inputs
            ],
            "outputs": [
                {
                    "external_name": port.external_name,
                    "node_id": port.node_id,
                    "node_type": port.node_type,
                    "port": port.port,
                    "type": port.type,
                }
                for port in surface.outputs
            ],
        },
        "internal": {
            "nodes": [{"id": node.id, "type": node.type} for node in ir.nodes],
            "edges": internal_edges,
        },
    }



def _make_surface_io_type(
    name: str,
    bindings: Tuple[PipelineSurfaceBinding, ...],
) -> Optional[Type[Any]]:
    if not bindings:
        return None

    from dataclasses import field as dc_field
    from retriever.flow import io

    fields_spec = [
        (binding.surface_port.external_name, binding.python_type, dc_field(default=None))
        for binding in bindings
    ]
    return io(make_dataclass(name, fields_spec))


def _build_pipeline_flow_from_surface(
    name: str,
    ctx: Any,
    surface: PipelineSurface,
    ir: IR,
):
    from retriever.flow import Flow
    from retriever.rt.stepper import (
        PipelineStepper,
        _record_wrapper_step,
        current_step_time,
        current_wrapper_inputs,
    )

    input_bindings, output_bindings = _build_surface_bindings(ctx, surface)
    class_stem = _sanitize_identifier(name.title())
    input_type = _make_surface_io_type(f"{class_stem}Input", input_bindings)
    output_type = _make_surface_io_type(f"{class_stem}Output", output_bindings)
    pipeline_viz = _build_pipeline_viz_metadata(name, ir, surface)

    base = Flow[input_type or None, output_type or None]  # type: ignore[misc]

    class _PipelineFlow(base):
        in_process_only = True

        def __init__(self):
            self._pipeline_flow_wrapper = True
            self._pipeline_flow_context = ctx
            self._pipeline_flow_surface = surface
            self._pipeline_flow_input_bindings = input_bindings
            self._pipeline_flow_output_bindings = output_bindings
            self.context = ctx
            self.surface = surface
            self.input_bindings = input_bindings
            self.output_bindings = output_bindings
            self._stepper = None

        def init_config(self) -> dict:
            # Validation still needs a serializable placeholder when this wrapper is
            # nested inside a larger in-process Pipeline. Backend execution is blocked
            # separately via the `in_process_only` marker in IR node config.
            return {}

        def viz_metadata(self) -> dict:
            return pipeline_viz

        def _ensure_stepper(self) -> PipelineStepper:
            if self._stepper is None:
                self._stepper = PipelineStepper(ctx)
            return self._stepper

        def reset(self) -> None:
            if self._stepper is not None:
                self._stepper.reset()

        def finalize(self) -> None:
            if self._stepper is not None:
                self._stepper.close()
                self._stepper = None

        def step(self, input):  # type: ignore[override]
            stepper = self._ensure_stepper()
            step_now = current_step_time()
            if step_now is None:  # 0.0 is a valid outer step time
                step_now = time.time()

            if input is not None:
                outer = current_wrapper_inputs(self)
                wrapper_id, boundary_inputs = outer if outer is not None else (None, None)
                for binding in self.input_bindings:
                    port = binding.surface_port
                    ext = port.external_name
                    latest_timestamp = None
                    if boundary_inputs is None:
                        if not input._has_signal(ext):
                            continue
                        adapter, arrived = None, True
                    else:
                        boundary = boundary_inputs.get(ext)
                        if boundary is None:
                            continue
                        adapter, arrived = boundary.adapter, boundary.arrived
                        latest_timestamp = boundary.latest_timestamp
                    stepper.set_wrapper_input(
                        port.node_id,
                        port.port,
                        input._get_signal(ext),
                        timestamp=step_now,
                        latest_timestamp=latest_timestamp,
                        adapter=adapter,
                        arrived=arrived,
                        wrapper_id=wrapper_id,
                        wrapper_port=ext,
                    )

            result = stepper.step(now=step_now)
            _record_wrapper_step(self, result)

            if output_type is None:
                return None

            # Emit only values the inner flows produced in this step: a surfaced output
            # whose producer did not run carries no event (downstream sync policies such
            # as Latest() keep the previous value where that is wanted).
            payload: Dict[str, Any] = {}
            for binding in self.output_bindings:
                node_output = result.outputs.get(binding.surface_port.node_id)
                if node_output is None:
                    continue
                if node_output._has_signal(binding.surface_port.port):
                    payload[binding.surface_port.external_name] = node_output._get_signal(
                        binding.surface_port.port
                    )
            return output_type(**payload)

    _PipelineFlow.__name__ = f"{class_stem}Flow"
    return _PipelineFlow()
