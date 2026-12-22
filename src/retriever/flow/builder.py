"""
PipelineBuilder - Graph builder for flow connections.

Context manager that tracks flow connections and builds FlowGraph.
"""

from contextvars import ContextVar
from copy import deepcopy
from dataclasses import dataclass, is_dataclass
import sys
import warnings
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Set, Tuple, Type, Union

from retriever.error import ErrCode, FlowError
from retriever.flow.graph import PipelineGraph

if TYPE_CHECKING:
    from retriever.flow.adapter import Adapter
    from retriever.flow.config import EdgeConfig
    from retriever.flow.temporal import TemporalFlow

from retriever.ir.core import (
    IR,
    IRNode,
    IREdge,
    IREdgeSource,
    IREdgeDestination,
    IRServiceHandler,
    IRServiceCaller,
    IRVizPolicy,
    IRMetadata,
    IRTopology,
)
from retriever.error import IRError
from retriever.flow.service import ServiceMethod
from retriever._internal import type_to_str
from datetime import datetime

import logging

logger = logging.getLogger(__name__)


# Thread-safe context storage
_lowering_child = ContextVar("lowering_child", default=False)
_active_context: ContextVar[Optional["PipelineBuilder"]] = ContextVar(
    "flow_context", default=None
)


@dataclass
class Pipe:
    """Record of a single connection registered via then()"""

    src_node_id: str
    dst_node_id: str
    map: Dict[str, str]
    sync: Union["Adapter", Dict[str, "Adapter"]]
    edge_config: Optional[Dict[str, "EdgeConfig"]] = None  # Per-port buffer config
    qsize: int = 10
    on_full: Optional[str] = None


class PipelineBuilder:
    """
    Context manager for building flow graphs.

    Registers connections and builds FlowGraph structure.
    Validation is deferred to IR layer.

    Usage:
        with PipelineBuilder() as ctx:
            camera = CameraFlow() @ Rate(hz=30)
            detector = DetectorFlow() @ Rate(hz=30)
            camera.then(detector, map={'image': 'image'})

            graph = ctx.build_graph()
    """

    def __init__(self, name: str = "pipeline", *, cycles: str = "warn"):
        """Initialize empty context."""
        if cycles not in ("warn", "strict"):
            raise ValueError("cycles must be 'warn' or 'strict'")
        self._cycles = cycles
        self._name: str = name
        self._context_token = None

        # Track handles: node_id → handle
        self._handles: Dict[str, "TemporalFlow"] = {}

        # Optional owner (e.g. Pipeline)
        self.owner: Any = None

        # Track connections
        self._connections: List[Pipe] = []

        # Built graph
        self._graph: Optional[PipelineGraph] = None

    # ========================================================================
    # Context Management
    # ========================================================================

    def __enter__(self) -> "PipelineBuilder":
        """Activate this context for the current thread"""
        self._context_token = _active_context.set(self)
        logger.debug(f"PipelineBuilder '{self._name}' activated")
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Deactivate context"""
        if self._context_token is not None:
            _active_context.reset(self._context_token)
            self._context_token = None
        logger.debug(f"PipelineBuilder '{self._name}' deactivated")
        return False

    @staticmethod
    def active() -> Optional["PipelineBuilder"]:
        """Get currently active PipelineBuilder for this thread"""
        return _active_context.get()

    @staticmethod
    def require_active() -> "PipelineBuilder":
        """Get active context or raise FlowError if none active."""
        ctx = PipelineBuilder.active()
        if not ctx:
            import inspect

            frame = inspect.currentframe()
            if frame and frame.f_back:
                method_name = frame.f_back.f_code.co_name
                msg = f"{method_name}() must be called inside PipelineBuilder"
            else:
                msg = "Operation must be called inside PipelineBuilder"
            raise FlowError(ErrCode.PIPELINE_BUILDER_INACTIVE, msg)
        return ctx

    # ========================================================================
    # Connection Registration
    # ========================================================================

    def register_connection(
        self,
        src: "TemporalFlow",
        dst: "TemporalFlow",
        map: Dict[str, str],
        sync: Union["Adapter", Dict[str, "Adapter"]],
        edge_config: Optional[Dict[str, "EdgeConfig"]] = None,
        qsize: int = 10,
        on_full: Optional[str] = None,
    ) -> None:
        """Register connection from FlowHandle.then() with basic validation."""
        if self.owner is not None:
            self.owner._check_flow_edit()
        # Invalidate any previously-built graph cache.
        self._graph = None

        # Basic parameter validation
        if not map:
            raise FlowError(
                ErrCode.FLOW_CONNECTION_INVALID,
                "Map parameter cannot be empty",
                src=src.flow.__class__.__name__,
                dst=dst.flow.__class__.__name__,
            )

        # Register handles and get node IDs
        src_node_id = self._register_handle(src)
        dst_node_id = self._register_handle(dst)

        if src_node_id == dst_node_id:
            raise FlowError(
                ErrCode.FLOW_CONNECTION_INVALID,
                f"Cannot connect node '{src_node_id}' to itself. Keep per-flow state "
                "in instance attributes, or route feedback through another node "
                "(a >> b >> a).",
                src=src.flow.__class__.__name__,
                dst=dst.flow.__class__.__name__,
            )

        # Record connection
        self._connections.append(
            Pipe(
                src_node_id=src_node_id,
                dst_node_id=dst_node_id,
                map=map,
                sync=sync,
                edge_config=edge_config,
                qsize=qsize,
                on_full=on_full,
            )
        )

        # Propagate pipeline ownership if this context is part of a Pipeline
        if self.owner:
            src.pipeline = self.owner
            dst.pipeline = self.owner

        logger.debug(
            f"Registered connection: {src.flow.__class__.__name__} -> "
            f"{dst.flow.__class__.__name__} (map={map})"
        )

    def _register_handle(self, handle: "TemporalFlow") -> str:
        """Register handle if not already registered, return node_id"""
        for node_id, existing in self._handles.items():
            if existing is handle:
                return node_id

        if self.owner is not None:
            self.owner._check_flow_edit()
        node_id = self._create_node_id(handle)
        if node_id not in self._handles:
            self._handles[node_id] = handle
            self._graph = None
            if self.owner is not None:
                self.owner._stepper = None
            logger.debug(
                f"Registered handle: {handle.flow.__class__.__name__} as {node_id}"
            )
        return node_id

    def _create_node_id(self, handle: "TemporalFlow") -> str:
        """Create a stable, human-addressable node ID for a handle."""
        explicit = getattr(handle, "name", None)
        if explicit:
            existing = self._handles.get(explicit)
            if existing is not None and existing is not handle:
                raise FlowError(
                    ErrCode.FLOW_CONNECTION_INVALID,
                    f"Flow name '{explicit}' is already in use in pipeline '{self._name}'. "
                    "Use unique TemporalFlow.named(...) selectors for composable pipelines.",
                    flow_name=explicit,
                )
            return explicit

        flow = handle.flow
        base = flow.__class__.__name__
        if base not in self._handles:
            return base

        suffix = 2
        while f"{base}__{suffix}" in self._handles:
            suffix += 1
        return f"{base}__{suffix}"

    # ========================================================================
    # Graph Building
    # ========================================================================

    @property
    def graph(self) -> PipelineGraph:
        """Get the FlowGraph (builds if not already built)."""
        if self._graph is not None:
            return self._graph
        return self._build_graph()

    def _build_graph(self) -> PipelineGraph:
        """Internal: Build FlowGraph from registered connections (validation deferred to IR)."""
        logger.debug(f"Building graph for '{self._name}'")

        graph = PipelineGraph()

        # Step 1: Add all nodes
        for node_id, handle in self._handles.items():
            # Extract ports from @io types (Composite aware)
            input_ports = self._extract_ports(handle.flow.input_types)
            output_ports = self._extract_ports(handle.flow.output_types)

            graph.add_node(node_id, input_ports, output_ports)
            logger.debug(
                f"Added node: {node_id} "
                f"(inputs={list(input_ports.keys())}, "
                f"outputs={list(output_ports.keys())})"
            )

        # Step 2: Add all edges
        for conn in self._connections:
            self._create_edges(graph, conn.src_node_id, conn.dst_node_id, conn)

        self._graph = graph
        logger.info(
            f"Graph built: {graph.get_node_count()} nodes, "
            f"{graph.get_edge_count()} edges"
        )
        return graph

    def _check_cycles(self, graph: PipelineGraph, triggers: Dict[str, Set[str]]) -> None:
        """Warn about or reject same-tick cycles.

        ``triggers`` maps each node with no clock of its own to its trigger ports.
        """
        from itertools import pairwise
        from keyword import iskeyword

        from retriever.flow.adapter import has_strict_prefix

        # Check this first: strict mode rejects such a loop with or without a Prev() edge.
        if self._cycles == "strict" and triggers:
            trigger_graph = PipelineGraph()
            trigger_graph.nodes = {n: graph.nodes[n] for n in triggers}
            trigger_graph.edges = [e for e in graph.edges
                                   if e.src_node in triggers and e.dst_node in triggers]
            for group in trigger_graph.get_cycles():
                raise FlowError(ErrCode.FLOW_CONNECTION_INVALID,
                                f"Feedback loop among {', '.join(sorted(group))} needs a clock-driven node "
                                "inside the loop, for example one with Rate. Strict mode requires this even if "
                                "an edge uses sync=Prev() or a clock-driven node outside feeds the loop.")

        def target(e: Any) -> Tuple[str, str]:
            return e.dst_node, IR.get_logical_port(e.dst_port)

        same_tick = [e for e in graph.edges if not has_strict_prefix(e.metadata.get("adapter", {}))]
        trigger_ports = {(n, port) for n, ports in triggers.items() for port in ports}
        wakes = [e for e in same_tick if target(e) in trigger_ports]
        unconnected = trigger_ports - set(map(target, graph.edges))

        def with_shared_ports(edges: Any) -> List[Any]:
            """Add the other edges into the same ports, since one port has one sync policy."""
            ports = set(map(target, edges))
            return [e for e in same_tick if target(e) in ports]

        def keeps_running(delayed: Any, external: bool = False) -> bool:
            """Whether every consumer still gets a live trigger once ``delayed`` edges use Prev()."""
            delayed = set(delayed)
            running = graph.nodes.keys() - triggers.keys()
            if external:
                running |= {n for n, _ in unconnected}
            woken_by: Dict[str, Set[str]] = {}
            for e in wakes:
                if e not in delayed:
                    woken_by.setdefault(e.src_node, set()).add(e.dst_node)
            new = list(running)
            while new:
                woken = woken_by.get(new.pop(), set()) - running
                running |= woken
                new += woken
            return all(e.dst_node in running for e in wakes if e in delayed)

        lowered_names = [node.lower() for node in self._handles]
        own = self.graph.nodes  # with every port, where a graph from lowered IR has the connected ports only

        def handle_name(node: str) -> str:
            name = node.lower()
            if name.isidentifier() and not iskeyword(name) and name != "pipe" and lowered_names.count(name) == 1:
                return name
            return f"pipe.get_handle_for_node({node!r})"

        def hint(e: Any) -> str:
            src, (dst, dst_port) = e.src_node, target(e)
            edge = f"{src}.{e.src_port} -> {dst}.{dst_port}: "
            if src not in own or dst not in own:
                return edge + "set sync=Prev() on the connect() call that makes this edge of a composite flow"
            matching = own[src].output_ports.keys() & own[dst].input_ports.keys()
            mapping = "" if e.src_port == dst_port and matching == {e.src_port} else (
                f"map={{{e.src_port!r}: {dst_port!r}}}, "
            )
            return edge + f"pipe.connect({handle_name(src)}, {handle_name(dst)}, {mapping}sync=Prev())"

        for cycle, backward in graph.same_tick_cycle_hints():
            message = f"Same-tick data cycle: {' -> '.join(cycle)}; "
            backward = with_shared_ports(backward)
            edit = "Edit the existing connections (handles shown by node name): "
            if trigger_ports.isdisjoint(map(target, backward)):
                message += ("backward edges in the legacy step order (candidates for sync=Prev()). "
                            + edit + "; ".join(map(hint, backward)))
            else:
                # Delay one step of the cycle instead, with all of its parallel edges.
                hops = [with_shared_ports(e for e in same_tick if (e.src_node, e.dst_node) == pair)
                        for pair in pairwise(cycle)]
                # An edge that wakes no node is safe. Any other edge needs another input that stays live.
                condition = ""
                options = [hop for hop in hops if trigger_ports.isdisjoint(map(target, hop))]
                if not options:
                    condition = " while its other trigger inputs keep getting data"
                    options = [hop for hop in hops if keeps_running(hop)]
                if not options:
                    condition = " if unconnected trigger inputs are fed from outside the pipeline"
                    options = [hop for hop in hops if keeps_running(hop, external=True)]
                if options:
                    message += (f"mark one of these sync=Prev(); each keeps its consumer running{condition}. "
                                + edit + "; or ".join(" and ".join(map(hint, hop)) for hop in options))
                else:
                    message += ("no single edge is safe to mark sync=Prev(). Prev() never triggers its consumer, "
                                "all edges into one port share one sync policy, and each way to break this cycle "
                                "with Prev() would leave a node with no live trigger input. "
                                "Make one node in the cycle clock-driven, for example with Rate.")
            if self._cycles == "strict":
                raise FlowError(ErrCode.FLOW_CONNECTION_INVALID, message)
            warnings.warn(message, UserWarning, stacklevel=3)

    def _extract_ports(
        self, io_types: Union[Type, Tuple[Type, ...]]
    ) -> Dict[str, Type]:
        """Extract port info from @io types (Composite aware)."""
        from retriever.flow.io import is_flow_io
        from retriever.rt.step import IOView

        if not io_types:
            return {}

        # Normalize to tuple/list
        types_list = list(io_types) if isinstance(io_types, tuple) else [io_types]

        # Use IOView's static method for port resolution
        port_map = IOView.resolve_ports(types_list)

        # Build dict of {port_name: field_type} using OO pattern
        final_ports = {}

        # Cache field types using classmethod (with fallback for older types)
        alias_type_map = IOView.resolve_alias_types(types_list)
        type_cache = {}
        for t in types_list:
            if t is not type(None) and is_flow_io(t):
                # Use _field_types if available, otherwise fall back to dataclass fields
                if hasattr(t, "_field_types") and callable(t._field_types):
                    type_cache[t] = t._field_types()
                elif is_dataclass(t):
                    from dataclasses import fields as dc_fields

                    type_cache[t] = {f.name: f.type for f in dc_fields(t)}
                else:
                    type_cache[t] = {}

        for port_name, (alias_name, field_name) in port_map.items():
            typ = alias_type_map.get(alias_name)
            if typ in type_cache:
                final_ports[port_name] = type_cache[typ].get(field_name, Any)

        return final_ports

    def _create_edges(
        self, graph: PipelineGraph, src_id: str, dst_id: str, conn: Pipe
    ) -> None:
        """Create edges for connection with adapter and qsize metadata."""
        from retriever.flow.adapter import adapter_tag

        def resolve_port_config(port: str):
            """Resolve qsize, on_full, and adapter for a specific port."""
            # Start with defaults from connection
            qsize = conn.qsize
            on_full = conn.on_full
            adapter = conn.sync

            # Check edge_config for per-port overrides
            if conn.edge_config and "*" in conn.edge_config:
                # "*" acts as edge-level defaults for all ports.
                cfg = conn.edge_config["*"]
                qsize = cfg.qsize
                on_full = cfg.on_full or on_full
                if cfg.adapter is not None:
                    adapter = cfg.adapter

            if conn.edge_config and port in conn.edge_config:
                # Port-specific config overrides "*" defaults.
                cfg = conn.edge_config[port]
                qsize = cfg.qsize
                on_full = cfg.on_full or on_full
                # Use adapter from edge_config if specified
                if cfg.adapter is not None:
                    adapter = cfg.adapter

            # Resolve sync dict -> specific adapter
            if isinstance(adapter, dict):
                adapter = adapter.get(port) or adapter.get("*")
                if adapter is None:
                    from retriever.error import FlowError, ErrCode

                    raise FlowError(
                        ErrCode.FLOW_CONNECTION_INVALID,
                        f"Missing sync adapter for port '{port}' in dict sync",
                    )

            return qsize, on_full, adapter

        # Atomic connection: connect all matching fields by name
        if conn.map == {"*": "*"}:
            src_node = graph.get_node(src_id)
            dst_node = graph.get_node(dst_id)

            src_ports = src_node.get_output_port_names()
            dst_ports = dst_node.get_input_port_names()

            for src_port in src_ports:
                if src_port in dst_ports:
                    qsize, on_full, adapter = resolve_port_config(src_port)
                    graph.connect(
                        src_id,
                        src_port,
                        dst_id,
                        src_port,
                        {
                            "adapter": adapter_tag(adapter),
                            "qsize": qsize,
                            "on_full": on_full,
                        },
                    )
                    logger.debug(
                        f"Created atomic edge: {src_id}.{src_port} -> "
                        f"{dst_id}.{src_port} (qsize={qsize})"
                    )

        # Composite connection: edge per field mapping
        else:
            for src_field, dst_field in conn.map.items():
                qsize, on_full, adapter = resolve_port_config(dst_field)
                graph.connect(
                    src_id,
                    src_field,
                    dst_id,
                    dst_field,
                    {"adapter": adapter_tag(adapter), "qsize": qsize, "on_full": on_full},
                )
                logger.debug(
                    f"Created composite edge: {src_id}.{src_field} -> "
                    f"{dst_id}.{dst_field} (qsize={qsize})"
                )

    # ========================================================================
    # Accessors
    # ========================================================================

    def get_graph(self) -> PipelineGraph:
        """Get the FlowGraph (builds if not already built)."""
        return self.graph

    def get_connections(self) -> List[Pipe]:
        """Get all registered connections."""
        return self._connections.copy()

    def get_handles(self) -> List["TemporalFlow"]:
        """Get all registered handles."""
        return list(self._handles.values())

    def get_flow_dict(self) -> Dict[str, "TemporalFlow"]:
        """Get the registered flow handles keyed by stable node id."""
        return dict(self._handles)

    def get_name(self) -> str:
        """Get pipeline name"""
        return self._name

    def get_handle_for_node(self, node_id: str) -> "TemporalFlow":
        """Get TemporalFlow for a node ID."""
        if node_id not in self._handles:
            raise FlowError(
                ErrCode.FLOW_CONTEXT_NODE_NOT_FOUND,
                f"Node '{node_id}' not found in context. "
                f"Available: {list(self._handles.keys())}",
                node_id=node_id,
            )

        return self._handles[node_id]

    def get_node_id(self, handle: "TemporalFlow") -> str:
        """Get node_id for a TemporalFlow registered in this context."""
        for node_id, h in self._handles.items():
            if h is handle:
                return node_id
        raise FlowError(
            ErrCode.FLOW_CONTEXT_NODE_NOT_FOUND,
            "Handle not found in context. Connect it into the Pipeline/PipelineBuilder first.",
            handle=handle.flow.__class__.__name__,
        )

    def select_flow(self, selector: str) -> "TemporalFlow":
        """
        Resolve a flow by explicit node id/name or by unique Flow class name.

        Exact node ids are preferred. As a fallback, a bare Flow class name is
        accepted when it uniquely matches one registered handle.
        """
        if selector in self._handles:
            return self._handles[selector]

        matches = [
            (node_id, handle)
            for node_id, handle in self._handles.items()
            if handle.matches(selector)
        ]
        if len(matches) == 1:
            return matches[0][1]
        if not matches:
            raise FlowError(
                ErrCode.FLOW_CONTEXT_NODE_NOT_FOUND,
                f"Flow selector '{selector}' not found. Available: {list(self._handles.keys())}",
                selector=selector,
            )
        raise FlowError(
            ErrCode.FLOW_CONNECTION_INVALID,
            f"Flow selector '{selector}' is ambiguous. Matches: {[node_id for node_id, _ in matches]}",
            selector=selector,
            matches=[node_id for node_id, _ in matches],
        )

    # ========================================================================
    # Validation Entry Point (delegates to IR layer)
    # ========================================================================

    def validate(self, *, lower_composite_flows: bool = True):
        """Validate the flow graph and compile it into IR."""
        return self.build_ir(lower_composite_flows=lower_composite_flows)

    def build_ir(self, *, lower_composite_flows: bool = True) -> "IR":
        """
        Compile pipeline construction context into pure IR.

        Validates that all edge connections have matching types on
        source output port and destination input port.

        Returns:
            Validated IR ready for runtime compilation

        Raises:
            FlowError: If validation fails (type mismatch, etc.)
        """
        # Pipeline may provide late-bound defaults (e.g. on_lag policy).
        apply_defaults = getattr(self, "_apply_clock_defaults", None)
        if callable(apply_defaults):
            apply_defaults()

        flow_graph = self.get_graph()
        pipeline_name = self.get_name()

        logger.info(f"Compiling flow graph '{pipeline_name}' to IR")

        # Build IR nodes
        ir_nodes = self._build_nodes(flow_graph)

        # Build IR edges with type validation
        ir_edges = self._build_edges(flow_graph)

        # Resolve service connection
        self._add_service_ports(ir_nodes)
        service_edges = self._build_service_edges(ir_nodes)
        ir_edges.extend(service_edges)

        # Build topology with all fields
        topology = self._build_topology(flow_graph)

        # Create metadata
        metadata = IRMetadata(
            name=pipeline_name, created_at=datetime.now().isoformat(), validated=True
        )

        ir = IR(
            version="1.0.0",
            metadata=metadata,
            nodes=ir_nodes,
            edges=ir_edges,
            topology=topology,
        )
        check_graph = flow_graph
        if lower_composite_flows:
            ir = self._lower_composite_flow_nodes(ir)
            if any(self._is_composite_flow_wrapper(handle.flow) for handle in self._handles.values()):
                check_graph = ir.data_graph()
        if ir.has_previous_edges():
            ir.version = "1.1.0"
        if self._cycles == "strict" or not _lowering_child.get():
            clocks = {n.id: n.config.get("clock") or {} for n in ir.nodes}
            self._check_cycles(check_graph, {
                node: set(clock[kind]["fields"]) for node, clock in clocks.items()
                for kind in ("Trigger", "Synchronized") if kind in clock
            })

        logger.info(
            f"Compilation complete: {len(ir.nodes)} nodes, "
            f"{len(ir.edges)} edges, "
            f"{len(ir.topology.groups)} groups"
        )

        return ir

    # ========================================================================
    # IR Compilation Helpers (formerly compiler.py)
    # ========================================================================

    def _build_nodes(self, flow_graph: PipelineGraph) -> List[IRNode]:
        """Build IR nodes from FlowGraph nodes."""
        ir_nodes = []
        callers_map: Dict[str, List[ServiceMethod]] = {}

        # First pass: build nodes with handlers
        for node_id, node in flow_graph.nodes.items():
            handle = self.get_handle_for_node(node_id)
            flow_class = handle.flow.__class__

            init_config = handle.flow.init_config()
            if init_config is None:
                init_config = {}
            if not isinstance(init_config, dict):
                raise IRError(
                    ErrCode.IR_VAL_INVALID,
                    "Flow.init_config() must return a dict",
                    node=node_id,
                    type=flow_class.__name__,
                    got_type=type(init_config).__name__,
                )

            # Extract service metadata
            service_handlers = self._extract_service_handlers(flow_class)
            callers_map[node_id] = self._extract_service_methods(flow_class)
            config = handle.config.to_dict()
            if getattr(handle.flow, "in_process_only", False):
                config["in_process_only"] = True
            hub_import = self._get_hub_import_metadata(flow_class)
            if hub_import is not None:
                config["hub_import"] = hub_import
            viz_metadata = handle.flow.viz_metadata()
            if viz_metadata is not None:
                if not isinstance(viz_metadata, dict):
                    raise IRError(
                        ErrCode.IR_VAL_INVALID,
                        "Flow.viz_metadata() must return a dict or None",
                        node=node_id,
                        type=flow_class.__name__,
                        got_type=type(viz_metadata).__name__,
                    )
                config["viz"] = viz_metadata

            # Handle-level viz policy declared at .then(viz=...) time.
            # viz_policy is None when no declaration was made (inherit default_viz).
            # viz_policy is False when the user explicitly suppressed visualization.
            # viz_policy is a VizConfig when the user declared an explicit policy.
            viz_policy = handle.viz_policy
            ir_viz_policy = None
            if viz_policy is False:
                ir_viz_policy = IRVizPolicy(enabled=False)
            elif viz_policy is not None:
                ir_viz_policy = IRVizPolicy(
                    enabled=True,
                    hz=viz_policy.hz,
                    fields=list(viz_policy.fields) if viz_policy.fields is not None else None,
                    path=viz_policy.path,
                )

            ir_node = IRNode(
                id=node_id,
                type=flow_class.__name__,
                module=flow_class.__module__,
                init_config=init_config,
                config=config,
                viz_policy=ir_viz_policy,
                inputs={
                    name: type_to_str(typ) for name, typ in node.input_ports.items()
                },
                outputs={
                    name: type_to_str(typ) for name, typ in node.output_ports.items()
                },
                successors=flow_graph.get_successors(node_id),
                predecessors=flow_graph.get_predecessors(node_id),
                service_handlers=service_handlers,
                service_callers=[],  # Resolved in second pass
            )
            ir_nodes.append(ir_node)

        # Second pass: resolve callers
        handlers = self._build_handler_index(ir_nodes)
        for ir_node in ir_nodes:
            ir_node.service_callers = self._resolve_service_callers(
                ir_node.id, callers_map[ir_node.id], handlers
            )

        return ir_nodes

    @staticmethod
    def _get_hub_import_metadata(flow_class: type) -> Optional[Dict[str, Any]]:
        module = sys.modules.get(flow_class.__module__)
        hub_import = getattr(module, "__retriever_hub__", None)
        if not isinstance(hub_import, dict):
            return None
        return deepcopy(hub_import)

    def _lower_composite_flow_nodes(self, ir: IR) -> IR:
        used_ids = {node.id for node in ir.nodes}
        changed = False
        for node_id, handle in self._handles.items():
            if self._is_composite_flow_wrapper(handle.flow):
                self._inline_composite_flow_node(ir, node_id, handle.flow, used_ids)
                changed = True
        if changed:
            self._refresh_lowered_ir(ir)
        return ir

    @staticmethod
    def _is_composite_flow_wrapper(flow: Any) -> bool:
        return bool(getattr(flow, "_pipeline_flow_wrapper", False))

    def _inline_composite_flow_node(
        self, ir: IR, node_id: str, flow: Any, used_ids: Set[str]
    ) -> None:
        nested_ctx = flow._pipeline_flow_context
        token = _lowering_child.set(True)
        try:
            nested_ir = nested_ctx.validate(lower_composite_flows=False)
        finally:
            _lowering_child.reset(token)
        node_map = self._make_lowered_node_map(node_id, nested_ir.nodes, used_ids)
        wrapper = ir.get_node(node_id)
        viz = wrapper.config.get("viz") or {}
        ancestors = viz.get("pipeline_groups", [])
        pipeline_group = self._build_lowered_pipeline_group(flow, node_id, node_map)

        input_bindings = {
            binding.surface_port.external_name: binding.surface_port
            for binding in flow._pipeline_flow_input_bindings
        }
        output_bindings = {
            binding.surface_port.external_name: binding.surface_port
            for binding in flow._pipeline_flow_output_bindings
        }

        kept_nodes = [node for node in ir.nodes if node.id != node_id]
        kept_edges = [
            edge
            for edge in ir.edges
            if edge.source.node != node_id and edge.destination.node != node_id
        ]

        cloned_nodes = [
            self._clone_lowered_node(node, node_map, pipeline_group, ancestors)
            for node in nested_ir.nodes
        ]
        cloned_edges = [self._clone_lowered_edge(edge, node_map) for edge in nested_ir.edges]
        rewired_edges = []

        for edge in ir.edges:
            if edge.destination.node == node_id:
                external_name = IR.get_logical_port(edge.destination.port)
                try:
                    binding = input_bindings[external_name]
                except KeyError as exc:
                    raise IRError(
                        ErrCode.IR_VAL_INVALID,
                        f"Composite flow '{node_id}' has no surfaced input '{external_name}'",
                        node=node_id,
                        port=external_name,
                    ) from exc

                dst_port = binding.port
                if IR.is_fan_in_port(edge.destination.port):
                    dst_port = IR.make_fan_in_port(edge.source.node, dst_port)

                rewired_edges.append(
                    IREdge(
                        id=f"{edge.source.node}.{edge.source.port}->{node_map[binding.node_id]}.{dst_port}",
                        type=edge.type,
                        source=IREdgeSource(
                            node=edge.source.node,
                            port=edge.source.port,
                        ),
                        destination=IREdgeDestination(
                            node=node_map[binding.node_id],
                            port=dst_port,
                        ),
                        adapter=deepcopy(edge.adapter),
                        qsize=edge.qsize,
                        on_full=edge.on_full,
                    )
                )
            elif edge.source.node == node_id:
                try:
                    binding = output_bindings[edge.source.port]
                except KeyError as exc:
                    raise IRError(
                        ErrCode.IR_VAL_INVALID,
                        f"Composite flow '{node_id}' has no surfaced output '{edge.source.port}'",
                        node=node_id,
                        port=edge.source.port,
                    ) from exc

                src_node = node_map[binding.node_id]
                dst_port = edge.destination.port
                if IR.is_fan_in_port(dst_port):
                    dst_port = IR.make_fan_in_port(src_node, IR.get_logical_port(dst_port))

                rewired_edges.append(
                    IREdge(
                        id=f"{src_node}.{binding.port}->{edge.destination.node}.{dst_port}",
                        type=edge.type,
                        source=IREdgeSource(
                            node=src_node,
                            port=binding.port,
                        ),
                        destination=IREdgeDestination(
                            node=edge.destination.node,
                            port=dst_port,
                        ),
                        adapter=deepcopy(edge.adapter),
                        qsize=edge.qsize,
                        on_full=edge.on_full,
                    )
                )

        ir.nodes = kept_nodes + cloned_nodes
        ir.edges = kept_edges + cloned_edges + rewired_edges
        # Rewire one authored boundary before descending. Its ports can belong
        # to another wrapper whose public names need a second translation.
        for local_id, lowered_id in node_map.items():
            child = nested_ctx.get_handle_for_node(local_id).flow
            if self._is_composite_flow_wrapper(child):
                self._inline_composite_flow_node(ir, lowered_id, child, used_ids)

    @staticmethod
    def _build_lowered_pipeline_group(
        flow: Any,
        wrapper_node_id: str,
        node_map: Dict[str, str],
    ) -> Optional[Dict[str, Any]]:
        viz = flow.viz_metadata()
        if not isinstance(viz, dict) or viz.get("kind") != "pipeline":
            return None

        internal = viz.get("internal", {})
        internal_nodes = []
        for node in internal.get("nodes", []):
            if not isinstance(node, dict):
                continue
            local_id = node.get("id")
            internal_nodes.append(
                {
                    **deepcopy(node),
                    "lowered_id": node_map.get(local_id, local_id),
                }
            )

        internal_edges = []
        for edge in internal.get("edges", []):
            if not isinstance(edge, dict):
                continue
            source = edge.get("source")
            destination = edge.get("destination")
            internal_edges.append(
                {
                    **deepcopy(edge),
                    "source": node_map.get(source, source),
                    "destination": node_map.get(destination, destination),
                }
            )

        return {
            "group_id": f"__pipeline_group__{wrapper_node_id}",
            "wrapper_node_id": wrapper_node_id,
            "pipeline_name": viz.get("pipeline_name", wrapper_node_id),
            "summary": deepcopy(viz.get("summary", {})),
            "surface": deepcopy(viz.get("surface", {})),
            "internal": {
                "nodes": internal_nodes,
                "edges": internal_edges,
            },
        }

    def _make_lowered_node_map(
        self,
        wrapper_node_id: str,
        nested_nodes: List[IRNode],
        used_ids: Set[str],
    ) -> Dict[str, str]:
        node_map: Dict[str, str] = {}
        for nested_node in nested_nodes:
            base = f"{wrapper_node_id}__{nested_node.id}"
            candidate = base
            suffix = 2
            while candidate in used_ids:
                candidate = f"{base}__{suffix}"
                suffix += 1
            node_map[nested_node.id] = candidate
            used_ids.add(candidate)
        return node_map

    def _clone_lowered_node(
        self,
        node: IRNode,
        node_map: Dict[str, str],
        pipeline_group: Optional[Dict[str, Any]],
        ancestors: List[Dict[str, Any]],
    ) -> IRNode:
        config = deepcopy(node.config)
        if pipeline_group is not None:
            viz = config.get("viz")
            if not isinstance(viz, dict):
                viz = {}
            lowered_id = node_map[node.id]
            viz["pipeline_groups"] = [
                {**deepcopy(group), "lowered_node_id": lowered_id}
                for group in ancestors
            ] + [
                {
                    **deepcopy(pipeline_group),
                    "local_node_id": node.id,
                    "lowered_node_id": lowered_id,
                }
            ]
            config["viz"] = viz

        return IRNode(
            id=node_map[node.id],
            type=node.type,
            module=node.module,
            init_config=deepcopy(node.init_config),
            config=config,
            viz_policy=deepcopy(node.viz_policy),
            inputs={
                self._rename_embedded_node_refs(port, node_map): typ
                for port, typ in node.inputs.items()
            },
            outputs={
                self._rename_embedded_node_refs(port, node_map): typ
                for port, typ in node.outputs.items()
            },
            successors=[node_map.get(successor, successor) for successor in node.successors],
            predecessors=[node_map.get(predecessor, predecessor) for predecessor in node.predecessors],
            service_handlers=deepcopy(node.service_handlers),
            service_callers=[
                IRServiceCaller(
                    service_id=caller.service_id,
                    target_node=node_map.get(caller.target_node, caller.target_node),
                )
                for caller in node.service_callers
            ],
        )

    def _clone_lowered_edge(self, edge: IREdge, node_map: Dict[str, str]) -> IREdge:
        source_node = node_map.get(edge.source.node, edge.source.node)
        destination_node = node_map.get(edge.destination.node, edge.destination.node)
        source_port = self._rename_embedded_node_refs(edge.source.port, node_map)
        destination_port = self._rename_embedded_node_refs(edge.destination.port, node_map)
        return IREdge(
            id=f"{source_node}.{source_port}->{destination_node}.{destination_port}",
            type=edge.type,
            source=IREdgeSource(node=source_node, port=source_port),
            destination=IREdgeDestination(node=destination_node, port=destination_port),
            adapter=deepcopy(edge.adapter),
            qsize=edge.qsize,
            on_full=edge.on_full,
        )

    @staticmethod
    def _rename_embedded_node_refs(port: str, node_map: Dict[str, str]) -> str:
        if IR.is_fan_in_port(port):
            _, source_node, logical_port = port.split("/", 2)
            return IR.make_fan_in_port(node_map.get(source_node, source_node), logical_port)
        if port.startswith("_request_in/") or port.startswith("_response_in/"):
            prefix, ref_node = port.split("/", 1)
            return f"{prefix}/{node_map.get(ref_node, ref_node)}"
        return port

    def _refresh_lowered_ir(self, ir: IR) -> None:
        self._normalize_lowered_data_edges(ir)
        self._validate_lowered_services(ir)

        for node in ir.nodes:
            node.successors = []
            node.predecessors = []

        topo_graph = PipelineGraph()
        for node in ir.nodes:
            topo_graph.add_node(node.id, {"_in": object}, {"_out": object})

        seen_pairs = set()
        for edge in ir.edges:
            if not self._is_topology_edge(edge):
                continue
            src = ir.get_node(edge.source.node)
            dst = ir.get_node(edge.destination.node)
            if src and edge.destination.node not in src.successors:
                src.successors.append(edge.destination.node)
            if dst and edge.source.node not in dst.predecessors:
                dst.predecessors.append(edge.source.node)
            pair = (edge.source.node, edge.destination.node)
            if pair in seen_pairs:
                continue
            seen_pairs.add(pair)
            topo_graph.connect(edge.source.node, "_out", edge.destination.node, "_in", {})

        has_previous = ir.has_previous_edges()
        if has_previous:
            topo_graph = ir.data_graph()

        ir.topology = IRTopology(
            sources=topo_graph.find_sources(),
            sinks=topo_graph.find_sinks(),
            groups=topo_graph.get_topological_groups(),
            node_count=len(ir.nodes),
            edge_count=topo_graph.get_edge_count() if has_previous else len(ir.edges),
            has_cycle=topo_graph.has_cycles(),
            is_connected=topo_graph.is_connected(),
        )

    @staticmethod
    def _is_topology_edge(edge: IREdge) -> bool:
        return not (
            IR.get_logical_port(edge.source.port).startswith("_")
            or IR.get_logical_port(edge.destination.port).startswith("_")
        )

    def _normalize_lowered_data_edges(self, ir: IR) -> None:
        edges_by_dst: Dict[Tuple[str, str], List[IREdge]] = {}
        for edge in ir.edges:
            if not self._is_topology_edge(edge):
                continue
            key = (edge.destination.node, IR.get_logical_port(edge.destination.port))
            edges_by_dst.setdefault(key, []).append(edge)

        for (dst_node, logical_port), edges in edges_by_dst.items():
            if len(edges) > 1:
                self._validate_ir_fan_in(dst_node, logical_port, edges)
                for edge in edges:
                    edge.destination.port = IR.make_fan_in_port(edge.source.node, logical_port)
                    edge.id = self._format_ir_edge_id(edge)
                continue

            edge = edges[0]
            edge.destination.port = logical_port
            edge.id = self._format_ir_edge_id(edge)

    @staticmethod
    def _validate_ir_fan_in(dst_node: str, dst_port: str, edges: List[IREdge]) -> None:
        if len(edges) < 2:
            return

        ref_edge = edges[0]
        ref_type = ref_edge.type
        ref_adapter = ref_edge.adapter

        for edge in edges[1:]:
            if edge.type != ref_type:
                raise IRError(
                    ErrCode.IR_VAL_TYPE_MISMATCH,
                    f"Fan-in type mismatch on {dst_node}.{dst_port}",
                )
            if edge.adapter != ref_adapter:
                raise IRError(
                    ErrCode.IR_VAL_INVALID,
                    f"Fan-in adapter mismatch on {dst_node}.{dst_port}",
                )

    def _validate_lowered_services(self, ir: IR) -> None:
        self._build_handler_index(ir.nodes)

    @staticmethod
    def _format_ir_edge_id(edge: IREdge) -> str:
        return (
            f"{edge.source.node}.{edge.source.port}"
            f"->{edge.destination.node}.{edge.destination.port}"
        )

    def _build_edges(self, flow_graph: PipelineGraph) -> List[IREdge]:
        """Build IR edges from FlowGraph edges with port type validation."""
        # First pass: group edges by (dst_node, dst_port) to detect fan-in
        edges_by_dst: Dict[tuple, list] = {}
        for edge in flow_graph.edges:
            key = (edge.dst_node, edge.dst_port)
            if key not in edges_by_dst:
                edges_by_dst[key] = []
            edges_by_dst[key].append(edge)

        # Validate fan-in: same type and same adapter required
        fan_in_ports = set()
        for (dst_node, dst_port), edges in edges_by_dst.items():
            if len(edges) > 1:
                fan_in_ports.add((dst_node, dst_port))
                self._validate_fan_in(flow_graph, dst_node, dst_port, edges)

        # Second pass: build IR edges with fan-in port renaming
        ir_edges = []
        for edge in flow_graph.edges:
            src_node = flow_graph.nodes[edge.src_node]
            dst_node = flow_graph.nodes[edge.dst_node]

            # Get port types
            src_port_type = src_node.output_ports.get(edge.src_port)
            dst_port_type = dst_node.input_ports.get(edge.dst_port)

            if src_port_type is None:
                raise IRError(
                    ErrCode.IR_VAL_PORT_NOT_FOUND,
                    f"Source port '{edge.src_port}' missing",
                    node=edge.src_node,
                )
            if dst_port_type is None:
                raise IRError(
                    ErrCode.IR_VAL_PORT_NOT_FOUND,
                    f"Dest port '{edge.dst_port}' missing",
                    node=edge.dst_node,
                )

            if src_port_type != dst_port_type:
                raise IRError(
                    ErrCode.IR_VAL_TYPE_MISMATCH,
                    f"Type mismatch: {edge.src_node}.{edge.src_port}({type_to_str(src_port_type)}) -> "
                    f"{edge.dst_node}.{edge.dst_port}({type_to_str(dst_port_type)})",
                )

            # Determine destination port name (rename for fan-in)
            dst_port_key = (edge.dst_node, edge.dst_port)
            if dst_port_key in fan_in_ports:
                ir_dst_port = IR.make_fan_in_port(edge.src_node, edge.dst_port)
            else:
                ir_dst_port = edge.dst_port

            ir_edges.append(
                IREdge(
                    id=repr(edge),
                    type=type_to_str(src_port_type),
                    source=IREdgeSource(node=edge.src_node, port=edge.src_port),
                    destination=IREdgeDestination(node=edge.dst_node, port=ir_dst_port),
                    adapter=edge.metadata.get("adapter", {}),
                    qsize=edge.metadata.get("qsize", 10),
                    on_full=edge.metadata.get("on_full"),
                )
            )

        return ir_edges

    def _validate_fan_in(
        self, flow_graph: PipelineGraph, dst_node: str, dst_port: str, edges: list
    ) -> None:
        """Validate fan-in consistency."""
        if len(edges) < 2:
            return
        ref_edge = edges[0]
        ref_src = flow_graph.nodes[ref_edge.src_node]
        ref_type = ref_src.output_ports.get(ref_edge.src_port)
        ref_adapter = ref_edge.metadata.get("adapter", {})

        for edge in edges[1:]:
            src_node = flow_graph.nodes[edge.src_node]
            edge_type = src_node.output_ports.get(edge.src_port)
            edge_adapter = edge.metadata.get("adapter", {})

            if edge_type != ref_type:
                raise IRError(
                    ErrCode.IR_VAL_TYPE_MISMATCH,
                    f"Fan-in type mismatch on {dst_node}.{dst_port}",
                )
            if edge_adapter != ref_adapter:
                raise IRError(
                    ErrCode.IR_VAL_INVALID,
                    f"Fan-in adapter mismatch on {dst_node}.{dst_port}",
                )

    def _build_service_edges(self, ir_nodes: List[IRNode]) -> List[IREdge]:
        """Build service request/response edges.

        A node registers one IRServiceCaller per method it calls, but the
        request/response channel is per (caller, target) node pair — method
        dispatch travels in the payload. Deduplicate so multiple methods on
        the same target don't emit identical edges (duplicate edge ids).
        """
        edges = []
        for node in ir_nodes:
            seen_targets: Set[str] = set()
            for caller in node.service_callers:
                if caller.target_node in seen_targets:
                    continue
                seen_targets.add(caller.target_node)
                adapter = {"latest": {"buffer_size": 1}}
                # Request
                edges.append(
                    IREdge(
                        id=f"{node.id}._request_out->{caller.target_node}._request_in/{node.id}",
                        type="bytes",
                        source=IREdgeSource(node=node.id, port="_request_out"),
                        destination=IREdgeDestination(
                            node=caller.target_node, port=f"_request_in/{node.id}"
                        ),
                        adapter=adapter,
                        qsize=10,
                    )
                )
                # Response
                edges.append(
                    IREdge(
                        id=f"{caller.target_node}._response_out->{node.id}._response_in/{caller.target_node}",
                        type="bytes",
                        source=IREdgeSource(
                            node=caller.target_node, port="_response_out"
                        ),
                        destination=IREdgeDestination(
                            node=node.id, port=f"_response_in/{caller.target_node}"
                        ),
                        adapter=adapter,
                        qsize=10,
                    )
                )
        return edges

    def _build_topology(self, flow_graph: PipelineGraph) -> IRTopology:
        """Build IRTopology."""
        return IRTopology(
            sources=flow_graph.find_sources(),
            sinks=flow_graph.find_sinks(),
            groups=flow_graph.get_topological_groups(),
            node_count=flow_graph.get_node_count(),
            edge_count=flow_graph.get_edge_count(),
            has_cycle=flow_graph.has_cycles(),
            is_connected=flow_graph.is_connected(),
        )

    def _add_service_ports(self, ir_nodes: List[IRNode]) -> None:
        """Mutate nodes to add service ports."""
        handler_callers = {}
        for node in ir_nodes:
            for caller in node.service_callers:
                handler_callers.setdefault(caller.target_node, []).append(node.id)

        for node in ir_nodes:
            if node.service_callers:
                node.outputs["_request_out"] = "bytes"
                for caller in node.service_callers:
                    node.inputs[f"_response_in/{caller.target_node}"] = "bytes"
            if node.service_handlers:
                node.outputs["_response_out"] = "bytes"
                for caller_id in handler_callers.get(node.id, []):
                    node.inputs[f"_request_in/{caller_id}"] = "bytes"

    # --- Static Extraction Helpers ---

    @staticmethod
    def _extract_service_handlers(flow_class: type) -> List[IRServiceHandler]:
        handlers = getattr(flow_class, "__flow_service_handlers__", [])
        return [
            IRServiceHandler(
                service_id=h.descriptor.service_id, method=h.descriptor.method_name
            )
            for h in handlers
        ]

    @staticmethod
    def _extract_service_methods(flow_class: type) -> List[ServiceMethod]:
        return getattr(flow_class, "__flow_service_callers__", [])

    @staticmethod
    def _build_handler_index(ir_nodes: List[IRNode]) -> Dict[str, str]:
        handlers = {}
        for node in ir_nodes:
            for h in node.service_handlers:
                if h.service_id in handlers:
                    raise IRError(
                        ErrCode.IR_VAL_DUPLICATE_SERVICE,
                        f"Duplicate service: {h.service_id}",
                    )
                handlers[h.service_id] = node.id
        return handlers

    @staticmethod
    def _resolve_service_callers(
        node_id: str, methods: List[ServiceMethod], handlers: Dict[str, str]
    ) -> List[IRServiceCaller]:
        callers = []
        for m in methods:
            sid = m.descriptor.service_id
            if sid not in handlers:
                raise IRError(
                    ErrCode.IR_VAL_SERVICE_NOT_FOUND, f"Unknown service: {sid}"
                )
            callers.append(IRServiceCaller(service_id=sid, target_node=handlers[sid]))
        return callers

    def __repr__(self) -> str:
        return (
            f"PipelineBuilder(name='{self._name}', "
            f"handles={len(self._handles)}, "
            f"connections={len(self._connections)})"
        )
