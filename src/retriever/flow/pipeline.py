"""Explicit pipeline authoring surface.

`Pipeline` is the canonical way to build Retriever graphs in scripts, examples,
and tests. It owns the graph directly, validates to IR, and can either run on a
backend or step in-process for debugging and recording.
"""

from __future__ import annotations

import logging
import warnings
from collections.abc import Iterable, Mapping
from contextvars import ContextVar
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Type, Union

from retriever.flow.base import Flow
from retriever.flow.builder import PipelineBuilder
from retriever.flow.temporal import TemporalFlow

if TYPE_CHECKING:
    from retriever.config import RecordConfig
    from retriever.recording import CompositeRecordingSink
    from retriever.rt.stepper import StepResult

logger = logging.getLogger(__name__)


class Pipeline:
    """
    Explicit owner for an authored Retriever graph.

    Use `Pipeline` when you want a crisp launch point:
    - author nodes and edges directly on one object
    - validate into IR with `pipeline.validate(...)`
    - optionally lower composed pipeline wrappers during validation
    - run on a backend with `pipeline.run(...)`
    - or debug locally with `pipeline.step(...)`
    """

    def __init__(self, name: str = "pipeline", *, on_lag: Optional[str] = None, cycles: str = "warn"):
        self._builder = PipelineBuilder(name=name, cycles=cycles)
        self._builder.owner = self
        self._name = name
        self._context_token = None
        self._stepper = None
        self._step_recording: tuple[RecordConfig, CompositeRecordingSink] | None = None
        self._recording_sinks: set[CompositeRecordingSink] = set()
        self._recorded_steps = 0
        self._default_on_lag = on_lag

        # Control support (opt-in)
        self._controller: Optional[Any] = None
        self._control_channel: Optional[Any] = None
        self._web_dashboard: Optional[Any] = None
        self._keyboard_controller: Optional[Any] = None

    def set_on_lag(self, on_lag: Optional[str]) -> "Pipeline":
        """
        Set a pipeline-level default for Rate/Hybrid lag handling.

        The default is applied at `validate()` time to any node whose clock is still
        using the library default (`on_lag="warn"`).

        Per-node overrides are still possible by explicitly setting `Rate(on_lag=...)`
        or `Hybrid(on_lag=...)`.
        """
        self._default_on_lag = on_lag
        return self

    def _apply_clock_defaults(self) -> None:
        """
        Apply pipeline-level defaults to clocks, if configured.

        This is intentionally late-bound (at build time) so you can configure a pipeline
        after authoring and before running.
        """
        if self._default_on_lag is None:
            return

        from retriever.flow.clock import Rate, Hybrid
        from retriever.error import FlowError, ErrCode

        desired = Rate._normalize_on_lag(self._default_on_lag)
        allowed = {"drop", "warn", "error", "catch_up"}
        if desired not in allowed:
            raise FlowError(
                ErrCode.FLOW_CLOCK_INVALID,
                "Invalid pipeline on_lag policy",
                on_lag=self._default_on_lag,
                normalized=desired,
                allowed=sorted(allowed),
            )

        default_policy = "warn"

        for handle in self.get_handles():
            clock = handle.config.clock
            if (
                isinstance(clock, (Rate, Hybrid))
                and getattr(clock, "on_lag", default_policy) == default_policy
            ):
                clock.on_lag = desired

    def validate(self, *, lower_composite_flows: bool = True):
        """Validate the authored graph and compile it to IR.

        Args:
            lower_composite_flows: If True, replace in-process composite
                pipeline wrappers with their lowered child graph in the emitted
                IR. Keep this enabled for normal execution; disable only when
                you intentionally want to inspect wrapper nodes before lowering.
        """
        self._apply_clock_defaults()
        return self._builder.validate(lower_composite_flows=lower_composite_flows)

    def as_flow(
        self,
        *,
        input_ports: Iterable[str] | Mapping[str, str] = (),
        output_ports: Iterable[str] | Mapping[str, str] = (),
    ) -> Flow[Any, Any]:
        """Expose this pipeline as a typed flow with explicit boundary ports.

        Each selector has the form `node_id.port`. A mapping uses external
        port names as keys. For an iterable, names are inferred from the ports.
        The inner flows keep their own clocks. Build a fresh pipeline for
        each independent instance because the wrapper uses its live flows.
        """
        from retriever.registry.pipeline import _build_live_pipeline_flow

        return _build_live_pipeline_flow(
            self.get_name(),
            self,
            surface_policy="explicit",
            input_selectors=input_ports,
            output_selectors=output_ports,
        )

    def visualize(
        self,
        path: str | Path = "pipeline_viz.html",
        *,
        open_browser: bool = False,
    ) -> Path:
        """
        Generate an interactive HTML visualization of the pipeline.

        Args:
            path: Output file path for the HTML visualization.
            open_browser: If True, open the visualization in the default browser.

        Returns:
            Path: The absolute path to the generated HTML file.

        Example:
            pipe.visualize("my_pipeline.html")
            pipe.visualize("debug.html", open_browser=True)
        """
        ir = self.validate()
        ir.visualize(str(path), open_browser=False)

        if open_browser:
            import webbrowser
            webbrowser.open(f"file://{Path(path).resolve()}")

        return Path(path).resolve()

    # ========================================================================
    # Delegate Context / Builder Methods
    # ========================================================================

    def __enter__(self) -> "Pipeline":
        # Set Pipeline as active context (not the inner builder)
        # This ensures isinstance(ctx, Pipeline) works in TemporalFlow.then()
        from retriever.flow.builder import _active_context
        self._context_token = _active_context.set(self)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        from retriever.flow.builder import _active_context
        if self._context_token is not None:
            _active_context.reset(self._context_token)
            self._context_token = None
        return False

    def register_connection(self, *args, **kwargs):
        return self._builder.register_connection(*args, **kwargs)

    def get_handles(self) -> List[TemporalFlow]:
        return self._builder.get_handles()

    def get_flow_dict(self) -> Dict[str, TemporalFlow]:
        return self._builder.get_flow_dict()

    def select_flow(self, selector: str) -> TemporalFlow:
        return self._builder.select_flow(selector)

    def get_connections(self) -> List[Any]:
        return self._builder.get_connections()

    def get_handle_for_node(self, node_id: str) -> TemporalFlow:
        return self._builder.get_handle_for_node(node_id)

    def get_node_id(self, handle: TemporalFlow) -> str:
        return self._builder.get_node_id(handle)

    def get_name(self) -> str:
        return self._builder.get_name()

    def get_graph(self):
        """Get the underlying PipelineGraph (physical structure). Deprecated alias for graph()."""
        warnings.warn(
            "Pipeline.get_graph() is deprecated; use Pipeline.graph() instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self._builder.graph

    def graph(self):
        """Get the underlying PipelineGraph (physical structure)."""
        return self._builder.graph

    def connect(
        self,
        src: TemporalFlow,
        dst: TemporalFlow,
        *,
        map: Optional[Dict[str, str]] = None,
        sync: Optional[Union[Any, Dict[str, Any]]] = None,
        edge_config: Optional[Dict[str, Any]] = None,
        qsize: int = 10,
        on_full: Optional[str] = None,
    ) -> "Pipeline":
        """Connect two handles inside this pipeline.

        Args:
            src: Source TemporalFlow.
            dst: Destination TemporalFlow.
            map: Port mapping (e.g., {"a": "b"}). Default {"*": "*"} auto-matches.
            sync: Sync adapter(s). Can be:
                  - Single adapter: applied to all edges (e.g., `Latest()`)
                  - Dict[str, Adapter]: per-port adapters (e.g., `{"a": Hold(), "b": Latest()}`)
                  If None, falls back to `retriever.config.init(default_sync=...)`.
                  Shared examples should prefer explicit `sync=` on every edge.
            edge_config: Optional per-port queue/adapter overrides.
            qsize: Queue size for buffering.
            on_full: Optional queue-full policy for edges from this connection.

        Raises:
            FlowError: If sync is None and no global default_sync is configured.
        """
        from retriever.config import get_global_config
        from retriever.error import FlowError, ErrCode

        # Resolve sync: explicit > global default > error
        if sync is None:
            sync = get_global_config().get("default_sync")
            if sync is None:
                raise FlowError(
                    ErrCode.FLOW_CONNECTION_INVALID,
                    "sync= is required. Set a shared default with retriever.config.init(default_sync=...) "
                    "or pass sync= to each connect() call.",
                    src=src.flow.__class__.__name__,
                    dst=dst.flow.__class__.__name__,
                )

        self._builder.register_connection(
            src=src,
            dst=dst,
            map=map or {"*": "*"},
            sync=sync,
            edge_config=edge_config,
            qsize=qsize,
            on_full=on_full,
        )
        src.pipeline = self
        dst.pipeline = self
        self._stepper = None
        return self

    def merge(self, other: "Pipeline") -> "Pipeline":
        """
        Merge another Pipeline into this one.

        This is primarily used when two independently-built handle chains are
        connected together. After merging, all handles from `other` will point
        to `self`.
        """
        if other is self:
            return self
        self._check_flow_edit()
        other._check_flow_edit()

        for conn in other.get_connections():
            src = other.get_handle_for_node(conn.src_node_id)
            dst = other.get_handle_for_node(conn.dst_node_id)
            self._builder.register_connection(
                src=src,
                dst=dst,
                map=conn.map,
                sync=conn.sync,
                edge_config=conn.edge_config,
                qsize=conn.qsize,
                on_full=conn.on_full,
            )

        for handle in other.get_handles():
            handle.pipeline = self

        self._stepper = None
        return self

    def replace(
        self,
        old: TemporalFlow,
        new: TemporalFlow,
        *,
        keep_id: bool = True,
    ) -> "Pipeline":
        """
        Replace a node handle inside this pipeline.

        This is primarily intended for debugging workflows, e.g. swapping a real
        camera source for a replay source while keeping the rest of the pipeline.
        """
        from retriever.error import FlowError, ErrCode

        if old is new:
            return self
        self._check_flow_edit()
        if new.pipeline is not None and new.pipeline is not self:
            raise FlowError(
                ErrCode.FLOW_CONNECTION_INVALID,
                "Cannot replace with a handle that already belongs to a different Pipeline.",
            )

        old_id = self.get_node_id(old)
        existing_id = None
        for node_id, handle in self._builder._handles.items():  # type: ignore[attr-defined]
            if handle is new:
                existing_id = node_id
                break
        if existing_id is not None and existing_id != old_id:
            raise FlowError(
                ErrCode.FLOW_CONNECTION_INVALID,
                f"Replacement handle is already registered as '{existing_id}' in this pipeline.",
                node_id=existing_id,
            )

        if keep_id:
            new_id = old_id
            new.name = old_id
        else:
            new_id = existing_id or self._builder._register_handle(new)  # type: ignore[attr-defined]

            # Rewrite connections when the node id changes.
            for conn in self._builder._connections:  # type: ignore[attr-defined]
                if conn.src_node_id == old_id:
                    conn.src_node_id = new_id
                if conn.dst_node_id == old_id:
                    conn.dst_node_id = new_id

        # Swap handle table
        self._builder._handles.pop(old_id, None)  # type: ignore[attr-defined]
        self._builder._handles[new_id] = new  # type: ignore[attr-defined]

        # Update pipeline owner pointers
        old.pipeline = None
        new.pipeline = self

        # Invalidate caches
        self._builder._graph = None  # type: ignore[attr-defined]
        self._stepper = None
        return self

    def _build_ir(self):
        """Build backend-ready IR (Internal)."""
        return self.validate(lower_composite_flows=True)

    def build_execution(self, *, policy: Any = "aggressive", **kwargs: Any):
        """Build an ExecutionGraph from this pipeline's IR."""
        ir = self._build_ir()
        return ir.compile(policy=policy, **kwargs)

    def step(self, *, now: Optional[float] = None, dt: Optional[float] = None,
             honor_rates: bool = False, record: str | Path | RecordConfig | None = None) -> StepResult:
        """
        Execute one discrete step in-process for interactive debugging or unit tests.

        By default a manual step runs every periodic flow once per call, whatever its rate.
        For full execution on backends, use `run(...)`.

        Args:
            now: Logical time for this step when supplied. Recording also treats it as logical time.
            dt: Optional logical time delta (seconds) to advance an internal clock.
            honor_rates: A manual step that crosses one or more ticks of a periodic
                flow runs that flow once at the supplied time. Use `run_logical()`
                to execute every tick.
            record: Start recording to a path or RecordConfig. Later calls continue
                the recording until `close_stepper()` saves it.

        Returns:
            `StepResult` (see `retriever.rt.stepper.StepResult`)
        """
        stepper = self._get_stepper()

        if record is not None:
            self._open_step_recording(record, now=now, dt=dt)
        elif self._step_recording is not None:
            self._step_recording[1]._check_step_clock(self._supports_wall_clock_recording, now=now, dt=dt)
        if honor_rates:
            result = stepper.step(now=now, dt=dt, honor_rates=True)
        else:
            result = stepper.step(now=now, dt=dt)
        if self._step_recording is not None:
            self._step_recording[1].write_step(result, self._recorded_steps)
            self._recorded_steps += 1
        return result

    def _get_stepper(self):
        from retriever.rt.stepper import PipelineStepper

        if self._stepper is None:
            self._stepper = PipelineStepper(self)
        return self._stepper

    def _supports_wall_clock_recording(self) -> bool:
        return self._get_stepper()._supports_wall_clock_recording

    def _check_flow_edit(self) -> None:
        if self._recording_sinks:
            raise ValueError("Pipeline: cannot change flows while recording; close the recording first")

    def _open_recording_sink(self, sink: CompositeRecordingSink) -> None:
        sink.open()
        self._recording_sinks.add(sink)

    def _close_recording_sink(self, sink: CompositeRecordingSink, *, discard: bool = False) -> None:
        if discard:
            try:
                sink._discard()
            finally:
                self._recording_sinks.discard(sink)
        else:
            sink.close()
            self._recording_sinks.discard(sink)

    def _open_step_recording(
        self, record: str | Path | RecordConfig, *, now: float | None = None, dt: float | None = None
    ) -> bool:
        from retriever.config import RecordConfig
        from retriever.recording import build_recording_sink

        config = record if isinstance(record, RecordConfig) else RecordConfig(path=record)
        if self._step_recording is not None:
            if config != self._step_recording[0]:
                raise ValueError("Pipeline: close_stepper() before changing the recording configuration")
            self._step_recording[1]._check_step_clock(self._supports_wall_clock_recording, now=now, dt=dt)
            return False
        sink = build_recording_sink(config, app_id=self._name)
        sink._check_step_clock(self._supports_wall_clock_recording, now=now, dt=dt)
        self._open_recording_sink(sink)
        self._step_recording = (config, sink)
        self._recorded_steps = 0
        return True

    def _close_step_recording(self) -> None:
        if self._step_recording is not None:
            _, sink = self._step_recording
            self._close_recording_sink(sink)
            self._step_recording = None

    def run_logical(self, until: float, *, start: float = 0.0,
                    stop: Callable[[StepResult], bool] | None = None,
                    record: str | Path | RecordConfig | None = None) -> list[StepResult]:
        """
        Run the pipeline in deterministic logical time over [start, until).

        Steps at every tick of the pipeline's covering clock (the union of its Rate
        clocks, nested groups included). Rate flows follow their clock grids,
        Trigger flows run on new arrivals, and flows run in dependency order.
        Composite wrappers advance their nested pipelines on every covering tick.
        The inner clocks determine when those flows run, so a 10 Hz flow inside
        a wrapper declared at 2 Hz still runs at 10 Hz. For the same inputs and
        initial state the returned trace is the same on every call.

        Only the periodic ticks of the covering clock are stepped: an input injected
        between ticks (for example at 0.35 with ticks at 0.3 and 0.4) is read, and
        wakes Trigger/Hybrid flows, at the next tick. The run starts a fresh rate
        cursor at `start`, so earlier manual `step()` calls do not suppress its first
        ticks; Flow state and buffered inputs are kept (call `reset()` for a fresh
        run). The diagnostic trace retains every step snapshot in memory, so memory
        use grows with the number of covering ticks. Use recording to capture inputs
        for replay.

        If `stop(result)` is true, include that tick and end the run. Give
        `record` a path or RecordConfig to save a recording of the run.

        Returns:
            List of `StepResult`, one per covering tick up to and including
            the tick where `stop(result)` is true.
        """
        import math

        from retriever.ir.clock_algebra import covering_clock
        from retriever.rt.stepper import PipelineStepper

        if not (math.isfinite(start) and math.isfinite(until)):
            raise ValueError("run_logical requires finite bounds")
        cover = covering_clock(self._build_ir())
        if not cover.rates_hz:
            raise ValueError("run_logical needs at least one Rate clock in the pipeline")
        if self._stepper is None:
            self._stepper = PipelineStepper(self)
        self._stepper.restart_rate_cursor()
        started_recording = record is not None and self._open_step_recording(record, now=start)
        results = []
        try:
            for t in cover.ticks(start, until):
                result = self.step(now=t, honor_rates=True)
                results.append(result)
                if stop is not None and stop(result):
                    break
        finally:
            if started_recording:
                self._close_step_recording()
        return results

    def inject_input(
        self,
        node: Union[str, TemporalFlow],
        port: str,
        value: Any,
        *,
        timestamp: Optional[float] = None,
    ) -> "Pipeline":
        """
        Inject one external input value into a node for the next in-process step.

        This is intended for composite/debugging workflows where a pipeline has
        surfaced but unconnected input ports.
        """
        from retriever.rt.stepper import PipelineStepper

        if self._stepper is None:
            self._stepper = PipelineStepper(self)

        node_id = node if isinstance(node, str) else self.get_node_id(node)
        self._stepper.inject_input(node_id, port, value, timestamp=timestamp)
        return self

    def inject_inputs(
        self,
        values: Dict[str, Dict[str, Any]],
        *,
        timestamp: Optional[float] = None,
    ) -> "Pipeline":
        """Inject a batch of external input values into surfaced pipeline ports."""
        from retriever.rt.stepper import PipelineStepper

        if self._stepper is None:
            self._stepper = PipelineStepper(self)

        self._stepper.inject_inputs(values, timestamp=timestamp)
        return self

    def reset(self) -> None:
        """
        Reset in-process execution state (debugging).

        - If a stepper exists, calls `PipelineStepper.reset()` (clears buffers + calls `Flow.reset()`).
        - If no stepper exists yet, calls `Flow.reset()` on all handles (best-effort).

        This is intended to feel like a lightweight gym-style `env.reset()` for
        debugging and record/replay workflows.
        """
        if self._stepper is not None:
            self._stepper.reset()
            return

        for handle in self.get_handles():
            try:
                handle.flow.reset()
            except Exception:
                logger.warning(
                    "Flow.reset() failed during Pipeline.reset() for node '%s' (%s)",
                    self.get_node_id(handle),
                    type(handle.flow).__name__,
                    exc_info=True,
                )

    def close_stepper(self) -> None:
        """
        Save any step recording, finalize in-process flows, and drop the stepper.

        Use this when your pipeline uses hardware resources (camera, sockets, etc.)
        and you want to ensure `Flow.finalize()` is invoked.
        """
        try:
            self._close_step_recording()
            for sink in tuple(self._recording_sinks):
                if sink._closing:
                    self._close_recording_sink(sink)
        finally:
            if self._stepper is not None:
                self._stepper.close()
                self._stepper = None

    # ==================================================================================
    # Control System
    # ==================================================================================

    def _enable_control_from_config(self, config: Any) -> Any:
        """Internal: Enable control from ControlConfig."""
        try:
            from retriever.rt.control.channel import MPControlChannel
            from retriever.rt.control.controller import PipelineController
        except ImportError:
            raise ImportError(
                "Control system not available. Ensure retriever.rt.control is installed."
            )

        self._control_channel = MPControlChannel()
        self._controller = PipelineController(self, self._control_channel)

        if config.web_port:
            try:
                from retriever.rt.control.web import WebDashboard
                config_info = {
                    "Pipeline": self._name or "Unnamed",
                    "Control Features": "Web Dashboard + Individual Flow Control",
                }
                if config.keyboard:
                    config_info["Keyboard Controls"] = "Enabled"
                self._web_dashboard = WebDashboard(
                    self._controller,
                    port=config.web_port,
                    config_info=config_info
                )
            except ImportError:
                logger.warning("Web dashboard requires the control environment: pixi run -e control ...")

        if config.keyboard:
            try:
                from retriever.rt.control.keyboard import GlobalKeyboardController
                self._keyboard_controller = GlobalKeyboardController(self._controller)
            except ImportError:
                logger.warning("Keyboard control requires the control environment and desktop input permissions: pixi run -e control ...")

        return self._controller

    @property
    def controller(self) -> Optional[Any]:
        """Get the controller if control is enabled."""
        return self._controller

    # ==================================================================================
    # Stepper-first Record / Replay helpers
    # ==================================================================================

    def _create_recorder(self, handle: TemporalFlow, *, name: str = "stream"):
        """
        Create an in-process recorder bound to this pipeline and handle.

        This is a thin convenience wrapper around `retriever.rt.stepper.EventStreamRecorder`.
        Internal method - use `record()` for the main recording API.
        """
        from retriever.rt.stepper import EventStreamRecorder

        return EventStreamRecorder(self, handle, name=name)

    def record(
        self,
        arg1: TemporalFlow | str | Path | Any,
        arg2: Optional[str | Path] = None,
        *,
        steps: int,
        dt: Optional[float] = None,
        sleep_s: float = 0.0,
        name: str = "stream",
        visualize: bool = False,
    ):
        """
        Record `steps` iterations via `Pipeline.step()` and save to one or more artifacts.

        The format is auto-detected from the file extension:
        - `.mcap`: Records ALL pipeline outputs (session recording, replayable).
        - `.rrd`: Records ALL pipeline outputs as a native Rerun recording (inspectable and replayable).
        - `.recorded-run`: Records tick-aligned step inputs, controller outputs, and simulator effects.
        - `.pkl.gz`: Records ONLY the specified handle (stream recording).

        Usage:
            # Record entire session to MCAP (recommended)
            pipe.record("session.mcap", steps=50)

            # Record entire session to Rerun recording
            pipe.record("session.rrd", steps=50)

            # Record both artifacts from one run
            pipe.record(RecordConfig(path="session.rrd", mirrors=("session.mcap",)), steps=50)

            # Legacy: Record specific stream to pickle
            pipe.record(camera, "stream.pkl.gz", steps=50)

        Args:
            arg1: Output Path (for session) OR TemporalFlow (for single stream)
            arg2: Output Path (if arg1 is handle)
            steps: Number of step iterations
            dt: Logical dt per step (seconds)
            sleep_s: Sleep seconds between steps
            name: Name for the recorded stream
            visualize: Stream to Rerun live viewer during recording (default False)
        """
        import time as _time
        from retriever.flow.temporal import TemporalFlow
        from retriever.config import RecordConfig
        from retriever.recording import build_recording_sink, detect_recording_format

        # Parse arguments to support both signatures
        handle: Optional[TemporalFlow] = None
        path: Path
        record_cfg: Optional[RecordConfig] = None

        if isinstance(arg1, TemporalFlow):
            # pipe.record(handle, path, ...)
            handle = arg1
            if arg2 is None:
                raise ValueError("When passing a handle, you must also provide a path.")
            path = Path(arg2)
        elif isinstance(arg1, RecordConfig):
            if arg2 is not None:
                raise ValueError("RecordConfig already supplies the output path; do not pass a second path.")
            record_cfg = arg1
            path = Path(record_cfg.path)
        else:
            # pipe.record(path, ...)
            path = Path(arg1)  # type: ignore

        path = Path(path)
        session_format = record_cfg.format if record_cfg is not None else detect_recording_format(path)
        use_session_recording = session_format is not None

        if not use_session_recording and handle is None:
            raise ValueError("Legacy recording (.pkl.gz) requires a specific TemporalFlow argument.")

        if record_cfg and record_cfg.visualize and not visualize:
            visualize = True

        # Setup Rerun streaming if enabled
        rerun_manager = None
        if visualize:
            from retriever.lib.rerun import RerunConfig, RerunManager

            config = RerunConfig(mode="spawn")
            rerun_manager = RerunManager(config, app_id=self._name)
            rerun_manager.init()

        recording_sink = None
        if use_session_recording:
            record_cfg = record_cfg or RecordConfig(path=path)
            recording_sink = build_recording_sink(record_cfg, app_id=self._name)
            if steps > 0:
                recording_sink._check_step_clock(self._supports_wall_clock_recording, dt=dt)
            self._open_recording_sink(recording_sink)

        # Run steps and record
        # For legacy pickle recording, we need the recorder wrapper around the specific handle
        rec = self._create_recorder(handle, name=name) if not use_session_recording else None
        try:
            for i in range(steps):
                if i and recording_sink:
                    recording_sink._check_step_clock(self._supports_wall_clock_recording, dt=dt)
                result = self.step(dt=dt)

                if recording_sink:
                    recording_sink.write_step(result, i)

                if rerun_manager:
                    rerun_manager.log_step_result(result, i)

                if sleep_s > 0:
                    _time.sleep(sleep_s)

                if rec:
                    node_id = self.get_node_id(handle)
                    out = result.outputs.get(node_id)
                    if out is None:
                        out = rec.output_type()
                    rec.buffer.append((result.now, out))
        finally:
            if recording_sink:
                self._close_recording_sink(recording_sink)

            if rec:
                rec.save(path)

            if rerun_manager:
                rerun_manager.cleanup()

        return None if use_session_recording else rec.buffer

    # Alias for backwards compatibility
    def record_to(self, *args, stream_rerun: bool = False, **kwargs):
        """Deprecated alias for record(). Use record() instead."""
        warnings.warn(
            "Pipeline.record_to() is deprecated; use Pipeline.record() or Pipeline.run(record=...) instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.record(*args, visualize=stream_rerun, **kwargs)

    def view(self, path: str | Path) -> None:
        """
        Open a persisted recording artifact in a local Rerun viewer when available.

        Args:
            path: Path to .mcap or .rrd file

        Example:
            pipe.record(camera, "session.mcap", steps=50)
            pipe.view("session.mcap")  # Opens a local Rerun viewer when available
        """
        from retriever.recording import view_recording

        view_recording(path)

    def replay(
        self,
        handle: TemporalFlow,
        *,
        buffer: Optional[Any] = None,
        path: str | Path | None = None,
        clock: Optional[Any] = None,
        output_type: Optional[Type] = None,
        timestamped: bool = False,
    ) -> TemporalFlow:
        """
        Replace `handle` with an in-process replay source and return the new handle.

        Provide exactly one of:
        - `buffer`: a `TimedBuffer[T] = list[(ts, value)]`
        - `path`: path to a recording (.mcap, .rrd, or .pkl.gz)

        The format is auto-detected from the file extension.
        `.mcap` and `.rrd` are replayable when they contain Retriever replay payloads.
        By default, the replay node reuses the replaced handle's clock and output type.
        It emits one recorded output per tick, ignoring timestamps. Opt into
        `timestamped=True` to wait for each recorded time and retain its publication
        timestamp. Times are nondecreasing seconds, with the same origin as
        `step(now=...)`. At most one due output is emitted per tick; no sleeping
        or rebasing occurs. This mode requires in-process stepping. Anchor with
        `step(now=...)` before advancing with `dt`. MCAP replay uses exact step
        metadata times; timestamped RRD replay is not supported.
        """
        from retriever.rt.stepper import load_timed_buffer, replay_flow

        if (buffer is None) == (path is None):
            raise ValueError("Provide exactly one of `buffer=` or `path=`.")

        if clock is None:
            clock = handle.config.clock

        if output_type is None:
            output_type = handle.flow.output_type
            if output_type is None:
                raise TypeError(
                    "Handle output type is not available; add Flow type parameters [I, O]."
                )

        if buffer is None:
            path = Path(path)  # type: ignore[arg-type]
            node_id = self.get_node_id(handle)
            suffix = path.suffix.lower()
            if suffix in {".mcap", ".rrd"}:
                from retriever.recording import read_node_stream_from_recording

                if timestamped:
                    buffer = read_node_stream_from_recording(
                        path, node_id, output_type=output_type, preserve_step_time=True
                    )
                else:
                    buffer = read_node_stream_from_recording(path, node_id, output_type=output_type)
            else:
                buffer = load_timed_buffer(path)

        replay = replay_flow(
            buffer, output_type=output_type, timestamped=timestamped
        ) @ clock  # type: ignore[arg-type]
        self.replace(handle, replay)
        return replay

    def replay_from(
        self,
        path: str | Path,
        inputs: List[TemporalFlow],
        *,
        timestamped: bool = False,
    ) -> None:
        """
        Configure multiple inputs to replay from one recording artifact.

        Deprecated: prefer calling `Pipeline.replay(...)` per input handle.
        """
        warnings.warn(
            "Pipeline.replay_from() is deprecated; use Pipeline.replay() instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        for handle in inputs:
            if timestamped:
                self.replay(handle, path=path, timestamped=True)
            else:
                self.replay(handle, path=path)

    def reset_stepper(self) -> None:
        """Reset in-process stepper state (buffers + Flow.reset)."""
        if self._stepper is not None:
            self._stepper.reset()

    def run(
        self,
        *,
        backend: Optional[str] = None,
        duration: Optional[float] = None,
        blocking: bool = True,
        log_config: Optional[Any] = None,
        backend_config: Optional[Dict[str, Any]] = None,
        deploy: Optional[Dict[Any, str]] = None,
        visualize: Optional[str] = None,
        record: Optional[Union[str, Any]] = None, # RecordConfig
        control: Optional[Any] = None,  # ControlConfig
    ):
        """
        Execute this pipeline on a runtime backend.

        Args:
            backend: Backend name ("multiprocessing", "dora", "in-process").
                     Defaults to the global `retriever.config.init(backend=...)` value
                     when set, otherwise "multiprocessing".
            duration: Optional duration in seconds (None = run indefinitely).
            blocking: If True, wait for completion.
            log_config: Optional LogConfig.
            visualize: Currently only `"rerun"` is supported here for live streaming.
            record: Path (str) or RecordConfig to enable recording.
                    Requires `backend="in-process"`. When combined with
                    `duration=...`, the in-process loop advances logical steps
                    as fast as possible; `duration` limits wall-clock run time,
                    not exact step count. Prefer `pipe.record(...)` when you
                    need explicit logical-step recording.
            control: ControlConfig for pause/resume/reset control.
                     Example: control=ControlConfig(web_port=8080)
            deploy: Dict mapping TemporalFlow or node_id (str) to machine name.
                    Only supported on the Dora backend.
        """

        from retriever.rt.runtime import execute_ir
        from retriever.config import RecordConfig, get_global_config

        # Resolve global config defaults
        glob = get_global_config()
        backend_was_explicit = backend is not None
        if backend is None:
            backend = glob.get("backend", "multiprocessing")

        # Resolve control config: arg > global
        control_cfg = control or glob.get("control")
        if control_cfg and control_cfg.enabled:
            # Enable control if not already enabled
            if not self._controller:
                self._enable_control_from_config(control_cfg)

        # Resolve recording config
        # hierarchy: arg > global
        record_cfg = None
        if record is not None:
             if isinstance(record, (str, Path)):
                 record_cfg = RecordConfig(path=record)
             else:
                 record_cfg = record
        elif glob.get("record"):
             # Global default
             record_cfg = glob["record"]

        if record_cfg and backend != "in-process":
            current = backend if backend_was_explicit else f"default backend '{backend}'"
            raise ValueError(
                "pipe.run(record=...) requires backend='in-process'. "
                f"Got {current}. Use pipe.record(...) for explicit stepper recording "
                "or pass backend='in-process' directly."
            )

        # Prepare backend config: merge global defaults with local overrides
        global_backend_config = glob.get("backend_config", {})
        local_backend_config = backend_config or {}
        backend_config = {**global_backend_config, **local_backend_config}

        if record_cfg and duration is not None:
            logger.warning(
                "pipe.run(record=...) uses the in-process stepper and advances logical steps at simulation speed; duration limits wall-clock run time, not step count. Use pipe.record(..., steps=..., dt=...) when you need exact logical steps."
            )

        # Inject control channel if enabled
        if self._control_channel:
            backend_config["control_channel"] = self._control_channel

        affinity_overrides: Dict[str, str] = {}
        for handle in self.get_handles():
            resources = getattr(handle.config, "resources", None)
            host_affinity = getattr(resources, "host_affinity", None)
            if host_affinity:
                affinity_overrides[self.get_node_id(handle)] = host_affinity[0]

        if (deploy or affinity_overrides) and backend != "dora":
            if record_cfg is not None:
                raise ValueError(
                    "Deployment affinity is not supported with pipe.run(record=...). "
                    "Use pipe.record(...) for local recording without deploy()/host affinity."
                )
            else:
                raise ValueError(
                    "Deployment affinity is only supported with backend='dora'. Remove deploy()/deploy= or run with backend='dora'."
                )

        # Handle deployment overrides
        if deploy:
            overrides = {}
            for target, machine in deploy.items():
                if hasattr(target, 'flow'):  # Is TemporalFlow
                    node_id = self.get_node_id(target)
                    overrides[node_id] = machine
                elif isinstance(target, str):
                    node_id = target
                    overrides[node_id] = machine
                else:
                    raise ValueError(f"Invalid deploy target: {target} (expected TemporalFlow or str ID)")

                if node_id in affinity_overrides and affinity_overrides[node_id] != machine:
                    logger.warning(
                        "Overriding deploy() host affinity for node '%s' from '%s' to '%s' via Pipeline.run(deploy=...).",
                        node_id,
                        affinity_overrides[node_id],
                        machine,
                    )

            backend_config["deployment_overrides"] = overrides



        # Inject live pipeline instance for in-process backend optimization
        if backend == "in-process":
             backend_config["pipeline_instance"] = self
             # Pass record config explicitly if we possess it (engine will assume it)
             if record_cfg:
                 backend_config["record"] = record_cfg

        # Start web dashboard if enabled
        if self._web_dashboard:
            # Update config info with execution details
            self._web_dashboard.config_info.update({
                "Backend": backend,
                "Duration": f"{duration}s" if duration else "Unlimited",
            })
            self._web_dashboard.start(blocking=False)

        # Enable visualization if requested
        if record_cfg and getattr(record_cfg, "visualize", False) and visualize is None:
            visualize = "rerun"

        if visualize == "rerun" or visualize is True:
            import retriever.lib.rerun
            retriever.lib.rerun.enable_rerun_logging(self) # Still init process for safety/pre-checks

            # Ensure backend knows to use Rerun
            if "rerun_config" not in backend_config:
                 backend_config["rerun_config"] = {"mode": "spawn"}

        ir = self._build_ir()
        try:
            return execute_ir(
                ir,
                backend=backend,
                duration=duration,
                blocking=blocking,
                log_config=log_config,
                backend_config=backend_config,
            )
        finally:
            if blocking and self._web_dashboard:
                self._web_dashboard.stop()


# ==================================================================================
# Default Pipeline Ergonomics (Global / Thread-local)
# ==================================================================================

_default_pipeline_var: ContextVar[Optional[Pipeline]] = ContextVar(
    "default_pipeline", default=None
)


def reset_default_pipeline() -> Pipeline:
    """Reset and return a fresh default pipeline."""
    pipe = Pipeline("default")
    _default_pipeline_var.set(pipe)
    return pipe


def clear_default_pipeline() -> None:
    """Clear the thread-local default pipeline so the next access recreates it."""
    _default_pipeline_var.set(None)


def default_pipeline() -> Pipeline:
    """
    Get the current default pipeline (creating one if needed).
    """
    pipe = _default_pipeline_var.get()
    if pipe is None:
        pipe = Pipeline("default")
        _default_pipeline_var.set(pipe)
    return pipe


def connect(
    src: TemporalFlow,
    dst: TemporalFlow,
    *,
    map: Optional[Dict[str, str]] = None,
    sync: Optional[Any] = None,
    edge_config: Optional[Dict[str, Any]] = None,
    qsize: int = 10,
    on_full: Optional[str] = None,
) -> Pipeline | PipelineBuilder:
    """
    Connect two flows in the active context (or default pipeline).

    1. If a PipelineBuilder is active (via `with Pipeline():` or `with PipelineBuilder():`), use it.
    2. Otherwise, use `retriever.default_pipeline()`.
    """
    # Check for active context
    ctx = PipelineBuilder.active()

    if ctx is None:
        # Fallback to default pipeline
        ctx = default_pipeline()

    # Reuse Pipeline.connect logic if available (handles defaults)
    if isinstance(ctx, Pipeline):
        return ctx.connect(
            src,
            dst,
            map=map,
            sync=sync,
            edge_config=edge_config,
            qsize=qsize,
            on_full=on_full,
        )

    # Check if context belongs to a pipeline (Composition support)
    if getattr(ctx, "owner", None) and isinstance(ctx.owner, Pipeline):
        return ctx.owner.connect(
            src,
            dst,
            map=map,
            sync=sync,
            edge_config=edge_config,
            qsize=qsize,
            on_full=on_full,
        )

    if sync is None:
        from retriever.config import get_global_config
        from retriever.error import FlowError, ErrCode

        sync = get_global_config().get("default_sync")
        if sync is None:
            raise FlowError(
                ErrCode.FLOW_CONNECTION_INVALID,
                "sync= is required. Set a shared default with retriever.config.init(default_sync=...) "
                "or pass sync= to each connect() call.",
                src=src.flow.__class__.__name__,
                dst=dst.flow.__class__.__name__,
            )

    ctx.register_connection(
        src,
        dst,
        map=map or {"*": "*"},
        sync=sync,
        edge_config=edge_config,
        qsize=qsize,
        on_full=on_full,
    )
    
    # Try to set pipeline pointer if possible
    pipeline_ref = getattr(ctx, "owner", None) if isinstance(getattr(ctx, "owner", None), Pipeline) else None
    src.pipeline = pipeline_ref
    dst.pipeline = pipeline_ref
    return ctx


def run(
    *,
    backend: str = "multiprocessing",
    duration: Optional[float] = None,
    blocking: bool = True,
    log_config: Optional[Any] = None,
    backend_config: Optional[Dict[str, Any]] = None,
    deploy: Optional[Dict[Any, str]] = None,
    visualize: Optional[str] = None,
    record: Optional[Union[str, Any]] = None,
    control: Optional[Any] = None,
):
    """
    Run the thread-local default pipeline.

    Equivalent to:
        retriever.default_pipeline().run(...)

    This is a convenience surface for notebooks and small experiments. Shared
    scripts should usually keep an explicit `Pipeline` object and call
    `pipe.run(...)` directly.
    """
    return default_pipeline().run(
        backend=backend,
        duration=duration,
        blocking=blocking,
        log_config=log_config,
        backend_config=backend_config,
        deploy=deploy,
        visualize=visualize,
        record=record,
        control=control,
    )



def step(*, now: Optional[float] = None, dt: Optional[float] = None):
    """
    Execute one discrete debugging step on the default pipeline.

    Equivalent to:
        retriever.default_pipeline().step(...)
    """
    return default_pipeline().step(now=now, dt=dt)


def reset() -> None:
    """
    Reset execution state of the default pipeline (buffers, flows).

    Equivalent to:
        retriever.default_pipeline().reset()
    """
    return default_pipeline().reset()


def view(path: str | Path) -> None:
    """
    Open a persisted recording artifact in Rerun.

    Args:
        path: Path to .mcap or .rrd file

    Example:
        import retriever

        # Record a session
        pipe.record(camera, "session.mcap", steps=50)

        # View it later
        retriever.view("session.mcap")
    """
    from retriever.recording import view_recording

    view_recording(path)


__all__ = [
    "Pipeline",
    "reset_default_pipeline",
    "default_pipeline",
    "connect",
    "run",
    "step",
    "reset",
    "view",
]
