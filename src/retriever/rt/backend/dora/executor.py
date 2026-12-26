"""
DoraExecutor - Dora-based executor for flows.

Wraps a Flow for execution in a separate process using dora.Node for communication.
Flow.step() may yield ServiceCall for async RPC - executor drives the generator.
"""

import time
import uuid
import dora
import multiprocessing
from typing import Callable, Dict, List, Optional, Any, Generator

from retriever.flow.base import Flow
from retriever.flow.clock import Clock
from retriever.ir.core import IRNode, IRVizPolicy
from retriever.rt.step import IOStep
from retriever.flow.adapter import Adapter
from retriever.flow.service import ServiceCall, parse_service_id
from retriever.rt.backend._shared import (
    build_rerun_path,
    configure_worker_logging,
    ensure_runtime_flow_initialized,
    is_synchronized,
    poll_control_command,
    reset_adapters,
    resolve_viz_policy,
    setup_worker_control_channel,
    shutdown_worker_otel,
)
from retriever.rt.backend.interface import Executor
from retriever.rt.backend.dora.channel import DoraSubscriber, DoraPublisher
from retriever.rt.backend.dora.scheduler import DoraScheduler
from retriever.rt.backend.dora.serde import serialize_arrow, deserialize_arrow
from retriever.rt.backend.dora.telemetry import DoraTelemetryWriter
from retriever.error import FlowError, RTError, ErrCode

# Control system (optional)
try:
    from retriever.rt.control import Controllable, FlowState
    from retriever.rt.control.channel import ControlCommand, ControlResponse
    CONTROL_AVAILABLE = True
except ImportError:
    CONTROL_AVAILABLE = False

import logging
logger = logging.getLogger(__name__)

# A node that always has a next event looks this long for an answer that already waits.
LATE_ANSWER_WAIT_S = 1.0
# After work longer than LONG_WORK_S, an answer that waits needs up to ANSWER_DELIVERY_S to
# come out of dora on a loaded computer.
LONG_WORK_S = 0.01
ANSWER_DELIVERY_S = 0.1


class DoraExecutor(multiprocessing.Process, Executor):
    """
    Generator-driven executor for dora backend.

    Each executor runs one flow in isolation with its own:
    - Scheduler (determines when to execute)
    - Input channels (receives dora events)
    - Output channels (publishes via dora.Node)
    - Adapters (samples input data)
    """

    def __init__(
        self,
        node_id: str,
        clock: Clock,
        input_ports: Optional[List[str]] = None,
        output_ports: Optional[List[str]] = None,
        adapters: Optional[Dict[str, Adapter]] = None,
        flow: Optional[Flow] = None,
        flow_node: Optional[IRNode] = None,
        fan_in_map: Optional[Dict[str, str]] = None,
        buffer_engine: str = "python",
        log_params: Optional[Dict[str, Any]] = None,
        control_channel: Optional[Any] = None,
        control_command_queue: Optional[Any] = None,
        control_response_queue: Optional[Any] = None,
        control_log_queue: Optional[Any] = None,
    ):
        """
        Initialize DoraExecutor.

        Args:
            node_id: Unique node identifier
            clock: Clock for scheduling
            input_ports: List of logical input port names
            output_ports: List of output port names
            adapters: Dict mapping logical port names to Adapters
            flow: Optional pre-instantiated Flow (primarily for tests/compat)
            flow_node: Optional IR node spec for runtime-side instantiation
            fan_in_map: Dict mapping actual fan-in port names to logical port names
            log_params: Logging params (queue, config, log_dir)
            control_channel: Optional ControlChannel (deprecated, use queues instead)
            control_command_queue: Optional multiprocessing.Queue for commands
            control_response_queue: Optional multiprocessing.Queue for responses
            control_log_queue: Optional multiprocessing.Queue for flow log messages
        """
        super().__init__(name=node_id)
        self.node_id = node_id
        self.flow = flow
        self.flow_node = flow_node
        self.clock = clock
        self.input_ports = input_ports or []
        self.output_ports = output_ports or []
        self.adapters = adapters or {}
        self.fan_in_map = fan_in_map or {}
        self.buffer_engine = buffer_engine
        self.log_params = log_params

        # Store queue references (will create channel in run() after fork/spawn)
        self._control_command_queue = control_command_queue
        self._control_response_queue = control_response_queue
        self._control_log_queue = control_log_queue
        self._control_channel = control_channel  # May be set lazily in run() from queues

        self._is_controllable = False
        self._stop_flag = multiprocessing.Event()
        self._telemetry = DoraTelemetryWriter()

        # Process-local resources (created in run())
        self.node: Optional[Any] = None
        self.inputs: Dict[str, DoraSubscriber] = {}
        self.outputs: Dict[str, List[DoraPublisher]] = {}
        self.scheduler: Optional[DoraScheduler] = None

        # Generator state for async service calls
        self._gen: Optional[Generator] = None
        self._srv_uuid: Optional[str] = None
        self._catch_up = False
        self._held_by_pause = False
        self._srv_deadline: float = 0
        self._srv_late_since: Optional[float] = None
        self._srv_look_until: float = 0
        self._work_since: float = 0
        self._held_requests: List[Dict[str, Any]] = []

    @property
    def name(self) -> str:
        """Executor name/identifier."""
        return self.node_id

    def _ensure_runtime_flow_initialized(self) -> None:
        ensure_runtime_flow_initialized(self)

    def _handle_control_messages(self) -> bool:
        """Check for and handle control messages; return False if executor should stop."""
        if not CONTROL_AVAILABLE:
            return True
        return poll_control_command(
            self.node_id, self._control_channel, self._answer_control_command
        )

    def _answer_control_command(self, message) -> ControlResponse:
        """Handle a control command and report an error in the answer."""
        try:
            return self._handle_control_command(message)
        except Exception as e:
            return ControlResponse(
                request_id=message.request_id,
                node_id=self.node_id,
                success=False,
                error=str(e),
            )

    def _handle_control_command(self, message) -> ControlResponse:
        """Handle a specific control command."""
        from retriever.rt.control.channel import ControlCommand

        if message.command == ControlCommand.PAUSE:
            if self._is_controllable:
                self.flow.pause()
            return ControlResponse(
                request_id=message.request_id,
                node_id=self.node_id,
                success=True,
            )

        elif message.command == ControlCommand.RESUME:
            if self._is_controllable:
                self.flow.resume()
            return ControlResponse(
                request_id=message.request_id,
                node_id=self.node_id,
                success=True,
            )

        elif message.command == ControlCommand.RESET:
            # Ensure paused before reset
            if self._is_controllable:
                was_running = self.flow.control_state == FlowState.RUNNING
                if was_running:
                    self.flow.pause()

                # Clear inputs and adapters before resetting flow state
                self._clear_inputs()
                self._reset_adapters()

                self.flow.reset()

                if was_running:
                    self.flow.resume()
            else:
                # Non-controllable flow: still clear inputs/adapters, then reset
                self._clear_inputs()
                self._reset_adapters()

                if hasattr(self.flow, 'reset'):
                    self.flow.reset()

            return ControlResponse(
                request_id=message.request_id,
                node_id=self.node_id,
                success=True,
            )

        elif message.command == ControlCommand.STOP:
            return ControlResponse(
                request_id=message.request_id,
                node_id=self.node_id,
                success=True,
            )

        elif message.command == ControlCommand.GET_STATE:
            if self._is_controllable:
                status = self.flow.get_status(self.node_id)
                return ControlResponse(
                    request_id=message.request_id,
                    node_id=self.node_id,
                    success=True,
                    data=status.__dict__,
                )
            else:
                return ControlResponse(
                    request_id=message.request_id,
                    node_id=self.node_id,
                    success=False,
                    error="Flow is not controllable",
                )

        else:
            return ControlResponse(
                request_id=message.request_id,
                node_id=self.node_id,
                success=False,
                error=f"Unknown command: {message.command}",
            )

    @property
    def _controlled(self) -> Optional[Any]:
        """The flow if it is Controllable, else None."""
        return self.flow if self._is_controllable else None

    def _is_paused(self) -> bool:
        """Check the pause state without the wait of control_pre_step()."""
        # A flow can also pause itself in reset(), before its state is RUNNING.
        flow = self._controlled
        return flow is not None and (
            flow.control_state != FlowState.RUNNING or not flow._pause_event.is_set()
        )

    def _finish_step(self) -> None:
        """Count a step once its service calls have ended too."""
        if self._controlled is not None and self._gen is None:
            self._controlled.control_post_step()

    def _clear_inputs(self) -> None:
        """Drop input records, a waiting tick and a pending call from before a reset."""
        if self._gen is not None:
            gen, self._gen, self._srv_uuid, self._srv_late_since = self._gen, None, None, None
            gen.close()
        if self.scheduler is not None:
            self.scheduler.reset()
        for subscriber in self.inputs.values():
            subscriber.clear()
            subscriber.new_arrival()

    @staticmethod
    def _create_subscriber(
        port: str, adapter: Adapter, clock: Clock, buffer_engine: str = "python"
    ) -> DoraSubscriber:
        return DoraSubscriber(
            buffer_size=adapter.buffer_size,
            buffer_engine=buffer_engine,
            synchronized=is_synchronized(clock, port),
        )

    def _reset_adapters(self) -> None:
        """Reset all adapters to clear their internal state."""
        reset_adapters(self.node_id, self.adapters)

    def _resolve_node_viz_policy(self) -> Optional[IRVizPolicy]:
        return resolve_viz_policy(self.flow_node)

    def run(self) -> None:
        """
        Main process loop.

        Lifecycle:
        1. Configure logging for this worker
        2. Create dora.Node(node_id)
        3. Initialize flow runtime (flow.reset())
        4. Create subscribers, publishers, scheduler
        5. Main event loop:
           - Route tick events to scheduler
           - Route data inputs to subscribers
           - Route service requests to handler dispatch
           - Route service responses to resume generator
           - Execute flow when triggered, drive generator if yielded
        6. Finalize flow (flow.finalize())
        7. Shutdown OTel
        """
        configure_worker_logging(self.node_id, self.flow, self.flow_node, self.log_params)

        if CONTROL_AVAILABLE:
            self._control_channel = setup_worker_control_channel(
                self.node_id,
                self._control_channel,
                self._control_command_queue,
                self._control_response_queue,
                self._control_log_queue,
            )

        logger.info(f"[{self.node_id}] Starting DoraExecutor")
        self._telemetry.emit(
            event="Dora.ExecutorState",
            node_id=self.node_id,
            payload={"state": "starting"},
        )

        # Initialize Rerun if configured (automatic connection)
        self._init_rerun()

        try:
            # Instantiate flow in runtime context and run lazy/init lifecycle.
            self._ensure_runtime_flow_initialized()
            if self._controlled is not None:
                self._controlled.control_init()
            logger.info(f"[{self.node_id}] Flow initialized")

            # Create dora node
            self.node = dora.Node(self.node_id)
            logger.info(f"[{self.node_id}] Created dora.Node")

            # Create input subscribers
            self.inputs = {
                port: self._create_subscriber(
                    port, self.adapters[port], self.clock, self.buffer_engine
                )
                for port in self.input_ports
            }

            # Create output publishers
            resolved_viz_policy = self._resolve_node_viz_policy()
            self.outputs = {
                port: [
                    DoraPublisher(
                        self._send_output,
                        port,
                        rerun_path=build_rerun_path(self.node_id, port, resolved_viz_policy),
                        rerun_policy=resolved_viz_policy,
                    )
                ]
                for port in self.output_ports
            }

            # Create scheduler
            self.scheduler = DoraScheduler(self.clock)
            self.scheduler.reset()

            # Main event loop
            logger.info(f"[{self.node_id}] Entering event loop")

            while not self._stop_flag.is_set():
                # Check for control messages (non-blocking)
                if not self._handle_control_messages():
                    logger.info(f"[{self.node_id}] Stopping due to control command")
                    break
                if self._held_by_pause and not self._is_paused():
                    # Inputs that arrived during the pause can start steps now.
                    self._held_by_pause, self._catch_up = False, True
                if self._catch_up:
                    # One step for each pass, so that a stop or a pause is seen in time.
                    # A tick from before keeps waiting: a step now would leave the Rate grid.
                    self._catch_up = self._start_if_due(use_tick=False)
                    continue

                event = self._next_event()
                self._work_since = time.time()

                if event is None:
                    self._check_service_timeout(idle=True)
                    continue

                if event["type"] == "ERROR":
                    # Ignore timeout errors from dora
                    error_msg = event.get("error", "")
                    if "timed out" in error_msg:
                        self._check_service_timeout(idle=True)
                        continue

                    logger.error(f"[{self.flow.name}] DoraExecutor error: {event}")
                    break
                
                self._dispatch_event(event)
                self._check_service_timeout(idle=False)

        except KeyboardInterrupt:
            logger.info(f"[{self.node_id}] Interrupted by user")
            self._telemetry.emit(
                event="Dora.ExecutorState",
                node_id=self.node_id,
                payload={"state": "interrupted"},
            )

        except Exception as e:
            logger.error(
                f"[{self.node_id}] Fatal error in executor: {e}",
                exc_info=True
            )
            self._telemetry.emit(
                event="Dora.ExecutorState",
                node_id=self.node_id,
                payload={"state": "failed", "error": str(e)},
            )
            if self._controlled is not None:
                self._controlled.control_error(e)

        finally:
            if self._gen:
                self._gen.close()
            if self._controlled is not None:
                self._controlled.control_finalize()
            if self.flow is not None:
                self.flow.finalize()
            logger.info(f"[{self.node_id}] DoraExecutor terminated")
            self._telemetry.emit(
                event="Dora.ExecutorState",
                node_id=self.node_id,
                payload={"state": "stopped"},
            )
            # Flush OTel before exit only if it was enabled/configured for this worker.
            shutdown_worker_otel(self.log_params)

    def _next_event(self) -> Optional[Dict[str, Any]]:
        """Get next event from dora node."""
        if self._held_requests and self._srv_late_since is None:
            return self._held_requests.pop(0)
        timeout = 1.0
        if self._srv_uuid:
            timeout = min(timeout, max(0.001, self._srv_deadline - time.time()))
        return self.node.next(timeout=timeout)

    def _dispatch_event(self, event: Dict[str, Any]) -> None:
        """Route event to appropriate handler."""
        event_type = event.get('type')
        input_name = event.get('id', event.get('name'))
        metadata = event.get("metadata") if isinstance(event.get("metadata"), dict) else {}

        if event_type == "INPUT" and input_name is not None:
            self._telemetry.emit(
                event="Dora.Input",
                node_id=self.node_id,
                payload={
                    "event_type": str(event_type),
                    "input": str(input_name),
                    "value_type": type(event.get("value")).__name__,
                    "metadata_keys": sorted([str(k) for k in metadata.keys()])[:16],
                    "service_id": metadata.get("_srv_id"),
                    "service_uuid": metadata.get("_srv_uuid"),
                },
            )

        if event_type == 'STOP':
            logger.info(f"[{self.node_id}] Received STOP signal")
            self._stop_flag.set()
            return

        if event_type != 'INPUT':
            logger.debug(f"[{self.node_id}] Skipped non-INPUT signal")
            return

        if input_name is None:
            logger.warning(f"[{self.node_id}] Event missing 'id'/'name': {event.keys()}")
            return

        # Route service responses to resume generator
        if input_name.startswith('_response_in/'):
            self._handle_service_response(event)
            return

        # Route service requests to handler
        if input_name.startswith('_request_in/'):
            if self._srv_late_since is None:
                self._handle_service_request(event)
            else:  # A handler can be slow. First look for the late answer.
                self._held_requests.append(event)
            return

        # Route tick events to scheduler
        if input_name == 'tick':
            if self._is_paused():
                return
            self.scheduler.push_tick_event(event)
            target_port = None

        # Route fan-in inputs to logical port subscriber
        elif input_name in self.fan_in_map:
            target_port = self.fan_in_map[input_name]
            try:
                self.inputs[target_port].add_event(event)
            except Exception as e:
                logger.error(
                    f"[{self.node_id}] Failed to add fan-in event to '{target_port}': {e}",
                    exc_info=True
                )
                return

        # Route regular inputs to subscribers
        elif input_name in self.inputs:
            target_port = input_name
            try:
                self.inputs[input_name].add_event(event)
            except Exception as e:
                logger.error(
                    f"[{self.node_id}] Failed to add event to subscriber '{input_name}': {e}",
                    exc_info=True
                )
                return

        else:
            logger.warning(f"[{self.node_id}] Unknown input port: {input_name}")
            return

        self._start_if_due()

    def _start_if_due(self, use_tick: bool = True) -> bool:
        """Run the flow if its clock asks for it and it is not paused. Tell if it ran."""
        if self._gen is not None:  # Skip when waiting for service response
            return False
        if self._is_paused():
            self._held_by_pause = True
            return False
        result = self.scheduler.next(self.inputs, use_tick)
        if result.should_execute:
            if self._controlled is not None:
                self._controlled.control_pre_step()
            self._start_flow(result.fields_to_sample, now=result.now)
            self._finish_step()
        return result.should_execute

    def _start_flow(self, fields_to_sample: Optional[List[str]], *, now: Optional[float]) -> None:
        """Start flow execution, handle generator or direct return."""
        IOStep(
            self.inputs,
            fields_to_sample,
            output_types=self.flow.output_types,
            now=now,
        ) \
            .sample(self.flow.input_types, self.adapters, now=now) \
            .transform(self.flow.step) \
            .fold(on=self._start_generator) \
            .publish(self.outputs)

    def _start_generator(self, gen: Generator) -> None:
        """Start driving a generator from fold."""
        self._gen = gen
        self._drive_generator(None)

    def _drive_generator(self, value: Any) -> None:
        """Send value to generator, handle ServiceCall yield or StopIteration."""
        if self._gen is not None:
            self._advance_generator(self._gen.send, value)

    def _throw_to_generator(self, exc: Exception) -> None:
        """Throw exception into generator. It can catch it and make another call."""
        if self._gen is not None:
            self._advance_generator(self._gen.throw, exc)

    def _advance_generator(self, resume: Callable[[Any], Any], argument: Any) -> None:
        """Run the generator to its next service call or to its end."""
        self._srv_uuid = self._srv_late_since = None
        try:
            yielded = resume(argument)

            if isinstance(yielded, ServiceCall):
                self._send_service_request(yielded)
            else:
                raise RTError(ErrCode.RT_INVALID_YIELD, f"got {type(yielded).__name__}")

        except StopIteration as e:
            IOStep(
                instance=e.value,
                output_types=self.flow.output_types,
                now=time.time(),
            ).publish(self.outputs)
            self._gen = None
            self._srv_uuid = None
            self._catch_up = True  # An input that came during the call can start a step.

        except Exception as e:
            logger.error(f"[{self.node_id}] Error in flow execution: {e}", exc_info=True)
            self._gen = None
            self._srv_uuid = None
            self._catch_up = True  # An input that came during the call can start a step.

    def _send_service_request(self, call: ServiceCall) -> None:
        """Send service request, set up response tracking."""
        self._srv_uuid = str(uuid.uuid4())
        arrow, meta = serialize_arrow(call.request)
        meta['_srv_uuid'] = self._srv_uuid
        meta['_srv_id'] = call.service_method.descriptor.service_id

        self.node.send_output("_request_out", arrow, metadata=meta)
        # A large request takes long to send. That time is not part of the wait.
        self._work_since = time.time()
        self._srv_deadline = self._work_since + call.timeout
        logger.debug(f"[{self.node_id}] Sent service request: {meta['_srv_id']}")

    def _handle_service_response(self, event: Dict[str, Any]) -> None:
        """Handle service response, resume generator."""
        meta = event.get("metadata", {})
        srv_uuid = meta.get('_srv_uuid')

        if srv_uuid != self._srv_uuid:
            return

        if '_srv_error' in meta:
            self._throw_to_generator(FlowError(ErrCode.FLOW_SERVICE_ERROR, meta['_srv_error']))
        else:
            response = deserialize_arrow(event.get("value"), meta)
            self._drive_generator(response)
        self._finish_step()

    def _handle_service_request(self, event: Dict[str, Any]) -> None:
        """Dispatch service request to handler method."""
        meta = event.get("metadata", {})
        srv_uuid = meta.get('_srv_uuid')
        srv_id = meta.get('_srv_id')

        try:
            request = deserialize_arrow(event.get("value"), meta)

            _, method_name = parse_service_id(srv_id)
            handler = getattr(self.flow, method_name, None)
            if not handler:
                raise FlowError(ErrCode.FLOW_SERVICE_NOT_FOUND, f"Handler not found: {method_name}")

            response = handler(request)
            arrow, resp_meta = serialize_arrow(response)
            resp_meta['_srv_uuid'] = srv_uuid
            resp_meta['_srv_id'] = srv_id
            self.node.send_output("_response_out", arrow, metadata=resp_meta)

        except Exception as e:
            logger.error(f"[{self.node_id}] Handler {srv_id} error: {e}")
            arrow, resp_meta = serialize_arrow(None)
            resp_meta['_srv_uuid'] = srv_uuid
            resp_meta['_srv_id'] = srv_id
            resp_meta['_srv_error'] = str(e)
            self.node.send_output("_response_out", arrow, metadata=resp_meta)

    def _check_service_timeout(self, idle: bool) -> None:
        """Raise the timeout of a pending call in the flow.

        The answer can already wait behind other events, for example after a long service
        handler. So the node first reads what waits, but not longer than LATE_ANSWER_WAIT_S.
        It does not know when an answer arrived, so one sent in that time counts too.
        """
        now = time.time()
        if not idle and now - self._work_since > LONG_WORK_S:
            self._srv_look_until = now + ANSWER_DELIVERY_S
        if not self._srv_uuid or now <= self._srv_deadline:
            return
        if self._srv_late_since is None:
            self._srv_late_since = now
        waited = idle and now > self._srv_look_until
        if waited or now - self._srv_late_since > LATE_ANSWER_WAIT_S:
            self._throw_to_generator(FlowError(ErrCode.FLOW_SERVICE_TIMEOUT, "Service timeout"))
            self._finish_step()

    def _send_output(self, port: str, arrow: Any, metadata: Dict[str, Any]) -> None:
        """Send output via dora node."""
        md = metadata if isinstance(metadata, dict) else {}
        self._telemetry.emit(
            event="Dora.Output",
            node_id=self.node_id,
            payload={
                "port": str(port),
                "value_type": type(arrow).__name__,
                "metadata_keys": sorted([str(k) for k in md.keys()])[:16],
                "service_id": md.get("_srv_id"),
                "service_uuid": md.get("_srv_uuid"),
            },
        )
        self.node.send_output(port, arrow, metadata=metadata)

    def stop(self) -> None:
        """Signal executor to stop gracefully."""
        self._stop_flag.set()

    # join() method inherited from multiprocessing.Process
    # is_alive() method inherited from multiprocessing.Process

    def _init_rerun(self) -> None:
        """Initialize Rerun if environment variable is set."""
        import os
        connect_addr = os.environ.get("RERUN_CONNECT_ADDR")
        app_id = os.environ.get("RERUN_APP_ID", "retriever_worker")
        
        if connect_addr:
            try:
                import rerun as rr
                from retriever.lib.rerun import _normalize_rerun_url
                rr.init(app_id)
                if hasattr(rr, "connect"):
                    rr.connect(connect_addr)
                elif hasattr(rr, "connect_grpc"):
                    try:
                        rr.connect_grpc(_normalize_rerun_url(connect_addr))
                    except Exception:
                        rr.connect_grpc()
                else:
                    raise AttributeError("rerun has no connect or connect_grpc")
                logger.info(f"[{self.node_id}] Connected to shared Rerun at {connect_addr} (App: {app_id})")
            except ImportError:
                logger.warning(f"[{self.node_id}] Rerun invalid: module 'rerun' not found")
            except Exception as e:
                logger.warning(f"[{self.node_id}] Failed to connect to Rerun at {connect_addr}: {e}")
