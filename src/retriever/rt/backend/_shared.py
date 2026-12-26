"""Shared runtime backend helpers for multiprocessing and dora backends."""

import logging
import math
import sys
import time
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

from retriever.config import get_global_config
from retriever.flow.adapter import Adapter
from retriever.flow.base import Flow
from retriever.flow.clock import Synchronized
from retriever.ir.core import IRNode, IRVizPolicy
from retriever.rt.backend.interface import ScheduleResult, Subscriber
from retriever.rt.buffer_engine import SYNCHRONIZED_HISTORY
from retriever.rt.lifecycle import initialize_flow_runtime, instantiate_flow_from_node
from retriever.rt.logging.handlers.otel import shutdown_otel
from retriever.rt.logging.manager import LogManager
from retriever.rt.logging.worker import configure_worker

logger = logging.getLogger(__name__)


def check_arrival(inputs: Dict[str, Subscriber], fields: Iterable[str]) -> ScheduleResult:
    """Return an execution ScheduleResult if any watched field has a new arrival."""
    for field in fields:
        if field in inputs and inputs[field].new_arrival():
            return ScheduleResult(
                should_execute=True,
                fields_to_sample=[field],
                now=time.time(),
            )
    return ScheduleResult(should_execute=False)


def is_synchronized(clock: Any, port: str) -> bool:
    """Tell if a Synchronized clock waits for this port."""
    return isinstance(clock, Synchronized) and port in clock.fields


def _report_no_match(
    inputs: Dict[str, Subscriber], fields: List[str], last_ts: Optional[float]
) -> None:
    """Warn once if every field has a full history and no timestamp is shared.

    One fast field can fill its history between two matches. That is normal.
    """
    first = inputs[fields[0]]
    if getattr(first, "no_match_reported", False):
        return
    for field in fields:
        waiting = sum(last_ts is None or ts > last_ts for ts, _ in inputs[field].get_all())
        if waiting < SYNCHRONIZED_HISTORY:
            return
    first.no_match_reported = True  # type: ignore[attr-defined]
    logger.warning(
        "The synchronized inputs %s have no shared timestamp in their last %d records, "
        "so the node does not run. Check that they carry the same timestamps.",
        ", ".join(map(repr, fields)), SYNCHRONIZED_HISTORY,
    )


def check_synchronized(
    inputs: Dict[str, Subscriber],
    fields: List[str],
    last_ts: Optional[float],
) -> Tuple[ScheduleResult, Optional[float]]:
    """
    Select the next finite timestamp present across all synchronized fields.

    The smallest `buffer_size` of these fields bounds the matches that wait.
    With Latest() a slow node goes to the newest match and skips the others.
    """
    candidates = None
    for field in fields:
        if field not in inputs:
            return ScheduleResult(should_execute=False), last_ts
        buffer = inputs[field].get_all()
        if not buffer:
            return ScheduleResult(should_execute=False), last_ts
        timestamps = {ts for ts, _ in buffer}
        candidates = timestamps if candidates is None else (candidates & timestamps)

    matches = sorted(
        ts for ts in candidates or () if math.isfinite(ts) and (last_ts is None or ts > last_ts)
    )
    if not matches:
        _report_no_match(inputs, fields, last_ts)
        return ScheduleResult(should_execute=False), last_ts

    waiting = min(getattr(inputs[field], "buffer_size", len(matches)) for field in fields)
    ts = matches[-waiting:][0]
    return ScheduleResult(should_execute=True, fields_to_sample=fields, now=ts), ts


def resolve_viz_policy(node: Optional[IRNode]) -> Optional[IRVizPolicy]:
    """Resolve effective visualization policy from node config or global default_viz."""
    if node is not None and node.viz_policy is not None:
        return node.viz_policy
    default_viz = get_global_config().get("default_viz")
    if default_viz is None:
        return None
    return IRVizPolicy(
        enabled=True,
        hz=default_viz.hz,
        fields=list(default_viz.fields) if default_viz.fields is not None else None,
        path=default_viz.path,
    )


def build_rerun_path(node_id: str, port_name: str, policy: Optional[IRVizPolicy]) -> str:
    """Build Rerun entity path for an output port."""
    root = policy.path if policy is not None and policy.path else f"flows/{node_id}/output"
    return f"{root}/{port_name}"


class RerunThrottle:
    """Rate-limits Rerun visualization logging per channel according to IRVizPolicy."""

    def __init__(self) -> None:
        self._last_log_time: Optional[float] = None

    def should_log(self, policy: Optional[IRVizPolicy], timestamp: float) -> bool:
        """Return True if a value at timestamp should be logged under policy."""
        if policy is None:
            return True
        if not policy.enabled:
            return False
        if policy.hz is None:
            return True
        if self._last_log_time is not None and (timestamp - self._last_log_time) < (1.0 / policy.hz):
            return False
        self._last_log_time = timestamp
        return True

    def maybe_log(
        self,
        path: Optional[str],
        policy: Optional[IRVizPolicy],
        value: Any,
        timestamp: float,
        log_fn: Callable[..., Any],
    ) -> None:
        """Log value to Rerun via log_fn when path is set and throttle allows."""
        if path and self.should_log(policy, timestamp):
            fields = policy.fields if policy is not None else None
            log_fn(path, value, time_seconds=timestamp, fields=fields)


def ensure_runtime_flow_initialized(executor: Any) -> None:
    """Instantiate flow on executor if needed, detect Controllable, and initialize runtime."""
    if executor.flow is None:
        if executor.flow_node is None:
            raise RuntimeError(
                f"[{executor.node_id}] No flow instance or flow node spec was provided"
            )
        executor.flow = instantiate_flow_from_node(executor.flow_node)

    try:
        from retriever.rt.control.controllable import Controllable

        executor._is_controllable = isinstance(executor.flow, Controllable)
    except ImportError:
        executor._is_controllable = False

    initialize_flow_runtime(executor.flow)


def configure_worker_logging(
    node_id: str,
    flow: Optional[Flow],
    flow_node: Optional[IRNode],
    log_params: Optional[Dict[str, Any]],
) -> None:
    """Configure per-worker logging when log_params are provided."""
    if not log_params:
        return
    flow_type_name = (
        type(flow).__name__
        if flow is not None
        else (flow_node.type if flow_node is not None else "UnknownFlow")
    )
    configure_worker(
        node_id,
        flow_type_name,
        log_params["queue"],
        log_params["config"],
        log_params["log_dir"],
    )


def shutdown_worker_otel(log_params: Optional[Dict[str, Any]]) -> None:
    """Flush OTel before worker exit if enabled in log_params."""
    if log_params and getattr(log_params.get("config"), "otel_enabled", False):
        shutdown_otel()


def setup_worker_control_channel(
    node_id: str,
    control_channel: Optional[Any],
    cmd_queue: Optional[Any],
    resp_queue: Optional[Any],
    log_queue: Optional[Any],
) -> Optional[Any]:
    """Create child-side MPControlChannel from queues and attach stdout/stderr capture."""
    if control_channel is None and cmd_queue is not None and resp_queue is not None:
        try:
            from retriever.rt.control.channel import MPControlChannel

            control_channel = MPControlChannel(cmd_queue, resp_queue, log_queue)
        except ImportError:
            return None

    if control_channel is not None:
        try:
            from retriever.rt.control.output_capture import FlowOutputCapture

            sys.stdout = FlowOutputCapture(node_id, control_channel, "stdout")
            sys.stderr = FlowOutputCapture(node_id, control_channel, "stderr")
        except ImportError:
            pass
        except Exception as e:
            logger.warning(f"[{node_id}] Failed to enable output capture: {e}")

    return control_channel


def poll_control_command(
    node_id: str,
    control_channel: Optional[Any],
    handle_fn: Callable[[Any], Any],
) -> bool:
    """Poll one control command non-blockingly; return False if STOP was received."""
    if not control_channel:
        return True
    try:
        from retriever.rt.control.channel import ControlCommand
    except ImportError:
        return True
    message = control_channel.receive_command(timeout=0)
    if message is None:
        return True
    if message.target is not None and message.target != node_id:
        return True
    response = handle_fn(message)
    control_channel.send_response(response)
    return message.command != ControlCommand.STOP


def reset_adapters(node_id: str, adapters: Dict[str, Adapter]) -> None:
    """Reset all adapters to clear internal state."""
    for port_name, adapter in adapters.items():
        if hasattr(adapter, "reset"):
            adapter.reset()
            logger.debug(f"[{node_id}] Reset adapter for '{port_name}'")


def get_worker_log_params() -> Optional[Dict[str, Any]]:
    """Return LogManager queue/config/dir dict if LogManager is initialized."""
    if not LogManager.is_initialized():
        return None
    log_manager = LogManager()
    return {
        "queue": log_manager.get_queue(),
        "config": log_manager.get_config(),
        "log_dir": log_manager.get_log_dir(),
    }


def extract_control_queues(
    config: Dict[str, Any],
    node_id: str,
) -> Tuple[Optional[Any], Optional[Any], Optional[Any]]:
    """Extract (command_queue, response_queue, log_queue) from engine config."""
    if "control_channel" not in config:
        return None, None, None
    ctrl_chan = config["control_channel"]
    if hasattr(ctrl_chan, "register_node"):
        ctrl_chan.register_node(node_id)
        return (
            ctrl_chan.get_node_command_queue(node_id),
            ctrl_chan.response_queue,
            getattr(ctrl_chan, "log_queue", None),
        )
    if hasattr(ctrl_chan, "command_queue") and hasattr(ctrl_chan, "response_queue"):
        return (
            ctrl_chan.command_queue,
            ctrl_chan.response_queue,
            getattr(ctrl_chan, "log_queue", None),
        )
    return None, None, None


def stop_executors(
    executors: Iterable[Any],
    timeout: float = 5.0,
    after_signal: Callable[[], None] = lambda: None,
) -> None:
    """Signal, join, and force-terminate any surviving worker executors."""
    # A process that never started has no pid, and join() refuses it.
    exec_list = [e for e in executors if getattr(e, "pid", 0) is not None]
    for executor in exec_list:
        if executor.is_alive():
            executor.stop()
    after_signal()
    for executor in exec_list:
        executor.join(timeout=timeout)
        if executor.is_alive():
            logger.warning(f"Force terminating executor: {executor.name}")
            executor.terminate()
            executor.join()


def wait_for_executors(
    executors: Iterable[Any],
    running: bool,
    timeout: Optional[float] = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> None:
    """Block until all executors finish or timeout is reached."""
    if not running:
        logger.warning("Engine not running")
        return
    logger.info("Waiting for execution")
    exec_list = list(executors)
    start_time = time.time()
    while any(e.is_alive() for e in exec_list):
        if timeout and (time.time() - start_time) >= timeout:
            logger.warning("Wait timeout reached")
            return
        sleep_fn(0.1)
