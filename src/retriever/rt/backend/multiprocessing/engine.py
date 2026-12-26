"""
MPEngine - Multiprocessing-based execution engine.

Orchestrates pipeline execution using Python's multiprocessing module.
"""

import threading
import time
from typing import Dict, List, Any, Optional

from retriever.ir.core import IR, IRNode, IRVizPolicy
from retriever.rt.backend._shared import (
    build_rerun_path,
    extract_control_queues,
    get_worker_log_params,
    is_synchronized,
    resolve_viz_policy,
    stop_executors,
    wait_for_executors,
)
from retriever.rt.backend.interface import ExecutionEngine
from retriever.rt.backend.multiprocessing.channel import MPChannel
from retriever.rt.backend.multiprocessing.executor import MPExecutor
from retriever.rt.backend.multiprocessing.mp_context import MP_CTX

import logging
logger = logging.getLogger(__name__)


class MPEngine(ExecutionEngine):
    """
    Multiprocessing-based execution engine.

    Creates MPChannel for each edge and MPExecutor for each node.

    Lifecycle:
    1. build(): Create channels and executors from IR
    2. start(): Start all executors
    3. wait(): Wait for execution (with optional timeout)
    4. stop(): Graceful shutdown
    """

    def __init__(self, ir: IR, config: Dict[str, Any] = None):
        """
        Initialize engine from IR.

        Args:
            ir: Validated IR
            config: Backend-specific configuration
        """
        self.ir = ir
        self.config = config or {}
        self.executors: List[MPExecutor] = []
        self.channels: Dict[str, MPChannel] = {}
        self._running = False
        self._start_failed = False

    def build(self):
        """
        Build runtime from IR.

        Creates MPChannel for each edge and MPExecutor for each node. A running engine
        keeps the ones it has, for example in a with block after run(blocking=False).
        """
        if self._running:
            return
        logger.info(f"Building multiprocessing runtime for '{self.ir.metadata.name}'")

        # Step 1: Create channels for each edge
        self._create_channels()

        # Step 2: Create executors for each node
        self._create_executors()

        logger.info(
            f"Runtime built: "
            f"{len(self.executors)} executors, "
            f"{len(self.channels)} channels"
        )

    def _create_channels(self):
        """Create MPChannel for each edge."""
        buffer_engine = self.config.get("buffer_engine", "python")
        clocks = {node.id: IRNode.instantiate_clock(node.config) for node in self.ir.nodes}
        for edge in self.ir.edges:
            queue = MP_CTX.Queue(maxsize=edge.qsize)
            adapter = edge.instantiate_adapter()
            self.channels[edge.id] = MPChannel(
                queue,
                adapter.buffer_size,
                buffer_engine=buffer_engine,
                on_full=edge.on_full,
                synchronized=is_synchronized(
                    clocks.get(edge.destination.node), IR.get_logical_port(edge.destination.port)
                ),
            )
            logger.debug(f"Created channel {edge.id} "
                         f"(queue_size={edge.qsize}, buffer_size={adapter.buffer_size})")

    def _create_executors(self):
        """Create MPExecutor for each node."""
        for node in self.ir.nodes:
            resolved_viz_policy = self._resolve_node_viz_policy(node)
            # Load clock from config
            clock = IRNode.instantiate_clock(node.config)

            # Build input channels mapping
            inputs = {}
            adapters = {}

            for edge in self.ir.edges:
                if edge.destination.node == node.id:
                    actual_port = edge.destination.port
                    logical_port = IR.get_logical_port(actual_port)

                    if IR.is_fan_in_port(actual_port):
                        # Fan-in: one channel with multiple queues
                        if logical_port in inputs:
                            inputs[logical_port].add_queue(self.channels[edge.id].queue)
                        else:
                            inputs[logical_port] = self.channels[edge.id]
                    else:
                        inputs[logical_port] = self.channels[edge.id]

                    # Load adapter once per logical port (fan-in edges have same adapter)
                    if logical_port not in adapters:
                        adapter = edge.instantiate_adapter()
                        adapters[logical_port] = adapter

            # Build output channels mapping
            outputs = {}

            for edge in self.ir.edges:
                if edge.source.node == node.id:
                    port_name = edge.source.port
                    channel = self.channels[edge.id]

                    # Support broadcasting
                    if port_name not in outputs:
                        outputs[port_name] = []
                        channel.rerun_path = build_rerun_path(
                            node.id, port_name, resolved_viz_policy
                        )
                        channel.rerun_policy = resolved_viz_policy
                    else:
                        channel.rerun_path = None
                        channel.rerun_policy = None
                    outputs[port_name].append(channel)

            # Create executor with logging params
            log_params = get_worker_log_params()

            # Extract control queue references (not the channel object itself)
            # Queues must be inherited, not pickled
            control_cmd_queue, control_resp_queue, control_log_queue = extract_control_queues(
                self.config, node.id
            )

            executor = MPExecutor(
                node_id=node.id,
                flow_node=node,
                clock=clock,
                inputs=inputs,
                outputs=outputs,
                adapters=adapters,
                log_params=log_params,
                control_command_queue=control_cmd_queue,
                control_response_queue=control_resp_queue,
                control_log_queue=control_log_queue,
            )

            self.executors.append(executor)
            logger.debug(f"Created executor for {node.id}")

    def _resolve_node_viz_policy(self, node: IRNode) -> Optional[IRVizPolicy]:
        return resolve_viz_policy(node)

    def start(self):
        """Start all executors."""
        if self._start_failed:
            self.stop()  # The cleanup after the last start was interrupted.
        if self._running:
            logger.warning("Engine already running")
            return

        logger.info("Starting all executors")
        try:
            for executor in self.executors:
                executor.start()
                logger.info(f"Started executor: {executor.name} (PID: {executor.pid})")
        except BaseException:
            # The caller gets no engine back, so nobody else can stop the workers.
            logger.error("Start failed, stopping what already runs")
            self._running = self._start_failed = True  # An interrupted cleanup can be finished.
            try:
                self.stop()
            except Exception:
                logger.exception("Cleanup after the failed start failed too")
            raise

        self._running = True

    def stop(self):
        """Stop all executors gracefully."""
        if not self._running:
            return

        logger.info("Stopping all executors")
        done = threading.Event()
        # One daemon for each queue, because a read never ends if a worker died in the middle
        # of a write.
        readers = [
            threading.Thread(target=self._discard_unread, args=(channel.queue, done), daemon=True)
            for channel in self.channels.values()
        ]

        def discard_unread():
            try:
                for reader in readers:
                    reader.start()
            except RuntimeError as e:  # The system gives no more threads.
                logger.warning(f"A worker with unread output can take long to stop: {e}")

        try:
            stop_executors(self.executors, after_signal=discard_unread)
        finally:
            done.set()
        self._running = self._start_failed = False
        logger.info("All executors stopped")

    @staticmethod
    def _discard_unread(queue: Any, done: threading.Event) -> None:
        """Read what the stopped consumers left: a worker cannot exit with a full pipe.

        This is get_nowait() without unpickling, which could run user code in this process.
        The queue has no public call for that, so this uses its private members.
        """
        while not done.wait(0.01):
            while not done.is_set() and queue._rlock.acquire(False):
                try:
                    if not queue._poll():
                        break
                    queue._recv_bytes()
                    queue._sem.release()
                finally:
                    queue._rlock.release()

    def wait(self, timeout: Optional[float] = None) -> None:
        """
        Wait while executors are running.

        Blocks until all executors finish or timeout is reached.

        Args:
            timeout: Optional timeout in seconds
        """
        wait_for_executors(self.executors, self._running, timeout=timeout, sleep_fn=time.sleep)

    def is_alive(self) -> bool:
        """Check if any executor is still alive."""
        return any(e.is_alive() for e in self.executors)
