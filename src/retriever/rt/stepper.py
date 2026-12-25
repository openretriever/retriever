"""
In-process pipeline stepper for single-step debugging.

`Pipeline.run(...)` executes a validated pipeline on a backend (multiprocessing/dora).
For interactive debugging, it's often useful to execute a pipeline *in-process* and
advance it one discrete step at a time. This module provides that capability.

The stepper intentionally models the same per-execution semantics as the backends:
  sample → step → publish

It is **not** a production backend; it is a lightweight debugging tool.
"""

from __future__ import annotations

import heapq
import math
import time
import types
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, FrozenSet, Generic, Iterator, List, Mapping, Optional, Sequence, Type, TypeVar

from retriever.error import FlowError, RTError, ErrCode
from retriever.recording import TimedBufferRecordingSink, load_timed_buffer, save_timed_buffer
from retriever.flow.adapter import Adapter, Hold, Latest, Prev, tick_key
from retriever.flow.types import TimedBuffer
from retriever.flow.base import Flow
from retriever.flow.clock import Clock, Hybrid, Rate, Trigger
from retriever.flow.builder import PipelineBuilder
from retriever.flow.temporal import TemporalFlow
from retriever.ir.clock_algebra import _is_tick, _last_tick
from retriever.ir.core import IR, IREdge
from retriever.rt.buffer_engine import PythonBufferEngine, visible_for
from retriever.rt.step import IOStep, IOView
from retriever.rt.lifecycle import initialize_flow_runtime

T = TypeVar("T")
_CURRENT_STEP_TIME: ContextVar[Optional[float]] = ContextVar(
    "retriever_current_step_time",
    default=None,
)


_CURRENT_LOGICAL_CLOCK: ContextVar[bool | None] = ContextVar(
    "retriever_current_logical_clock", default=None,
)


_CURRENT_HONOR_RATES: ContextVar[bool] = ContextVar(
    "retriever_current_honor_rates", default=False,
)


def _clock_schedule(clock: Clock) -> tuple[float | None, Sequence[str]]:
    """Return the current periodic rate and trigger fields used by the stepper."""
    if isinstance(clock, Rate):
        return clock.hz, ()
    if isinstance(clock, Trigger):
        return None, clock.fields
    if isinstance(clock, Hybrid):
        return clock.hz, clock.trigger_fields
    raise FlowError(ErrCode.FLOW_CLOCK_INVALID, f"Unknown clock type: {type(clock).__name__}")


def _leaf_clocks(ctx: PipelineBuilder) -> Iterator[Clock]:
    for handle in ctx.get_handles():
        if PipelineBuilder._is_composite_flow_wrapper(handle.flow):
            yield from _leaf_clocks(handle.flow._pipeline_flow_context)
        else:
            yield handle.clock


def _periodic_tick_due(hz: float, previous: float | None, now: float) -> bool:
    """Compare whole tick numbers of the phase-zero grid, as the covering clock does."""
    if previous is None:
        return _is_tick(hz, now)
    return _last_tick(hz, now) > _last_tick(hz, previous)


def current_step_time() -> Optional[float]:
    """Return the logical time of the active in-process step, if any."""
    return _CURRENT_STEP_TIME.get()


def _current_logical_step_time() -> float | None:
    """Return the active step time when its outermost caller supplied a clock."""
    return current_step_time() if _CURRENT_LOGICAL_CLOCK.get() else None


def _step_uses_logical_time(now: float | None, dt: float | None) -> bool:
    logical = _CURRENT_LOGICAL_CLOCK.get()
    return (now is not None or dt is not None) if logical is None else logical


@dataclass(frozen=True)
class _WrapperInput:
    adapter: Adapter | None
    arrived: bool
    # Present only when the selected Latest sample is a new delivery.
    latest_timestamp: float | None


_CURRENT_WRAPPER_INPUTS: ContextVar[
    tuple[object, str, dict[str, _WrapperInput], dict[str, "StepResult"]] | None
] = ContextVar(
    "retriever_current_wrapper_inputs",
    default=None,
)


def current_wrapper_inputs(flow: object) -> tuple[str, dict[str, _WrapperInput]] | None:
    """Return the wrapper node ID and sampling metadata for its bound inputs."""
    context = _CURRENT_WRAPPER_INPUTS.get()
    return (context[1], context[2]) if context is not None and context[0] is flow else None


def _record_wrapper_step(flow: object, result: StepResult) -> None:
    context = _CURRENT_WRAPPER_INPUTS.get()
    if context is not None and context[0] is flow:
        context[3][context[1]] = result


class InMemoryChannel:
    """
    In-process timestamped channel.

    Implements the minimal Publisher/Subscriber protocol used by `IOStep` and
    schedulers: `put_one`, `get_all`, `new_arrival`, `empty`, `clear`.

    Backed by the same `PythonBufferEngine` the backend channels use, so
    buffering semantics — timestamp-sorted history, arrival-order ties,
    oldest-timestamp eviction — are identical on the in-process path, including
    for `inject_input()` calls with out-of-order custom timestamps.
    """

    def __init__(self, buffer_size: int):
        self._engine: PythonBufferEngine[Any] = PythonBufferEngine(buffer_size=buffer_size)
        self._arrival_flag = False
        # Track the actual buffered tuples so equal timestamps retain their
        # independent arrival state.
        self._pending_stamps: dict[int, float] = {}
        self._discarded_arrival: float | None = None
        self._injections: set[int] = set()
        self._sampled_injection: int | None = None

    def put_one(self, value: Any, timestamp: float, block: bool = True) -> None:  # noqa: ARG002
        self._put_event((timestamp, value))

    def _inject(self, value: Any, timestamp: float) -> None:
        self._put_event((timestamp, value), injected=True)

    def _put_event(self, event: tuple[float, Any], *, injected: bool = False) -> None:
        evicted = self._engine.push_event(event)
        timestamp = event[0]
        if evicted is event:
            self.note_arrival(timestamp)
            return
        if evicted is not None:
            self._pending_stamps.pop(id(evicted), None)
            self._injections.discard(id(evicted))
        if injected:
            self._injections.add(id(event))
        self._pending_stamps[id(event)] = timestamp
        self._arrival_flag = True

    def note_arrival(self, timestamp: float) -> None:
        """Record an arrival that leaves the buffer unchanged."""
        if self._discarded_arrival is None or timestamp < self._discarded_arrival:
            self._discarded_arrival = timestamp
        self._arrival_flag = True

    def get_all(self):
        return self._engine.events()

    def sample(self, adapter: Adapter, *, now: float | None = None) -> Any:
        self._sampled_injection = None
        events = self.get_all()
        value = adapter.sample(visible_for(adapter, events, now), now=now)
        if self._injections and value is not None:
            # For the single-event adapters, identify the selected tuple even
            # when a publisher and an injection supplied the same object.
            single_event = type(adapter) in (Latest, Prev)
            for event in reversed(events):
                if now is not None:
                    if isinstance(adapter, Prev):
                        if tick_key(event[0]) >= tick_key(now):
                            continue
                    elif event[0] > now:
                        continue
                if single_event or event[1] is value:
                    if event[1] is value and id(event) in self._injections:
                        self._sampled_injection = id(event)
                    break
        return value

    def _take_sampled_injection(self) -> bool:
        event, self._sampled_injection = self._sampled_injection, None
        if event not in self._injections:
            return False
        self._injections.remove(event)
        return True

    def new_arrival(self) -> bool:
        result = self._arrival_flag
        self._arrival_flag = False
        self._pending_stamps.clear()
        self._discarded_arrival = None
        return result

    def take_visible_arrival(self, now: float) -> bool:
        """Consume visible retained arrivals and the coalesced discarded arrival.

        Retained arrivals wait until visible or evicted by another delivery.
        Events discarded at insertion share one pending notification.
        """
        discarded_visible = self._discarded_arrival is not None and self._discarded_arrival <= now
        if not discarded_visible and not any(ts <= now for ts in self._pending_stamps.values()):
            return False
        if discarded_visible:
            self._discarded_arrival = None
        self._pending_stamps = {
            event_id: ts for event_id, ts in self._pending_stamps.items() if ts > now
        }
        self._arrival_flag = bool(self._pending_stamps) or self._discarded_arrival is not None
        return True

    def take_wrapper_input(self, adapter: Adapter, now: float) -> _WrapperInput:
        if isinstance(adapter, Prev):
            return _WrapperInput(adapter, False, None)
        latest = self._engine.latest_event(now=now) if type(adapter) is Latest else None
        timestamp = self._pending_stamps.get(id(latest)) if latest is not None else None
        return _WrapperInput(adapter, self.take_visible_arrival(now), timestamp)

    def empty(self) -> bool:
        return self._engine.empty()

    def clear(self) -> None:
        self._engine.clear()
        self._injections.clear()
        self._sampled_injection = None
        self._arrival_flag = False
        self._pending_stamps.clear()
        self._discarded_arrival = None


class _PreviousTickChannel(InMemoryChannel):
    """Read on another clock; publications on this channel never trigger a step."""

    def __init__(self, adapter: Prev):
        super().__init__(adapter.buffer_size)
        self._has_initial = adapter.initial is not None
        self._pending: dict[int, tuple[tuple[float, Any], bool]] = {}
        self._release_keys: list[int] = []
        self._tick: Optional[int] = None

    def advance(self, now: float) -> None:
        key = tick_key(now)
        if self._tick is not None and key < self._tick:
            raise ValueError("Prev() requires nondecreasing step times; reset before rewinding")
        while self._release_keys and self._release_keys[0] < key:
            event, injected = self._pending.pop(heapq.heappop(self._release_keys))
            evicted = self._engine.push_event(event)
            if evicted is not None:
                self._injections.discard(id(evicted))
            if injected and evicted is not event:
                self._injections.add(id(event))
        self._tick = key

    def _put_event(self, event: tuple[float, Any], *, injected: bool = False) -> None:
        timestamp, value = event
        stamp = tick_key(timestamp)
        # Before the first step an injection has no prior local commit tick.
        release = stamp if self._tick is None else max(stamp, self._tick)
        if release not in self._pending:
            heapq.heappush(self._release_keys, release)
        elif tick_key(self._pending[release][0][0]) > stamp:
            return
        self._pending[release] = ((stamp / 1_000_000_000, value), injected)

    def empty(self) -> bool:
        return not self._has_initial and super().empty()

    def clear(self) -> None:
        super().clear()
        self._pending.clear()
        self._release_keys.clear()
        self._tick = None


@dataclass
class _SampledInput:
    """An input already sampled by the enclosing stepper."""

    value: Any
    timestamp: float
    adapter: Adapter | None
    arrived: bool
    latest_timestamp: float | None

    def new_arrival(self) -> bool:
        arrived = self.arrived
        self.arrived = False
        self.latest_timestamp = None
        return arrived

    def take_wrapper_input(self) -> _WrapperInput:
        timestamp = self.latest_timestamp
        return _WrapperInput(self.adapter, self.new_arrival(), timestamp)

    def empty(self) -> bool:
        return self.value is None

    def get_all(self) -> TimedBuffer[Any]:
        return TimedBuffer() if self.empty() else TimedBuffer([(self.timestamp, self.value)])

    def clear(self) -> None:
        self.value = None
        self.arrived = False
        self.latest_timestamp = None


@dataclass(frozen=True)
class StepResult:
    """Result of one `Pipeline.step()` call.

    `children` holds the actual inner result for each composite node executed
    in this step. An idle composite can have an empty child `executed` list.
    """

    now: float
    executed: List[str]
    inputs: Dict[str, Any]
    outputs: Dict[str, Any]
    children: Dict[str, StepResult] = field(default_factory=dict)
    _flow_ids: tuple[str, ...] = field(default=(), kw_only=True, repr=False, compare=False)
    _injected_nodes: tuple[str, ...] = field(default=(), kw_only=True, repr=False, compare=False)


class PipelineStepper:
    """
    In-process stepper bound to a PipelineBuilder/Pipeline.

    Loads adapters from IR (so buffer sizes match runtime) but executes *the same*
    flow instances that were used when authoring the Pipeline.
    """

    def __init__(self, ctx: PipelineBuilder):
        self._ctx = ctx
        self._ir: IR = ctx.validate(lower_composite_flows=False)

        self._flows: Dict[str, TemporalFlow] = {n.id: ctx.get_handle_for_node(n.id) for n in self._ir.nodes}

        self._channels: Dict[str, InMemoryChannel] = {}
        self._delayed: list[_PreviousTickChannel] = []
        self._inputs: Dict[str, Dict[str, InMemoryChannel]] = {}
        self._sampled_inputs: dict[str, dict[str, _SampledInput]] = {}
        self._outputs: Dict[str, Dict[str, List[InMemoryChannel]]] = {}
        self._adapters: Dict[str, Dict[str, Adapter]] = {}

        self._node_order = tuple(nid for group in self._ir.topology.groups for nid in group)
        # Nested Pipeline-Flow wrappers stand for their inner flows. They run on every
        # step (their own attached clock is ignored, as it is when backends lower them),
        # and they learn which inputs are new so held values do not re-trigger inner flows.
        self._composite_nodes: FrozenSet[str] = frozenset(
            nid for nid, handle in self._flows.items() if PipelineBuilder._is_composite_flow_wrapper(handle.flow)
        )

        self._initialized = False
        self._now: Optional[float] = None
        # step(dt=...) counts from an anchor. Adding dt to a Unix time again and
        # again loses up to 1.2e-7 s at each step.
        self._anchor = 0.0
        self._elapsed = 0.0
        self._elapsed_error = 0.0
        self._logical_start_time: Optional[float] = None
        self._prev_rate_now: float | None = None

        self._build_io()

    @property
    def ir(self) -> IR:
        return self._ir

    @property
    def _supports_wall_clock_recording(self) -> bool:
        rates: set[float] = set()
        for clock in _leaf_clocks(self._ctx):
            hz, triggers = _clock_schedule(clock)
            if hz is None or triggers:
                return False
            rates.add(hz)
            if len(rates) > 1:
                return False
        return True

    def close(self) -> None:
        """Finalize all flows and clear buffers."""
        if self._initialized:
            for handle in self._flows.values():
                try:
                    handle.flow.finalize()
                except Exception:
                    # Debug helper should not mask the original exception
                    pass
        self._initialized = False
        self.reset_buffers()

    def reset_buffers(self) -> None:
        self._sampled_inputs.clear()
        seen: set[int] = set()
        for ch in self._channels.values():
            if id(ch) in seen:
                continue
            seen.add(id(ch))
            ch.clear()
        for node_inputs in self._inputs.values():
            for ch in node_inputs.values():
                if id(ch) in seen:
                    continue
                seen.add(id(ch))
                ch.clear()

    def reset(self) -> None:
        """
        Reset stepper state for repeated debugging runs.

        Calls `Flow.reset()` on all flows and clears all channel buffers.
        """
        for handle in self._flows.values():
            try:
                handle.flow.reset()
            except Exception:
                pass
        for adapters in self._adapters.values():
            for adapter in adapters.values():
                adapter.reset()
        self._now = None
        self._prev_rate_now = None
        _CURRENT_STEP_TIME.set(None)
        self.reset_buffers()

    def restart_rate_cursor(self) -> None:
        """Restart periodic scheduling without resetting the flows or buffers."""
        self._prev_rate_now = None
        for node_id in self._composite_nodes:
            inner = self._flows[node_id].flow._stepper
            if inner is not None:
                inner.restart_rate_cursor()

    def _ensure_initialized(self) -> None:
        if self._initialized:
            return
        # Important for debugging: do not wrap exceptions raised by user code
        # so debuggers can break at the original source location inside Flow.reset().
        for handle in self._flows.values():
            initialize_flow_runtime(handle.flow)
        self._initialized = True

    def _build_io(self) -> None:
        # Initialize empty maps for all nodes
        for node in self._ir.nodes:
            self._inputs[node.id] = {}
            self._outputs[node.id] = {}
            self._adapters[node.id] = {}

        # Build per-node input subscribers + adapter map
        # Fan-in edges share one channel per logical port
        for edge in self._ir.edges:
            if not self._is_runtime_edge(edge):
                continue
            dst = edge.destination.node
            actual_port = edge.destination.port
            logical_port = IR.get_logical_port(actual_port)

            if IR.is_fan_in_port(actual_port):
                # Fan-in: share one channel for all edges to same logical port
                if logical_port not in self._inputs[dst]:
                    adapter = edge.instantiate_adapter()
                    channel = self._channel_for_adapter(adapter)
                    self._inputs[dst][logical_port] = channel
                    self._adapters[dst][logical_port] = adapter
                # Reuse existing channel for this edge
                self._channels[edge.id] = self._inputs[dst][logical_port]
            else:
                # Normal: one channel per edge
                adapter = edge.instantiate_adapter()
                channel = self._channel_for_adapter(adapter)
                self._channels[edge.id] = channel
                self._inputs[dst][logical_port] = channel
                self._adapters[dst][logical_port] = adapter

        # Build per-node output publishers (support broadcasting)
        for edge in self._ir.edges:
            if not self._is_runtime_edge(edge):
                continue
            src = edge.source.node
            port = edge.source.port

            self._outputs[src].setdefault(port, []).append(self._channels[edge.id])

    def _channel_for_adapter(self, adapter: Adapter) -> InMemoryChannel:
        if isinstance(adapter, Prev):
            channel = _PreviousTickChannel(adapter)
            self._delayed.append(channel)
            return channel
        return InMemoryChannel(buffer_size=adapter.buffer_size)

    @staticmethod
    def _is_runtime_edge(edge: IREdge) -> bool:
        """
        Return True for normal data edges.

        Service edges currently have `adapter=None` / `qsize=None` and are handled
        by specialized executor logic (Dora generator + RPC). The in-process stepper
        intentionally ignores them for now.
        """
        return edge.adapter is not None and edge.qsize is not None

    def _compute_now(self, *, now: Optional[float], dt: Optional[float]) -> float:
        if now is not None:
            return self._set_anchor(float(now))

        if dt is not None:
            if self._logical_start_time is None:
                self._logical_start_time = time.time()
            if self._now is None:
                self._set_anchor(self._logical_start_time)
            # Kahan summation: the error does not grow with the number of steps.
            step = float(dt) - self._elapsed_error
            elapsed = self._elapsed + step
            self._elapsed_error = (elapsed - self._elapsed) - step
            self._elapsed = elapsed
            self._now = self._anchor + elapsed
            return self._now

        self._logical_start_time = time.time()
        return self._set_anchor(self._logical_start_time)

    def _set_anchor(self, now: float) -> float:
        self._now = self._anchor = now
        self._elapsed = self._elapsed_error = 0.0
        return now

    def inject_input(
        self,
        node_id: str,
        port: str,
        value: Any,
        *,
        timestamp: Optional[float] = None,
    ) -> None:
        """Inject one external value into a node input port for the next step."""
        if node_id not in self._flows:
            raise ValueError(f"Unknown node `{node_id}`")

        logical_port = IR.get_logical_port(port)
        self._ensure_external_input_channel(node_id, logical_port)

        ts = self._now if timestamp is None else float(timestamp)
        if ts is None:
            ts = time.time()

        self._inputs[node_id][logical_port]._inject(value, ts)

    def inject_inputs(
        self,
        values: Dict[str, Dict[str, Any]],
        *,
        timestamp: Optional[float] = None,
    ) -> None:
        """Inject a batch of external values keyed by node id then logical port."""
        for node_id, ports in values.items():
            for port, value in ports.items():
                self.inject_input(node_id, port, value, timestamp=timestamp)

    def set_wrapper_input(
        self,
        node_id: str,
        port: str,
        value: Any,
        *,
        timestamp: float,
        latest_timestamp: float | None,
        adapter: Adapter | None,
        arrived: bool,
        wrapper_id: str | None,
        wrapper_port: str,
    ) -> None:
        """Pass a boundary sample and its independent arrival state to a bound port."""
        port = IR.get_logical_port(port)
        channel = self._inputs[node_id].get(port)
        if channel is not None:
            if adapter is not None:
                internal_adapter = self._adapters[node_id][port]
                if type(adapter) is not Latest or type(internal_adapter) is not Latest:
                    raise FlowError(
                        ErrCode.FLOW_ADAPTER_INVALID,
                        f"Stepped wrapper {wrapper_id!r} port {wrapper_port!r} has "
                        f"{adapter!r} externally and {internal_adapter!r} internally. "
                        "A shared input requires Latest() on both.",
                        node=wrapper_id,
                        port=wrapper_port,
                    )
            if arrived:
                if value is not None and (latest_timestamp is not None or adapter is None):
                    channel.put_one(value, timestamp if latest_timestamp is None else latest_timestamp)
                else:
                    channel.note_arrival(timestamp)
            return

        clock = self._flows[node_id].config.clock
        if (
            isinstance(adapter, Hold)
            and adapter.debounce > 0
            and node_id not in self._composite_nodes
            and isinstance(clock, Trigger)
            and port not in clock.fields
        ):
            raise FlowError(
                ErrCode.FLOW_ADAPTER_INVALID,
                f"Stepped wrapper {wrapper_id!r} port {wrapper_port!r} has {adapter!r} "
                f"and an inner consumer clocked by {clock!r}. Debounced Hold requires "
                "the inner consumer to sample each arrival on that port.",
                node=wrapper_id,
                port=wrapper_port,
            )

        inputs = self._sampled_inputs.setdefault(node_id, {})
        previous = inputs.get(port)
        inputs[port] = _SampledInput(
            value, timestamp, adapter, arrived or (previous is not None and previous.arrived),
            latest_timestamp,
        )

    def _ensure_external_input_channel(self, node_id: str, logical_port: str) -> None:
        if logical_port in self._inputs[node_id]:
            return

        handle = self._flows[node_id]
        available_ports = IOView.resolve_ports(list(handle.flow.input_types))
        if logical_port not in available_ports:
            raise ValueError(
                f"Node `{node_id}` has no input port `{logical_port}`. "
                f"Available inputs: {sorted(available_ports.keys())}"
            )

        adapter = Latest()
        channel = InMemoryChannel(buffer_size=adapter.buffer_size)
        self._inputs[node_id][logical_port] = channel
        self._adapters[node_id][logical_port] = adapter

    def step(self, *, now: Optional[float] = None, dt: Optional[float] = None,
             honor_rates: bool = False) -> StepResult:
        """
        Execute one discrete debugging step in-process.

        Semantics (debug-focused, not real-time):
          - Rate/Tick flows execute once per step.
          - Trigger flows execute when a new arrival is observed on a trigger field.
          - Hybrid flows prefer trigger execution; otherwise execute once per step.
          - Nested Pipeline-Flow wrappers execute once per step whatever clock is
            attached to them. Their inner flows receive the current samples and
            the arrival state independently.

        Args:
            now: The step's logical time when supplied.
            dt: If provided, advance an internal logical clock by `dt` seconds.

        Returns:
            StepResult with per-node input/output snapshots.
        """
        if (
            now is None
            and dt is not None
            and self._now is None
            and any(
                isinstance(handle.flow, _ReplaySource) and handle.flow.requires_time_anchor
                for handle in self._flows.values()
            )
        ):
            raise ValueError("Set step(now=...) before using dt with timestamped replay.")
        self._ensure_initialized()
        step_now = self._compute_now(now=now, dt=dt)
        for channel in self._delayed:
            channel.advance(step_now)
        step_token = _CURRENT_STEP_TIME.set(step_now)
        logical_token = _CURRENT_LOGICAL_CLOCK.set(_step_uses_logical_time(now, dt))
        honor_rates = honor_rates or _CURRENT_HONOR_RATES.get()
        rate_token = _CURRENT_HONOR_RATES.set(honor_rates)
        previous = self._prev_rate_now
        if honor_rates:
            self._prev_rate_now = step_now

        try:
            executed: List[str] = []
            injected_nodes: list[str] = []
            inputs_snapshot: Dict[str, Any] = {}
            outputs_snapshot: Dict[str, Any] = {}
            children: Dict[str, StepResult] = {}

            for node_id in self._node_order:
                handle = self._flows[node_id]
                node_channels = self._inputs[node_id]
                sampled = self._sampled_inputs.get(node_id)
                inputs = node_channels | sampled if sampled else node_channels

                composite = node_id in self._composite_nodes
                if composite:
                    should_execute, fields = True, ["..."]
                    boundary_inputs = {
                        port: channel.take_wrapper_input(self._adapters[node_id][port], step_now)
                        for port, channel in node_channels.items()
                    }
                    if sampled:
                        boundary_inputs.update(
                            (port, sample.take_wrapper_input()) for port, sample in sampled.items()
                        )
                else:
                    hz, triggers = _clock_schedule(handle.clock)
                    should_execute, fields = self._should_execute(
                        hz, triggers, inputs, now=step_now,
                        manual_adapters=None if honor_rates else self._adapters[node_id],
                    )
                    if honor_rates and hz is not None and fields == ["..."]:
                        should_execute = _periodic_tick_due(hz, previous, step_now)
                if not should_execute:
                    continue

                signal = IOStep(
                    inputs,
                    fields_filter=fields,
                    output_types=handle.flow.output_types,
                    now=step_now,
                )
                signal.sample(handle.flow.input_types, self._adapters[node_id], now=step_now)
                inputs_snapshot[node_id] = signal.instance

                if composite:
                    input_token = _CURRENT_WRAPPER_INPUTS.set(
                        (handle.flow, node_id, boundary_inputs, children)
                    )
                    try:
                        signal.transform(handle.flow.step)
                    finally:
                        _CURRENT_WRAPPER_INPUTS.reset(input_token)
                else:
                    signal.transform(handle.flow.step)

                # Basic support for generator-returning flows (services not supported here)
                if isinstance(signal.instance, types.GeneratorType):
                    raise RTError(
                        ErrCode.RT_INVALID_YIELD,
                        "Pipeline.step() does not support generator-based Flow.step() service calls yet",
                        node=node_id,
                    )

                outputs_snapshot[node_id] = signal.instance
                if (
                    isinstance(handle.flow, _ReplaySource)
                    and handle.flow.publication_time is not None
                ):
                    signal.now = handle.flow.publication_time
                signal.publish(self._outputs[node_id])

                executed.append(node_id)
                sampled_injections = [channel._take_sampled_injection() for channel in node_channels.values()]
                if any(sampled_injections):
                    injected_nodes.append(node_id)

            return StepResult(
                now=step_now,
                executed=executed,
                inputs=inputs_snapshot,
                outputs=outputs_snapshot,
                children=children,
                _flow_ids=self._node_order,
                _injected_nodes=tuple(injected_nodes),
            )
        finally:
            _CURRENT_HONOR_RATES.reset(rate_token)
            _CURRENT_LOGICAL_CLOCK.reset(logical_token)
            _CURRENT_STEP_TIME.reset(step_token)

    @staticmethod
    def _should_execute(
        hz: float | None, triggers: Sequence[str],
        inputs: Mapping[str, InMemoryChannel | _SampledInput],
        *, now: float | None = None,
        manual_adapters: Mapping[str, Adapter] | None = None,
    ) -> tuple[bool, List[str]]:
        def arrived(field: str) -> bool:
            channel = inputs.get(field)
            if channel is None:
                return False
            adapter = manual_adapters.get(field) if manual_adapters is not None else None
            # Ordinary Latest steps already filtered samples and consumed arrivals immediately.
            immediate = type(adapter) is Latest and adapter.max_age is None
            if now is not None and isinstance(channel, InMemoryChannel) and not immediate:
                return channel.take_visible_arrival(now)
            return channel.new_arrival()

        for field in triggers:
            if arrived(field):
                return True, [field]
        return (False, []) if hz is None else (True, ["..."])


# ======================================================================================
# Record / Replay (Stepper-first, debugger-friendly)
# ======================================================================================


class _ReplaySource:
    """Internal publication-time marker for the in-process stepper."""

    publication_time: Optional[float] = None
    requires_time_anchor: bool = False


def replay_flow(
    buffer: TimedBuffer[T], *, output_type: Type[T], timestamped: bool = False
) -> Flow[None, T]:
    """
    Create a replay source flow that outputs recorded items sequentially.

    By default, emit one item per call and ignore recorded timestamps. With
    `timestamped=True`, require in-process stepping and emit at most one item
    whose timestamp is <= the current step time. Times are finite, nondecreasing
    seconds in the same time origin as `Pipeline.step(now=...)`; no rebasing or
    sleeping occurs. Equal timestamps retain input order. Publication retains
    the recorded timestamp, even when a step is late. Coarse steps can therefore
    delay delivery; replay does not recreate an asynchronous execution schedule.
    Anchor with `Pipeline.step(now=...)` before using `dt` stepping.

    Notes:
    - `output_type` must be an `@io` dataclass type.
    - When exhausted, returns an "empty" output instance (all fields None),
      so no outputs are published.
    """
    items = list(buffer)
    if timestamped:
        times = [float(ts) for ts, _ in items]
        if any(not math.isfinite(ts) for ts in times) or any(
            later < earlier for earlier, later in zip(times, times[1:])
        ):
            raise ValueError("Replay timestamps must be finite and nondecreasing seconds.")
        items = list(zip(times, (value for _, value in items)))

    Base = Flow[None, output_type]  # type: ignore[misc]

    class _ReplayFlow(_ReplaySource, Base):
        requires_time_anchor = timestamped

        def reset(self) -> None:
            self._i = 0
            self.done = False
            self.publication_time = None
            self._last_now = None

        def step(self, _):  # type: ignore[override]
            self.publication_time = None
            if timestamped:
                now = current_step_time()
                if now is None:
                    raise RuntimeError("Timestamped replay requires in-process Pipeline.step().")
                if not math.isfinite(now) or (
                    self._last_now is not None and now < self._last_now
                ):
                    raise ValueError("Replay step times must be finite and nondecreasing.")
                self._last_now = now
            if self._i >= len(items):
                self.done = True
                return output_type()
            ts, value = items[self._i]
            if timestamped:
                if ts > now:
                    return output_type()
                self.publication_time = ts
            self._i += 1
            return value

    _ReplayFlow.__name__ = f"Replay{getattr(output_type, '__name__', 'Flow')}"
    return _ReplayFlow()


def replay_handle(
    buffer: TimedBuffer[T], clock: Any, *, output_type: Type[T], timestamped: bool = False
) -> TemporalFlow:
    """Convenience: bind `replay_flow(...)` to a clock via `@`."""
    return replay_flow(buffer, output_type=output_type, timestamped=timestamped) @ clock


class EventStreamRecorder(Generic[T]):
    """
    Record a node's per-step outputs by calling `Pipeline.step()`.

    Conceptually, this records a finite retained history of a port/object-level
    EventStream (a `TimedBuffer`) suitable for replay in the stepper.
    """

    def __init__(self, pipeline: Any, handle: TemporalFlow, *, name: str = "stream"):
        self._pipeline = pipeline
        self._handle = handle
        self._node_id = pipeline.get_node_id(handle)
        self._sink = TimedBufferRecordingSink(
            self._node_id,
            handle.flow.output_type,
            name=name,
        )
        self.name = name

    @property
    def buffer(self) -> TimedBuffer[T]:
        return self._sink.buffer

    @buffer.setter
    def buffer(self, value: TimedBuffer[T]) -> None:
        self._sink.buffer = value

    @property
    def output_type(self) -> Type[T]:
        return self._sink.output_type

    def step(self, *, now: Optional[float] = None, dt: Optional[float] = None):
        res = self._pipeline.step(now=now, dt=dt)
        self._sink.write_step(res, 0)
        return res

    def record(
        self,
        *,
        steps: int,
        dt: Optional[float] = None,
        sleep_s: float = 0.0,
    ) -> TimedBuffer[T]:
        for _ in range(steps):
            self.step(dt=dt)
            if sleep_s > 0:
                time.sleep(sleep_s)
        return self.buffer

    def save(self, path: str | Path) -> None:
        self._sink.save(path)
