"""
MPScheduler - Scheduler implementation for multiprocessing backend.

Sleep-based timing for Rate, connection.wait() for Trigger/Hybrid.
"""

import time
from typing import Callable, Dict, Optional
from multiprocessing.connection import wait as connection_wait
from retriever.flow.clock import Clock, Rate, Trigger, Hybrid, Synchronized, unsupported_clock_error
from retriever.rt.backend._shared import check_arrival, check_synchronized
from retriever.rt.backend.interface import Scheduler, ScheduleResult, Subscriber
from retriever.error import RTError, ErrCode

import logging
logger = logging.getLogger(__name__)

DEFAULT_INPUT_WAIT_TIMEOUT_S = 0.1


def _never() -> bool:
    return False


class MPScheduler(Scheduler):
    """
    Scheduler implementation for multiprocessing backend.

    Attributes:
        clock: Clock configuration
        next_tick: Next scheduled tick time (Rate/Hybrid only)
    """

    def __init__(self, clock: Clock):
        """Initialize scheduler with clock configuration."""
        self.clock = clock
        self.next_tick: Optional[float] = None
        self._last_lag_log: float = 0.0
        # The executor replaces this with its stop flag. Not a lambda: with the spawn start
        # method (Windows), the scheduler is pickled.
        self.should_stop: Callable[[], bool] = _never

    def reset(self) -> None:
        """Reset scheduler timing state."""
        if isinstance(self.clock, (Rate, Hybrid)):
            self.next_tick = time.time()

    def _sleep(self, seconds: float) -> bool:
        """Sleep in short parts. Return False at once when the worker must stop."""
        end = time.monotonic() + seconds
        while not self.should_stop():
            left = end - time.monotonic()
            if left <= 0:
                return True
            time.sleep(min(left, DEFAULT_INPUT_WAIT_TIMEOUT_S))
        return False

    def _drain_all(self, inputs: Dict[str, Subscriber]) -> None:
        """Drain all input channels."""
        for channel in inputs.values():
            channel.drain()

    def _check_arrival(
        self, inputs: Dict[str, Subscriber], fields: list
    ) -> ScheduleResult:
        """Check new_arrival on fields, return result if found."""
        return check_arrival(inputs, fields)

    def next(self, inputs: Dict[str, Subscriber]) -> ScheduleResult:
        """
        Determine next execution time/inputs.
        
        Args:
            inputs: Input subscribers
            
        Returns:
            ScheduleResult with execution decision
        """
        
        if isinstance(self.clock, Rate):
            return self._next_rate(inputs)
        elif isinstance(self.clock, Trigger):
            if isinstance(self.clock, Synchronized):
                return self._next_synchronized(inputs)
            return self._next_trigger(inputs)
        elif isinstance(self.clock, Hybrid):
            return self._next_hybrid(inputs)
        else:
            raise unsupported_clock_error(type(self.clock).__name__)

    def _next_rate(self, inputs: Dict[str, Subscriber]) -> ScheduleResult:
        """Sleep-based timing with drift correction."""
        if self.next_tick is None:
            self.next_tick = time.time()

        # Advance absolute target time
        self.next_tick += self.clock.interval

        now = time.time()
        sleep_time = self.next_tick - now

        if sleep_time > 0:
            if not self._sleep(sleep_time):
                return ScheduleResult(should_execute=False)
        else:
            lag_s = -sleep_time
            if lag_s >= self.clock.interval:
                missed = int(lag_s // self.clock.interval)
                policy = Rate._normalize_on_lag(getattr(self.clock, "on_lag", "warn"))

                if policy == "error":
                    raise RTError(
                        ErrCode.RT_SCHEDULER_LAG,
                        "Rate scheduler cannot keep up with requested hz",
                        hz=self.clock.hz,
                        interval=self.clock.interval,
                        lag_s=lag_s,
                        missed=missed,
                        policy=policy,
                    )

                if policy == "warn":
                    # Throttle warnings to avoid spam.
                    if now - self._last_lag_log >= 1.0:
                        logger.warning(
                            "Rate scheduler lagging by %.3fs (~%d ticks behind); dropping missed ticks",
                            lag_s,
                            missed,
                        )
                        self._last_lag_log = now

                if policy in ("drop", "warn"):
                    # Skip missed ticks: execute once "now" and schedule the next tick from now.
                    self.next_tick = now

        # Drain all inputs
        self._drain_all(inputs)

        return ScheduleResult(
            should_execute=True,
            fields_to_sample=["..."],
            now=time.time(),
        )

    def _next_trigger(self, inputs: Dict[str, Subscriber]) -> ScheduleResult:
        """Block on input queues until data arrives or timeout."""
        timeout = DEFAULT_INPUT_WAIT_TIMEOUT_S
        fields = self.clock.fields

        # Check for leftover arrivals (data already in buffer)
        result = check_arrival(inputs, fields)
        if result.should_execute:
            return result

        # Block until any reader has data or timeout (use readers for fan-in)
        readers = []
        for field in fields:
            if field in inputs:
                readers.extend(inputs[field].readers)
        
        if not connection_wait(readers, timeout=timeout):
            return ScheduleResult(should_execute=False)

        # Drain all inputs and check for arrivals
        self._drain_all(inputs)
        return check_arrival(inputs, fields)

    def _check_synchronized(self, inputs: Dict[str, Subscriber]) -> ScheduleResult:
        """Check if ALL trigger fields have a matching timestamp (Synchronized logic)."""
        result, self.next_tick = check_synchronized(inputs, self.clock.fields, self.next_tick)
        return result

    def _next_synchronized(self, inputs: Dict[str, Subscriber]) -> ScheduleResult:
        """Block until synchronized data available."""
        timeout = DEFAULT_INPUT_WAIT_TIMEOUT_S
        fields = self.clock.fields
        
        # Check current buffers
        self._drain_all(inputs)
        result = self._check_synchronized(inputs)
        if result.should_execute:
            return result
            
        # Block until any reader has data (use readers for fan-in)
        readers = []
        for field in fields:
            if field in inputs:
                readers.extend(inputs[field].readers)

        if not connection_wait(readers, timeout=timeout):
            return ScheduleResult(should_execute=False)

        # Drain and check again
        self._drain_all(inputs)
        return self._check_synchronized(inputs)

    def _next_hybrid(self, inputs: Dict[str, Subscriber]) -> ScheduleResult:
        """Block for triggers until rate tick is due."""
        if self.next_tick is None:
            self.next_tick = time.time()

        trigger_fields = self.clock.trigger_fields

        # Check if rate tick is due
        now = time.time()
        if self.next_tick - now <= 0:
            # Rate tick fires (priority over leftover trigger)
            lag_s = now - self.next_tick
            if lag_s >= self.clock.interval:
                missed = int(lag_s // self.clock.interval)
                policy = Rate._normalize_on_lag(getattr(self.clock, "on_lag", "warn"))

                if policy == "error":
                    raise RTError(
                        ErrCode.RT_SCHEDULER_LAG,
                        "Hybrid rate scheduler cannot keep up with requested hz",
                        hz=self.clock.hz,
                        interval=self.clock.interval,
                        lag_s=lag_s,
                        missed=missed,
                        policy=policy,
                    )

                if policy == "warn":
                    if now - self._last_lag_log >= 1.0:
                        logger.warning(
                            "Hybrid rate tick lagging by %.3fs (~%d ticks behind); dropping missed ticks",
                            lag_s,
                            missed,
                        )
                        self._last_lag_log = now

                if policy in ("drop", "warn"):
                    self.next_tick = now

            self._drain_all(inputs)
            self.next_tick += self.clock.interval
            return ScheduleResult(
                should_execute=True,
                fields_to_sample=["..."],
                now=time.time(),
            )

        # Check for leftover trigger arrivals (data already in buffer)
        result = check_arrival(inputs, trigger_fields)
        if result.should_execute:
            return result

        # Block until trigger or rate tick (use readers for fan-in)
        readers = []
        for field in trigger_fields:
            if field in inputs:
                readers.extend(inputs[field].readers)
        time_until_tick = self.next_tick - time.time()
        connection_wait(readers, timeout=min(max(0, time_until_tick), DEFAULT_INPUT_WAIT_TIMEOUT_S))

        # Drain all inputs and check for trigger arrivals
        self._drain_all(inputs)
        result = check_arrival(inputs, trigger_fields)
        if result.should_execute:
            return result

        # A long wait returns in short parts, so that the worker can see a stop signal.
        if self.next_tick > time.time():
            return ScheduleResult(should_execute=False)

        # Timeout = rate tick fires
        self.next_tick += self.clock.interval
        return ScheduleResult(
            should_execute=True,
            fields_to_sample=["..."],
            now=time.time()
        )
