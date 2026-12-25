# SPDX-License-Identifier: Apache-2.0
"""Control commands on the Dora executor, with a scripted node in place of dora.Node."""

import time

import pytest

from retriever.flow import Flow, Hybrid, Latest, Rate, Trigger, io
from retriever.flow.clock import Synchronized
from retriever.flow.service import ServiceCall, handle_service
from retriever.rt.control import Controllable
from retriever.rt.control.channel import (
    ControlCommand,
    ControlMessage,
    InProcessControlChannel,
)

pytest.importorskip("dora")
pytest.importorskip("pyarrow")

from retriever.rt.backend.dora import executor as dora_executor  # noqa: E402
from retriever.rt.backend.dora.serde import serialize_arrow  # noqa: E402

PAUSE, RESUME, RESET, STOP, STATE = (
    ControlCommand[name] for name in ("PAUSE", "RESUME", "RESET", "STOP", "GET_STATE")
)
TICK = ("tick", None)


@io
class Value:
    value: int


class Seen(Flow[Value, None]):
    def __init__(self):
        super().__init__()
        self.seen, self.resets = [], 0

    def step(self, inputs):
        self.seen.append(inputs.value)

    def finalize(self):
        self.last_state = getattr(self, "control_state", None)


class Controlled(Controllable, Seen):
    def reset(self):
        super().reset()
        self.resets += 1

    def step(self, inputs):
        self.seen.append(inputs.value)


def run(script, clock, flow=None, monkeypatch=None, ports=("value",)):
    """Play inputs and commands in order and return the flow with the answers."""
    channel, pending = InProcessControlChannel(), list(script)
    flow = flow or Controlled()

    class Node:
        def __init__(self, _):
            self.sent = []

        def next(self, timeout=None):
            if not pending:
                return {"type": "STOP"}
            item = pending.pop(0)
            if isinstance(item, ControlCommand):
                channel.send_command(ControlMessage(item))
                return None
            if callable(item):
                return item(self)
            time.sleep(0.002)
            value, metadata = serialize_arrow(item[1])
            metadata["_timestamp"] = str(item[2] if len(item) > 2 else time.time())
            return {"type": "INPUT", "id": item[0], "value": value, "metadata": metadata}

        def send_output(self, port, value, metadata=None):
            self.sent.append((port, value, metadata))

    monkeypatch.setattr(dora_executor.dora, "Node", Node)
    executor = dora_executor.DoraExecutor(
        "node", clock, input_ports=list(ports), adapters={p: Latest(buffer_size=10) for p in ports},
        flow=flow, control_channel=channel
    )
    executor.run()
    answers = []
    while (answer := channel.receive_response(timeout=0.01)) is not None:
        answers.append(answer)
    return flow, answers


def value(n):
    return ("value", n)


# Dora keeps ticks that are at least 0.9 periods apart, so use a high rate.
FAST = Rate(1000, on_lag="catch_up")


@pytest.fixture
def play(monkeypatch):
    return lambda script, clock, flow=None, **options: run(script, clock, flow, monkeypatch, **options)


def test_a_paused_flow_does_not_run_on_ticks(play):
    flow, answers = play([value(1), TICK, PAUSE, TICK, TICK, value(2), TICK, RESUME, TICK], FAST)
    assert flow.seen == [1, 2]
    assert [a.success for a in answers] == [True, True]


def test_inputs_of_a_pause_start_one_step_at_resume(play):
    flow, _ = play([value(1), PAUSE, value(2), value(3), RESUME, STATE], Trigger("value"))
    assert flow.seen == [1, 3]


def test_a_paused_hybrid_flow_does_not_run(play):
    flow, _ = play([value(1), PAUSE, value(2), TICK, value(3), RESUME, STATE], Hybrid(1000, trigger=["value"], on_lag="catch_up"))
    assert flow.seen == [1, 3]


def test_reset_drops_the_inputs_from_before(play):
    flow, _ = play([value(1), TICK, RESET, TICK, value(2), TICK], FAST)
    assert flow.seen == [1, None, 2]
    assert flow.resets == 2


def test_reset_during_a_pause_keeps_the_pause(play):
    flow, _ = play([value(1), PAUSE, value(2), RESET, value(3), RESUME, STATE], Trigger("value"))
    assert flow.seen == [1, 3]


def test_reset_drops_an_input_that_waits_for_the_resume(play):
    flow, _ = play([PAUSE, value(2), RESET, RESUME, STATE], Trigger("value"))
    assert flow.seen == []


def test_stop_is_acknowledged_and_ends_the_loop(play):
    flow, answers = play([value(1), STOP, value(2)], Trigger("value"))
    assert flow.seen == [1]
    assert [a.success for a in answers] == [True]


def test_the_state_follows_the_life_of_the_flow(play):
    flow, answers = play([value(1), STATE, PAUSE, STATE], Trigger("value"))
    states = [a.data for a in answers if a.data]
    assert [getattr(s["state"], "value", s["state"]) for s in states] == ["running", "paused"]
    assert [s["step_count"] for s in states] == [1, 1]
    assert flow.last_state.value == "stopped"


def test_a_flow_without_control_keeps_running(play):
    flow, answers = play([value(1), PAUSE, value(2)], Trigger("value"), Seen())
    assert flow.seen == [1, 2]
    assert answers[0].success


def test_an_error_in_a_command_is_an_answer_and_not_a_crash(play):
    class Fragile(Controlled):
        def reset(self):
            super().reset()
            if self.resets > 1:
                raise RuntimeError("no home position")

    script = [value(1), RESET, STATE, value(2), lambda _: flow.seen.append("paused"), RESUME, STATE]
    flow = Fragile()
    _, answers = play(script, Trigger("value"), flow)
    assert not answers[0].success and "no home position" in answers[0].error
    assert [a.data["state"].value for a in answers if a.data] == ["paused", "running"]
    assert flow.seen == [1, "paused", 2]


def test_a_flow_without_control_runs_on_after_an_error_in_reset(play):
    class Fragile(Seen):
        def reset(self):
            super().reset()
            self.resets += 1
            if self.resets > 1:
                raise RuntimeError("no home position")

    flow, answers = play([value(1), RESET, value(2)], Trigger("value"), Fragile())
    assert not answers[0].success and "no home position" in answers[0].error
    assert flow.seen == [1, 2]


class Doubler(Flow[Value, None]):
    @handle_service
    def double(self, request: Value) -> Value:
        return Value(value=2 * request.value)


class Caller(Controllable, Seen):
    def step(self, inputs):
        answer = yield ServiceCall(Doubler.double, Value(value=inputs.value))
        self.seen.append(answer.value)


def test_a_step_with_a_service_call_ends_during_the_pause_and_counts_once(play):
    def answer(node):
        _, request, metadata = next(m for m in reversed(node.sent) if m[0] == "_request_out")
        reply, extra = serialize_arrow(Value(value=20))
        return {"type": "INPUT", "id": "_response_in/doubler", "value": reply,
                "metadata": {**extra, "_srv_uuid": metadata["_srv_uuid"]}}

    script = [value(1), PAUSE, answer, value(2), STATE, RESUME, STATE]
    flow, answers = play(script, Trigger("value"), Caller())
    assert flow.seen == [20]
    counts = [a.data["step_count"] for a in answers if a.data]
    assert counts == [1, 1]


@io
class Pair:
    a: int
    b: int


class Pairs(Controllable, Flow[Pair, None]):
    def __init__(self):
        super().__init__()
        self.seen = []

    def step(self, inputs):
        self.seen.append((inputs.a, inputs.b))


def test_resume_runs_each_pair_that_matched_during_the_pause(play):
    pairs = [(port, k, 100.0 + k) for k in range(3) for port in "ab"]
    flow, _ = play([PAUSE, *pairs, RESUME, STATE], Synchronized("a", "b"), Pairs(), ports="ab")
    assert flow.seen == [(0, 0), (1, 1), (2, 2)]


def test_a_reset_during_a_service_call_ends_the_old_step(play):
    def late_answer(node):
        _, _, metadata = next(m for m in node.sent if m[0] == "_request_out")
        reply, extra = serialize_arrow(Value(value=20))
        return {"type": "INPUT", "id": "_response_in/doubler", "value": reply,
                "metadata": {**extra, "_srv_uuid": metadata["_srv_uuid"]}}

    class Closed(Caller):
        def step(self, inputs):
            try:
                yield from super().step(inputs)
            finally:
                self.seen.append("closed")

    flow, answers = play([value(1), RESET, late_answer, STATE], Trigger("value"), Closed())
    assert flow.seen == ["closed"]
    assert answers[-1].data["step_count"] == 0


def test_a_tick_from_before_a_reset_starts_no_step(play):
    flow, _ = play([value(1), TICK, TICK, RESET, STATE], FAST, Caller())
    assert flow.seen == []


def test_a_flow_that_pauses_itself_in_reset_waits_for_the_resume(play):
    class Waits(Controlled):
        def reset(self):
            super().reset()
            if self.resets == 1:
                self.pause()

    flow, _ = play([value(1), value(2), RESUME, value(3), STATE], Trigger("value"), Waits())
    assert flow.seen == [2, 3]


def test_inputs_of_a_pause_start_a_step_if_the_flow_resumes_itself(play):
    flow = Controlled()
    script = [PAUSE, value(1), lambda _: flow.resume(), lambda _: None, lambda _: flow.seen.append("later")]
    play(script, Trigger("value"), flow)
    assert flow.seen == [1, "later"]
