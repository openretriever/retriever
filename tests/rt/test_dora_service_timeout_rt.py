# SPDX-License-Identifier: Apache-2.0
"""Service calls on the Dora executor, with a scripted node in place of dora.Node."""

import math
import time

import pytest

from retriever.flow import Flow, Hybrid, Latest, Rate, Trigger, io
from retriever.flow.service import ServiceCall, handle_service

pytest.importorskip("dora")
pytest.importorskip("pyarrow")

from retriever.rt.backend.dora import executor as dora_executor  # noqa: E402
from retriever.rt.backend.dora.serde import deserialize_arrow, serialize_arrow  # noqa: E402

LIMIT = 0.15


@io
class Value:
    value: int


class Provider(Flow[Value, Value]):
    @handle_service
    def ask(self, request: Value) -> Value:
        return request

    @handle_service
    def spare(self, request: Value) -> Value:
        return request

    def step(self, inputs):
        return inputs


class Client(Flow[Value, Value]):
    def __init__(self, retry=False):
        super().__init__()
        self.retry, self.seen = retry, []

    def step(self, inputs):
        try:
            answer = yield ServiceCall(Provider.ask, Value(value=1), timeout=LIMIT)
        except Exception as error:
            self.seen.append(type(error).__name__)
            if not self.retry:
                return Value(value=-1)
            answer = yield ServiceCall(Provider.spare, Value(value=2), timeout=LIMIT)
        self.seen.append(answer.value)
        return answer


class Asks(Flow[Value, Value]):
    """Call the provider once for each value."""

    def __init__(self):
        super().__init__()
        self.seen = []

    def step(self, inputs):
        answer = yield ServiceCall(Provider.ask, Value(value=inputs.value), timeout=LIMIT)
        self.seen.append((inputs.value, answer.value))
        return answer


class Node:
    """Give an event on each call and answer the requests that `answers` names."""

    def __init__(self, idle, answers, seconds):
        serialize_arrow(None)  # The first call is slow, so make it before the run starts.
        self.idle, self.answers, self.end = idle, answers, time.time() + seconds
        self.sent, self.requests, self.replies = [], [], []
        self.tick = 0.0

    def event(self, name, value, **metadata):
        arrow, extra = serialize_arrow(value)
        return {"type": "INPUT", "id": name, "value": arrow,
                "metadata": {**extra, "_timestamp": str(time.time()), **metadata}}

    def next(self, timeout=None):
        if time.time() > self.end:
            return {"type": "STOP"}
        if self.replies:
            return self.replies.pop(0)
        if self.idle == "none":
            time.sleep(timeout)
            return None
        if self.idle == "error":
            time.sleep(timeout)
            return {"type": "ERROR", "error": "Receiver timed out"}
        # A tick comes each 5 ms. A shorter wait ends without an event.
        time.sleep(max(0.0, min(timeout, self.tick - time.time())))
        if time.time() < self.tick:
            return None
        self.tick = time.time() + 0.005
        return self.event("tick", None)

    def send_output(self, port, value, metadata=None):
        if port != "_request_out":
            self.sent.append(deserialize_arrow(value, metadata))
            return
        method = metadata["_srv_id"].split(".")[-1].split("/")[-1]
        self.requests.append(method)
        if method in self.answers:
            extra = {"_srv_error": "busy"} if self.answers[method] is None else {}
            self.replies.append(self.event("_response_in/x", self.answers[method],
                                           _srv_uuid=metadata["_srv_uuid"], **extra))


def run(monkeypatch, client, idle, answers, seconds=0.6, node=Node, clock=None, first=("tick", None)):
    node = node(idle, answers, seconds)
    monkeypatch.setattr(dora_executor.dora, "Node", lambda _: node)
    executor = dora_executor.DoraExecutor(
        "client", clock or Rate(100), input_ports=["value"], output_ports=["value"], adapters={"value": Latest()}, flow=client
    )
    if idle != "ticks":
        node.replies.append(node.event(*first))
    executor.run()
    return node


@pytest.mark.parametrize("idle", ["ticks", "none", "error"])
def test_a_call_without_an_answer_times_out(monkeypatch, idle):
    client = Client()
    node = run(monkeypatch, client, idle, {})
    assert client.seen and set(client.seen) == {"FlowError"}
    assert node.sent[0] == -1
    if idle == "ticks":
        assert len(client.seen) >= 2


@pytest.mark.parametrize("answers", [{"ask": None, "spare": Value(value=7)}, {"spare": Value(value=7)}])
def test_a_flow_that_catches_the_error_can_call_again(monkeypatch, answers):
    client = Client(retry=True)
    node = run(monkeypatch, client, "ticks", answers)
    assert client.seen[:2] == ["FlowError", 7]
    assert node.requests[:2] == ["ask", "spare"]
    assert node.sent[0] == 7


def test_the_second_call_has_its_own_timeout(monkeypatch):
    client = Client(retry=True)
    node = run(monkeypatch, client, "ticks", {"ask": None}, seconds=LIMIT * 3.5)
    assert node.requests.count("spare") >= 2
    assert client.seen.count("FlowError") >= 2 and node.sent == []


def test_an_answer_in_time_is_used(monkeypatch):
    client = Client()
    node = run(monkeypatch, client, "ticks", {"ask": Value(value=5)}, seconds=0.2)
    assert set(client.seen) == {5} and set(node.sent) == {5}


@pytest.mark.parametrize("queued, work", [(0, 0), (50, 0), (12, 0.05)])
def test_an_answer_that_already_waits_is_not_a_timeout(monkeypatch, queued, work):
    """The request is slow to send, and other events wait in front of its answer."""
    client = Client()

    class Slow(Node):
        def send_output(self, port, value, metadata=None):
            if port == "_request_out" and not self.requests:
                time.sleep(2 * LIMIT)
                self.replies += [self.event("tick", None) for _ in range(queued)]
            super().send_output(port, value, metadata)

        def next(self, timeout=None):
            if self.requests and self.replies and not self.waited:
                self.waited = True
                time.sleep(1.5 * LIMIT)  # A service handler of this node is busy.
            if self.requests and self.replies:
                time.sleep(work)  # Each event takes time to decode or to handle.
            return super().next(timeout)

        waited = False

    run(monkeypatch, client, "none", {"ask": Value(value=5)}, seconds=2.0, node=Slow)
    assert client.seen[0] == 5


def test_an_input_that_came_during_the_call_starts_a_step(monkeypatch):
    client = Asks()

    class Two(Node):
        def send_output(self, port, value, metadata=None):
            if port == "_request_out" and not self.requests:
                self.replies.append(self.event("value", 2))
            super().send_output(port, value, metadata)

    run(monkeypatch, client, "none", {"ask": Value(value=9)}, node=Two, clock=Trigger("value"), first=("value", 1))
    assert client.seen == [(1, 9), (2, 9)]


class TickDuringCall(Node):
    """While the first call waits, a tick (and an input) come, and then the answer."""

    names = ["tick"]

    def send_output(self, port, value, metadata=None):
        if port == "_request_out" and not self.requests:
            for name in self.names:
                later = {"_timestamp": str(time.time() + 0.02)} if name == "tick" else {}
                self.replies.append(self.event(name, 2 if name == "value" else None, **later))
        super().send_output(port, value, metadata)


def test_a_tick_that_came_during_the_call_starts_no_step_between_two_ticks(monkeypatch):
    node = run(monkeypatch, Client(), "none", {"ask": Value(value=5)}, node=TickDuringCall)
    assert node.sent == [5] and node.requests == ["ask"]


def test_the_next_tick_starts_one_step(monkeypatch):
    class Next(TickDuringCall):
        def send_output(self, port, value, metadata=None):
            super().send_output(port, value, metadata)
            if port != "_request_out" and len(self.sent) == 1:
                self.replies.append(self.event("tick", None, _timestamp=str(time.time() + 0.04)))

    node = run(monkeypatch, Client(), "none", {"ask": Value(value=5)}, node=Next)
    assert node.sent == [5, 5] and node.requests == ["ask", "ask"]


def test_an_input_starts_a_step_at_once_also_if_a_tick_waits(monkeypatch):
    class Both(TickDuringCall):
        names = ["tick", "value"]

    client = Asks()
    run(monkeypatch, client, "none", {"ask": Value(value=9)}, node=Both,
        clock=Hybrid(100, trigger=["value"]), first=("value", 1))
    assert client.seen == [(1, 9), (2, 9)]


@pytest.mark.parametrize("work", [0.0, 0.02])
def test_a_call_times_out_also_if_the_node_never_waits(monkeypatch, work):
    class Busy(Node):
        def next(self, timeout=None):
            self.tick = 0.0  # The next event is always there.
            time.sleep(work)
            return super().next(timeout)

    client = Client()
    run(monkeypatch, client, "ticks", {}, seconds=LIMIT + 1.5, node=Busy)
    assert client.seen == ["FlowError"]


@pytest.mark.parametrize("limit", [0.0, 0.05])
def test_a_node_that_always_has_an_input_takes_an_answer_from_shortly_after_the_timeout(monkeypatch, limit):
    class Late(Node):
        due = None

        def send_output(self, port, value, metadata=None):
            if port == "_request_out" and self.due is None:
                self.due, self.uuid = time.time() + limit + 0.1, metadata["_srv_uuid"]

        def next(self, timeout=None):
            self.tick = 0.0  # The next event is always there.
            if self.due is not None and time.time() > self.due:
                self.due = math.inf
                return self.event("_response_in/x", Value(value=8), _srv_uuid=self.uuid)
            time.sleep(0.001)
            return super().next(timeout)

    monkeypatch.setitem(globals(), "LIMIT", limit)
    client = Client()
    run(monkeypatch, client, "ticks", {}, seconds=0.5, node=Late)
    assert client.seen == [8]


@pytest.mark.parametrize("answers, seen", [({"ask": Value(value=5)}, 5), ({}, "FlowError")])
@pytest.mark.parametrize("work", [0.95 * LIMIT, 1.2 * LIMIT])
def test_an_answer_that_comes_out_slowly_after_a_long_handler_is_used(monkeypatch, work, answers, seen):
    """On a loaded computer, a waiting event needs longer to come out than the node's shortest wait."""

    class Both(Client):
        @handle_service
        def own(self, request: Value) -> Value:
            time.sleep(work)
            return request

    class Loaded(Node):
        ready = 0.0

        def send_output(self, port, value, metadata=None):
            if port == "_request_out" and not self.requests:
                service = Both.own.descriptor.service_id
                self.replies.append(self.event("_request_in/x", Value(value=1), _srv_uuid="1", _srv_id=service))
            super().send_output(port, value, metadata)
            if port == "_response_out":
                self.ready = time.time() + 0.04

        def next(self, timeout=None):
            left = self.ready - time.time()
            if left > 0:
                time.sleep(min(timeout, left))
                if timeout < left:
                    return None
            return super().next(timeout)

    client = Both()
    run(monkeypatch, client, "none", answers, node=Loaded)
    assert client.seen == [seen]


def test_slow_handlers_in_front_of_the_answer_make_no_timeout(monkeypatch):
    class Both(Client):
        @handle_service
        def own(self, request: Value) -> Value:
            self.seen.append("own")
            time.sleep(1.2)
            return request

    class Asked(Node):
        def send_output(self, port, value, metadata=None):
            if port == "_request_out" and not self.requests:
                service = Both.own.descriptor.service_id
                self.replies += [self.event("_request_in/x", Value(value=n), _srv_uuid=str(n), _srv_id=service)
                                 for n in range(3)]
            super().send_output(port, value, metadata)

    client = Both()
    node = run(monkeypatch, client, "none", {"ask": Value(value=5)}, seconds=4.5, node=Asked)
    assert client.seen == ["own", 5, "own", "own"]
    assert len(node.sent) == 4
