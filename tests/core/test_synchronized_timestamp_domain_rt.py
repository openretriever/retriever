"""Synchronized logical timestamps must survive scheduling and native MP execution."""

from queue import Queue

import pytest

from retriever.flow import Flow, Latest, io
from retriever.flow.clock import Synchronized
from retriever.rt.backend.dora.scheduler import DoraScheduler
from retriever.rt.backend.multiprocessing.channel import MPChannel
from retriever.rt.backend.multiprocessing.executor import MPExecutor
from retriever.rt.backend.multiprocessing.mp_context import MP_CTX
from retriever.rt.backend.multiprocessing.scheduler import MPScheduler


@pytest.fixture(params=[MPScheduler, DoraScheduler], ids=["multiprocessing", "dora"])
def scheduler(request, monkeypatch):
    from retriever.rt.backend.multiprocessing import scheduler as module

    # Unit dispatch uses in-memory queues; there is no transport to wait for.
    monkeypatch.setattr(module, "connection_wait", lambda *args, **kwargs: [])
    return request.param(Synchronized("left", "right"))


def channel(timestamps):
    queue = Queue()
    for index, stamp in enumerate(timestamps):
        queue.put((stamp, index))
    result = MPChannel(queue, buffer_size=32)
    result.drain()
    return result


@pytest.mark.parametrize("first", [-2.5, 0.0, 4.25])
def test_first_matching_timestamp_has_no_zero_lower_bound(scheduler, first):
    inputs = {field: channel([first]) for field in ("left", "right")}
    result = scheduler.next(inputs)
    assert result.should_execute
    assert result.now == first
    assert result.fields_to_sample == ["left", "right"]
    assert not scheduler.next(inputs).should_execute


@pytest.mark.parametrize("origin", [-100.25, 0.0, 100.25])
def test_translation_preserves_order_and_late_record_suppression(scheduler, origin):
    stamps = [origin + value for value in (0.0, 0.5, 2.0)]
    inputs = {
        "left": channel([stamps[2], stamps[0], stamps[1], stamps[0]]),
        "right": channel([stamps[1], stamps[2], stamps[0]]),
    }
    observed = []
    for _ in stamps:
        result = scheduler.next(inputs)
        assert result.should_execute
        observed.append(result.now)
    assert observed == stamps
    assert not scheduler.next(inputs).should_execute

    # Replacing both input buffers with late data cannot execute it again.
    late = {field: channel([origin - 1, stamps[1], stamps[2]]) for field in inputs}
    assert not scheduler.next(late).should_execute


def test_nonmatching_data_does_not_initialize_a_timestamp_floor(scheduler):
    inputs = {"left": channel([-3.0]), "right": channel([-2.0])}
    assert not scheduler.next(inputs).should_execute
    inputs["right"] = channel([-3.0])
    result = scheduler.next(inputs)
    assert result.should_execute
    assert result.now == -3.0


@io
class Pair:
    left: int
    right: int


@io
class Value:
    value: int


class EncodePair(Flow[Pair, Value]):
    def step(self, inputs):
        return Value(value=1000 * inputs.left + inputs.right)


@pytest.mark.parametrize("origin", [-2.5, 0.0, 4.25])
def test_native_mp_worker_preserves_timestamps_and_sampled_values(origin):
    stamps = [origin + offset for offset in (0.0, 1.0, 3.0)]
    queues = {field: MP_CTX.Queue() for field in ("left", "right", "output")}
    inputs = {
        field: MPChannel(queues[field], buffer_size=16) for field in ("left", "right")
    }
    worker = MPExecutor(
        "synchronized-domain",
        Synchronized("left", "right"),
        inputs=inputs,
        outputs={"value": [MPChannel(queues["output"], buffer_size=16)]},
        adapters={field: Latest() for field in inputs},
        flow=EncodePair(),
    )
    observed = []
    try:
        worker.start()
        for index, stamp in enumerate(stamps):
            queues["left"].put((stamp, 10 + index))
            queues["right"].put((stamp, 100 + index))
        # The positive final marker is reached on both original and fixed code.
        # A timeout is a bounded test failure, never a real-time guarantee.
        while len(observed) < len(stamps):
            item = queues["output"].get(timeout=5)
            observed.append(item)
            if item[0] == stamps[-1]:
                break
    finally:
        worker.stop()
        worker.join(timeout=5)
        if worker.is_alive():
            worker.terminate()
            worker.join(timeout=5)
        for queue in queues.values():
            queue.close()
            queue.join_thread()
    assert worker.exitcode == 0
    expected = [
        (stamp, 1000 * (10 + index) + 100 + index) for index, stamp in enumerate(stamps)
    ]
    assert observed == expected


@pytest.mark.parametrize(
    "fields", [("left",), ("left", "right")], ids=["single", "pair"]
)
@pytest.mark.parametrize(
    "invalid",
    [float("nan"), float("inf"), float("-inf")],
    ids=["nan", "inf", "minus_inf"],
)
def test_nonfinite_candidates_do_not_advance_execution(scheduler, fields, invalid):
    scheduler = type(scheduler)(Synchronized(*fields))
    invalid_inputs = {field: channel([invalid]) for field in fields}
    first = scheduler.next(invalid_inputs)
    valid_inputs = {field: channel([-1.0, 0.0, 1.0]) for field in fields}
    recovered = scheduler.next(valid_inputs)
    assert not first.should_execute
    assert recovered.should_execute and recovered.now == -1.0
    for stamp in (0.0, 1.0):
        result = scheduler.next(valid_inputs)
        assert result.should_execute and result.now == stamp
    assert not scheduler.next(invalid_inputs).should_execute
    later = scheduler.next({field: channel([2.0]) for field in fields})
    assert later.should_execute and later.now == 2.0


@io
class Single:
    left: int


class EchoLeft(Flow[Single, Value]):
    def step(self, inputs):
        return Value(value=inputs.left)


@pytest.mark.parametrize(
    "invalid",
    [float("nan"), float("inf"), float("-inf")],
    ids=["nan", "inf", "minus_inf"],
)
def test_native_mp_worker_ignores_nonfinite_candidates(invalid):
    source, output = MP_CTX.Queue(), MP_CTX.Queue()
    worker = MPExecutor(
        "finite-domain",
        Synchronized("left"),
        inputs={"left": MPChannel(source, buffer_size=16)},
        outputs={"value": [MPChannel(output, buffer_size=16)]},
        adapters={"left": Latest()},
        flow=EchoLeft(),
    )
    expected = [(-0.5, 17), (0.0, 23), (1.5, 31)]
    observed = []
    try:
        source.put((invalid, 999))
        for item in expected:
            source.put(item)
        worker.start()
        while len(observed) < len(expected) + 1:
            item = output.get(timeout=5)
            observed.append(item)
            if item[0] == expected[-1][0]:
                break
    finally:
        worker.stop()
        worker.join(timeout=5)
        if worker.is_alive():
            worker.terminate()
            worker.join(timeout=5)
        for queue in (source, output):
            queue.close()
            queue.join_thread()
    assert worker.exitcode == 0
    assert observed == expected
