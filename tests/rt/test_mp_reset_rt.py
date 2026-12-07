"""MP reset clears queued, buffered, and arrival state (#7)."""

from __future__ import annotations

from queue import Queue

from retriever.flow import Rate, Trigger
from retriever.rt.backend.multiprocessing.channel import MPChannel
from retriever.rt.backend.multiprocessing.executor import MPExecutor


def _executor(channel: MPChannel, clock=None) -> MPExecutor:
    return MPExecutor("sink", clock or Rate(hz=1), inputs={"value": channel})


def test_purge_drops_queued_only_record():
    queue = Queue()
    channel = MPChannel(queue, buffer_size=4)
    queue.put((1.0, "queued"))

    assert channel.purge() == 1
    assert queue.empty()
    assert channel.get_all() == []


def test_purge_drops_buffered_only_record():
    queue = Queue()
    channel = MPChannel(queue, buffer_size=4)
    queue.put((1.0, "buffered"))
    channel.drain()
    assert queue.empty() and len(channel.get_all()) == 1

    assert channel.purge() == 1
    assert channel.get_all() == []
    assert not channel.new_arrival()


def test_purge_drops_fan_in_queues():
    first, second = Queue(), Queue()
    channel = MPChannel(first, buffer_size=4)
    channel.add_queue(second)
    first.put((1.0, "a"))
    second.put((2.0, "b"))
    second.put((3.0, "c"))

    assert channel.purge() == 3
    assert first.empty() and second.empty()


def test_reset_clears_queued_and_buffered_records():
    queue = Queue()
    channel = MPChannel(queue, buffer_size=4)
    executor = _executor(channel)
    queue.put((1.0, "buffered"))
    channel.drain()
    queue.put((2.0, "queued"))

    executor._clear_input_queues()

    assert queue.empty()
    assert channel.get_all() == []
    executor._clear_input_queues()  # repeat reset is safe


def test_reset_prevents_stale_trigger():
    queue = Queue()
    channel = MPChannel(queue, buffer_size=4)
    executor = _executor(channel, Trigger("value"))
    queue.put((1.0, "stale"))
    channel.drain()

    executor._clear_input_queues()

    result = executor.scheduler._check_arrival(executor.inputs, ["value"])
    assert not result.should_execute
