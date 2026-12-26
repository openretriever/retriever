# SPDX-License-Identifier: Apache-2.0
"""A failed start or an interrupted stop() leaves no worker on the multiprocessing backend."""

import time

import pytest

from retriever.flow import Flow, Latest, Pipeline, Rate, io
from retriever.rt.backend.multiprocessing import engine as mp_engine
from retriever.rt.backend.multiprocessing.engine import MPEngine


@io
class Value:
    value: int = 0


class Source(Flow[None, Value]):
    def step(self, _):
        return Value(value=1)


class Sink(Flow[Value, None]):
    def step(self, inputs):
        return None


def graph():
    with Pipeline("failed_start") as pipe:
        pipe.connect((Source() @ Rate(20)).named("a"), (Sink() @ Rate(20)).named("b"), sync=Latest())
        return pipe.validate()


def refuse(error):
    def start():
        raise error

    return start


@pytest.mark.parametrize("error", [BlockingIOError("process limit"), KeyboardInterrupt()], ids=["limit", "interrupt"])
@pytest.mark.parametrize("failing", [0, 1])
def test_multiprocessing_stops_the_workers_that_already_run(failing, error, monkeypatch):
    engine = MPEngine(graph(), {})
    engine.build()
    monkeypatch.setattr(engine.executors[failing], "start", refuse(error))
    try:
        with pytest.raises(type(error)):
            engine.start()
        assert not engine.is_alive()
        began = time.monotonic()
        engine.stop()
        assert time.monotonic() - began < 1.0
    finally:
        for executor in engine.executors:
            if executor.pid is not None and executor.is_alive():
                executor.terminate()
                executor.join()


def test_a_good_start_still_runs_and_stops():
    engine = MPEngine(graph(), {})
    engine.build()
    engine.start()
    assert engine.is_alive()
    engine.stop()
    assert not engine.is_alive()


def test_a_failed_cleanup_does_not_hide_the_first_error(monkeypatch):
    engine = MPEngine(graph(), {})
    engine.build()
    monkeypatch.setattr(engine.executors[0], "start", refuse(BlockingIOError("limit")))
    monkeypatch.setattr(mp_engine, "stop_executors", lambda *_, **__: refuse(OSError("cleanup"))())
    with pytest.raises(BlockingIOError, match="limit"):
        engine.start()


def test_a_stop_during_the_start_can_be_repeated():
    engine = MPEngine(graph(), {})
    engine.build()
    second = engine.executors[1]
    start = second.start

    def stopped_meanwhile():
        engine.stop()
        start()

    second.start = stopped_meanwhile
    try:
        engine.start()
        engine.stop()
        assert not engine.is_alive()
    finally:
        for executor in engine.executors:
            if executor.is_alive():
                executor.terminate()


def test_an_interrupted_cleanup_can_be_finished(monkeypatch):
    engine = MPEngine(graph(), {})
    engine.build()
    first, second = engine.executors
    second.start = refuse(BlockingIOError("limit"))
    with monkeypatch.context() as patch:
        patch.setattr(first, "join", refuse_join)
        with pytest.raises(KeyboardInterrupt):
            engine.start()
    engine.stop()
    assert not engine.is_alive() and first.exitcode == 0
    monkeypatch.setattr(mp_engine, "stop_executors", refuse(AssertionError("stopped twice")))
    engine.stop()


def test_a_new_start_does_not_hide_an_interrupted_cleanup(monkeypatch):
    engine = MPEngine(graph(), {})
    engine.build()
    first, second = engine.executors
    with monkeypatch.context() as patch:
        patch.setattr(second, "start", refuse(BlockingIOError("limit")))
        patch.setattr(first, "join", refuse_join)
        with pytest.raises(KeyboardInterrupt):
            engine.start()
    with pytest.raises(AssertionError, match="cannot start a process twice"):
        engine.start()
    assert not engine.is_alive() and not engine._running and first.exitcode == 0


def test_a_with_block_on_a_running_engine_keeps_its_workers():
    engine = MPEngine(graph(), {})
    engine.build()
    engine.start()
    workers, channels = list(engine.executors), dict(engine.channels)
    with engine:  # It calls build() and start() again.
        assert engine.executors == workers and engine.channels == channels
        assert all(worker.is_alive() for worker in workers)
    assert [worker.exitcode for worker in workers] == [0, 0]


def test_an_interrupted_multiprocessing_stop_can_be_finished(monkeypatch):
    engine = MPEngine(graph(), {})
    engine.build()
    engine.start()
    for executor in engine.executors:
        with monkeypatch.context() as patch:
            patch.setattr(executor, "join", refuse_join)
            with pytest.raises(KeyboardInterrupt):
                engine.stop()
    engine.stop()
    assert not engine.is_alive() and [e.exitcode for e in engine.executors] == [0, 0]
    monkeypatch.setattr(mp_engine, "stop_executors", refuse(AssertionError("stopped twice")))
    engine.stop()


@pytest.mark.parametrize("interrupted", ["in the block", "at the end of the block"])
def test_a_with_block_can_finish_an_interrupted_stop(interrupted, monkeypatch):
    engine = MPEngine(graph(), {})
    with monkeypatch.context() as patch, pytest.raises(KeyboardInterrupt):
        with engine:
            patch.setattr(engine.executors[0], "join", refuse_join)
            if interrupted == "in the block":
                try:
                    engine.stop()
                finally:
                    patch.undo()  # Only this stop() is interrupted. The end of the block stops again.
    if interrupted == "at the end of the block":
        assert engine._running
        engine.stop()
    assert not engine._running
    assert [e.exitcode for e in engine.executors] == [0, 0]


def refuse_join(timeout=None):
    raise KeyboardInterrupt
