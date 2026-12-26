# SPDX-License-Identifier: Apache-2.0
"""A failed start or an interrupted stop() leaves nothing running."""

import shutil
import subprocess
import sys
import time
from types import SimpleNamespace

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


@pytest.fixture
def dora(monkeypatch):
    pytest.importorskip("dora")
    pytest.importorskip("pyarrow")
    from retriever.rt.backend.dora.engine import DoraEngine

    commands = []

    def built(fail=None, **config):
        def run(command, **_):
            commands.append(" ".join(command[1:2]))
            code = int(command[1] == fail)
            return subprocess.CompletedProcess(command, code, "", "refused" if code else "")

        monkeypatch.setattr(subprocess, "run", run)
        engine = DoraEngine(graph(), {"init_delay": 0, **config})
        engine.build()
        return engine, commands

    return built


@pytest.mark.parametrize("option", ["dora_fresh", "dora_destroy", None])
def test_dora_stops_the_runtime_only_if_the_config_says_so(dora, option):
    engine, commands = dora(fail="start", **({option: True} if option else {}))
    with pytest.raises(RuntimeError, match="dora start failed"):
        engine.start()
    after = commands[commands.index("start") + 1 :]
    assert after == (["destroy"] if option else [])
    assert engine.get_yaml_path().exists() and not engine._running


def fails():
    raise ValueError("window closed")


def runs_in_main_thread(engine):
    engine.executors = []
    engine.main_thread_runners = [SimpleNamespace(name="window", run=fails)]


def second_worker_cannot_start(engine):
    first = SimpleNamespace(name="a", pid=1, start=lambda: None, is_alive=lambda: False, join=lambda **_: None)
    engine.executors = [first, SimpleNamespace(name="b", pid=None, start=fails)]


@pytest.mark.parametrize("option", ["dora_fresh", "dora_destroy", None])
@pytest.mark.parametrize("failure", [runs_in_main_thread, second_worker_cannot_start])
def test_an_error_after_a_worker_ran_leaves_no_runtime_and_no_files(dora, failure, option):
    engine, commands = dora(**({option: True} if option else {}))
    failure(engine)
    with pytest.raises(ValueError, match="window closed"):
        engine.start()
    after = ["stop", "destroy"] if option else ["stop"]
    assert commands[commands.index("start") + 1 :] == after
    assert not engine.get_yaml_path().parent.exists()
    engine.stop()
    assert commands[commands.index("start") + 1 :] == after


@pytest.mark.parametrize("option", ["keep_yaml", "yaml_dir"])
def test_an_error_after_a_worker_ran_keeps_the_files_that_the_user_wants(dora, tmp_path, option):
    engine, _ = dora(**{option: str(tmp_path)})
    runs_in_main_thread(engine)
    with pytest.raises(ValueError, match="window closed"):
        engine.start()
    assert engine.get_yaml_path().exists()


def test_dora_stops_the_dataflow_and_the_workers_if_a_worker_cannot_start(dora):
    engine, commands = dora()
    events = []
    first, second = engine.executors
    for executor, action in ((first, lambda: events.append("start")), (second, refuse(BlockingIOError("limit")))):
        executor.start = action
    with pytest.raises(BlockingIOError):
        engine.start()
    assert events == ["start"]
    assert commands[-1] == "stop"


def test_a_failed_cleanup_does_not_hide_the_first_error(monkeypatch):
    engine = MPEngine(graph(), {})
    engine.build()
    monkeypatch.setattr(engine.executors[0], "start", refuse(BlockingIOError("limit")))
    monkeypatch.setattr(mp_engine, "stop_executors", lambda *_: refuse(OSError("cleanup"))())
    with pytest.raises(BlockingIOError, match="limit"):
        engine.start()


def test_a_failed_dora_start_keeps_the_folder_of_the_user(dora, tmp_path):
    (tmp_path / "results.csv").write_text("keep")
    engine, _ = dora(fail="start", yaml_dir=str(tmp_path))
    with pytest.raises(RuntimeError, match="dora start failed"):
        engine.start()
    assert (tmp_path / "results.csv").read_text() == "keep"


def test_dora_can_start_after_a_failed_start(dora, monkeypatch):
    engine, commands = dora(fail="start")
    with pytest.raises(RuntimeError, match="dora start failed"):
        engine.start()

    def works(command, **options):
        if command[1] == "start":
            assert engine.get_yaml_path().exists()
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(subprocess, "run", works)
    started = []
    for executor in engine.executors:
        executor.start = lambda: started.append("start")
    engine.start()
    assert started == ["start", "start"] and engine._running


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


@pytest.mark.parametrize("backend", ["multiprocessing", "dora"])
def test_an_interrupted_cleanup_can_be_finished(backend, dora, monkeypatch):
    if backend == "dora":
        engine, commands = dora()
    else:
        engine, commands = MPEngine(graph(), {}), []
        engine.build()
    module = sys.modules[type(engine).__module__]
    engine.executors[0].start = lambda: None
    engine.executors[1].start = refuse(BlockingIOError("limit"))
    calls = []

    def interrupted_once(executors, **_):
        calls.append(len(executors))
        if len(calls) == 1:
            raise KeyboardInterrupt

    monkeypatch.setattr(module, "stop_executors", interrupted_once)
    with pytest.raises(KeyboardInterrupt):
        engine.start()
    engine.stop()
    engine.stop()
    assert calls == [2, 2]
    assert backend != "dora" or commands[-1] == "stop"


STEPS = ["workers", "stop", "destroy", "files"]


@pytest.fixture
def interrupted_dora(dora, monkeypatch):
    """A Dora engine that the user interrupts once, before or after one step of the cleanup."""

    def built(step, moment, **config):
        engine, _ = dora(dora_destroy=True, **config)
        done, waiting = [], [step]

        def watched(name, work, *args, **options):
            interrupt = name in waiting
            if interrupt:
                waiting.remove(name)
            if not (interrupt and moment == "before"):
                result = work(*args, **options)
                done.append(name)
            if interrupt:
                raise KeyboardInterrupt
            return result

        run, remove = subprocess.run, shutil.rmtree
        module = sys.modules[type(engine).__module__]
        monkeypatch.setattr(module, "stop_executors", lambda *_: watched("workers", lambda: None))
        monkeypatch.setattr(subprocess, "run", lambda command, **options: watched(command[1], run, command, **options))
        monkeypatch.setattr(shutil, "rmtree", lambda *args, **options: watched("files", remove, *args, **options))
        for executor in engine.executors:
            executor.start = lambda: None
        return engine, done

    return built


@pytest.mark.parametrize("moment", ["before", "after"])
@pytest.mark.parametrize("step", STEPS)
def test_an_interrupted_dora_stop_can_be_finished(interrupted_dora, step, moment):
    engine, done = interrupted_dora(step, moment)
    engine.start()
    with pytest.raises(KeyboardInterrupt):
        engine.stop()
    engine.stop()
    assert set(STEPS) <= set(done)
    assert not engine.get_yaml_path().parent.exists()
    count = len(done)
    engine.stop()
    assert len(done) == count


@pytest.mark.parametrize("own_folder", [False, True])
@pytest.mark.parametrize("step", STEPS[:3])
def test_an_interrupted_cleanup_of_a_failed_dora_start_can_be_finished(interrupted_dora, tmp_path, step, own_folder):
    engine, done = interrupted_dora(step, "before", **({"yaml_dir": str(tmp_path)} if own_folder else {}))
    runs_in_main_thread(engine)
    with pytest.raises(KeyboardInterrupt):
        engine.start()
    engine.stop()
    assert set(STEPS[:3]) <= set(done)
    assert engine.get_yaml_path().exists() == own_folder
    count = len(done)
    engine.stop()
    assert len(done) == count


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


def refuse_join(timeout=None):
    raise KeyboardInterrupt
