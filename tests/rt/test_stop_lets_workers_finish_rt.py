# SPDX-License-Identifier: Apache-2.0
"""stop() on the multiprocessing backend lets each worker finish and is quick."""

import multiprocessing
import os
import pickle
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

from retriever.flow import Flow, Hybrid, Latest, Pipeline, Rate, io  # noqa: E402
from retriever.rt.backend._shared import stop_executors  # noqa: E402
from retriever.rt.backend.multiprocessing import scheduler as mp_scheduler  # noqa: E402
from retriever.rt.backend.multiprocessing.engine import MPEngine  # noqa: E402


@io
class Frame:
    image: np.ndarray


@io
class Frames:
    a: np.ndarray
    b: np.ndarray
    c: np.ndarray


def mark(folder, name, what):
    (Path(folder) / f"{name}.{what}").touch()


class Camera(Flow[None, Frame]):
    def __init__(self, folder, name):
        super().__init__()
        self.where = folder, name

    def init_config(self):
        return {"folder": self.where[0], "name": self.where[1]}

    def step(self, _):
        mark(*self.where, "ran")
        return Frame(image=np.zeros((480, 640, 3), np.uint8))

    def finalize(self):
        mark(*self.where, "finalized")


class Look(Flow[Frames, None]):
    def __init__(self, folder, name, seconds=0.0):
        super().__init__()
        self.where, self.seconds = (folder, name), seconds

    def init_config(self):
        return {"folder": self.where[0], "name": self.where[1], "seconds": self.seconds}

    def step(self, _):
        mark(*self.where, "ran")
        time.sleep(self.seconds)

    def finalize(self):
        mark(*self.where, "finalized")


def started(pipe, folder, names):
    """Start the engine and wait until each named flow has run once."""
    engine = MPEngine(pipe.validate(), {})
    engine.build()
    engine.start()
    end = time.monotonic() + 20
    while not all((folder / f"{n}.ran").exists() for n in names):
        assert time.monotonic() < end
        time.sleep(0.01)
    return engine


def stop(engine):
    began = time.monotonic()
    engine.stop()
    assert not engine.is_alive()
    return time.monotonic() - began, {e.name: e.exitcode for e in engine.executors}


def finalized(folder):
    return sorted(p.stem for p in folder.glob("*.finalized"))


@pytest.mark.parametrize("clock", [Rate(0.05), Hybrid(hz=0.05, trigger=["a"])], ids=["rate", "hybrid"])
def test_a_worker_that_waits_for_its_next_tick_finishes(tmp_path, clock):
    with Pipeline("slow_tick") as pipe:
        camera = (Camera(str(tmp_path), "camera") @ Rate(0.05)).named("camera")
        pipe.connect(camera, (Look(str(tmp_path), "look") @ clock).named("look"), map={"image": "a"}, sync=Latest())
    engine = MPEngine(pipe.validate(), {})
    engine.build()
    engine.start()
    time.sleep(1.5)
    seconds, codes = stop(engine)
    assert set(codes.values()) == {0} and seconds < 2.5
    assert finalized(tmp_path) == ["camera", "look"]


@pytest.mark.parametrize("cameras, pause", [(1, 0.0), (1, 0.3), (3, 0.3)])
def test_a_camera_with_unread_frames_finishes(tmp_path, cameras, pause):
    names = [f"camera{i}" for i in range(cameras)]
    with Pipeline("cameras") as pipe:
        look = (Look(str(tmp_path), "look", pause) @ Rate(3 if pause else 60)).named("look")
        for name, field in zip(names, "abc", strict=False):
            pipe.connect((Camera(str(tmp_path), name) @ Rate(30)).named(name), look, map={"image": field}, sync=Latest())
    engine = started(pipe, tmp_path, [*names, "look"])
    time.sleep(1.0)
    seconds, codes = stop(engine)
    assert set(codes.values()) == {0} and seconds < 2.5
    assert finalized(tmp_path) == sorted([*names, "look"])


class Saver:
    """A worker that needs some seconds to save its data after the stop signal."""

    pid, end, killed = 1, float("inf"), False

    def __init__(self, seconds):
        self.name, self.seconds = f"saver{seconds}", seconds

    def is_alive(self):
        return time.monotonic() < self.end and not self.killed

    def stop(self):
        self.end = time.monotonic() + self.seconds

    def join(self, timeout=float("inf")):
        while self.is_alive() and timeout > 0:
            time.sleep(0.01)
            timeout -= 0.01

    def terminate(self):
        self.killed = True


def test_each_worker_has_its_own_time_to_finish():
    savers = [Saver(0.4), Saver(0.8), Saver(30)]
    stop_executors(savers, timeout=0.6)
    assert [s.killed for s in savers] == [False, False, True]


def test_a_worker_that_never_started_does_not_block_the_others():
    saver = Saver(0.1)
    stop_executors([multiprocessing.Process(), saver], timeout=0.6)
    assert not saver.is_alive() and not saver.killed


@pytest.mark.parametrize("threads", [True, False])
def test_a_failed_start_and_a_missing_thread_leave_no_worker(tmp_path, monkeypatch, threads):
    with Pipeline("failed_start") as pipe:
        camera = (Camera(str(tmp_path), "camera") @ Rate(30)).named("camera")
        pipe.connect(camera, (Look(str(tmp_path), "look") @ Rate(3)).named("look"), map={"image": "a"}, sync=Latest())
    engine = MPEngine(pipe.validate(), {})
    engine.build()
    workers = {e.name: e for e in engine.executors}

    def fails_late():
        time.sleep(1.5)
        if not threads:
            monkeypatch.setattr(threading.Thread, "start", no_thread)
        raise OSError("process limit")

    def no_thread(_):
        raise RuntimeError("can't start new thread")

    engine.executors = [workers["camera"], workers["look"]]
    workers["look"].start = fails_late
    with pytest.raises(OSError, match="process limit"):
        engine.start()
    assert not workers["camera"].is_alive()
    if threads:
        assert workers["camera"].exitcode == 0 and finalized(tmp_path) == ["camera"]


def test_a_message_cut_off_by_a_crash_does_not_block_stop(tmp_path):
    with Pipeline("crash") as pipe:
        camera = (Camera(str(tmp_path), "camera") @ Rate(20)).named("camera")
        pipe.connect(camera, (Look(str(tmp_path), "look") @ Rate(20)).named("look"), map={"image": "a"}, sync=Latest())
    engine = started(pipe, tmp_path, ["camera", "look"])
    workers = {e.name: e for e in engine.executors}
    for name in ("look", "camera"):
        # Without its reader, the camera stays in the middle of a frame.
        workers[name].kill()
        workers[name].join()
        time.sleep(1.0)
    assert any(channel.reader.poll() for channel in engine.channels.values())
    seconds, _ = stop(engine)
    assert seconds < 2.5


def test_a_message_cut_off_by_a_crash_does_not_hold_up_another_camera(tmp_path):
    with Pipeline("crash") as pipe:
        look = (Look(str(tmp_path), "look", 60.0) @ Rate(20)).named("look")
        for name, field in (("camera0", "a"), ("camera1", "b")):
            pipe.connect((Camera(str(tmp_path), name) @ Rate(20)).named(name), look, map={"image": field}, sync=Latest())
    engine = started(pipe, tmp_path, ["camera0", "camera1", "look"])
    workers = {e.name: e for e in engine.executors}
    time.sleep(1.0)  # The first step of "look" still runs, and each camera waits in the middle of a frame.
    for name in ("look", "camera0"):
        workers[name].kill()
        workers[name].join()
    seconds, codes = stop(engine)
    assert codes["camera1"] == 0 and seconds < 2.5
    assert finalized(tmp_path) == ["camera1"]


class Marked:
    """A value that tells which process unpickles it."""

    def __init__(self, folder):
        self.folder = folder

    def __setstate__(self, state):
        mark(state["folder"], os.getpid(), "unpickled")


class MarkedCamera(Camera):
    def step(self, _):
        mark(*self.where, "ran")
        return Frame(image=Marked(self.where[0]))


def test_stop_does_not_unpickle_the_unread_messages(tmp_path):
    with Pipeline("marked") as pipe:
        look = (Look(str(tmp_path), "look", 1.5) @ Rate(20)).named("look")
        camera = (MarkedCamera(str(tmp_path), "camera") @ Rate(20)).named("camera")
        pipe.connect(camera, look, map={"image": "a"}, sync=Latest())
    engine = started(pipe, tmp_path, ["camera", "look"])
    time.sleep(0.5)
    assert any(channel.reader.poll() for channel in engine.channels.values())
    _, codes = stop(engine)
    assert set(codes.values()) == {0}
    assert not (tmp_path / f"{os.getpid()}.unpickled").exists()


@pytest.mark.parametrize("clock", [Rate(1), Hybrid(1, trigger=["value"])])
def test_a_scheduler_can_go_to_a_spawned_worker(clock):
    """Windows starts each worker with spawn, which pickles the scheduler."""
    copy = pickle.loads(pickle.dumps(mp_scheduler.MPScheduler(clock)))
    assert copy.should_stop() is False


SPAWNED = """
import multiprocessing
import time
from pathlib import Path

multiprocessing.set_start_method("spawn", force=True)

from retriever.rt.backend.multiprocessing import mp_context

mp_context.MP_CTX = multiprocessing.get_context("spawn")

from retriever.flow import Flow, Latest, Pipeline, Rate, io


@io
class Number:
    value: int


class Source(Flow[None, Number]):
    def step(self, _):
        return Number(value=7)


class Sink(Flow[Number, None]):
    def step(self, number):
        if number.value == 7:
            Path("got").touch()


if __name__ == "__main__":
    with Pipeline("spawned") as pipe:
        pipe.connect((Source() @ Rate(20)).named("source"), (Sink() @ Rate(20)).named("sink"), sync=Latest())
    engine = pipe.run(backend="multiprocessing", blocking=False)
    try:
        assert {type(e)._start_method for e in engine.executors} == {"spawn"}
        end = time.monotonic() + 60
        while not Path("got").exists():
            assert time.monotonic() < end and engine.is_alive()
            time.sleep(0.02)
    finally:
        engine.stop()
    assert [e.exitcode for e in engine.executors] == [0, 0]
    Path("stopped").touch()
"""


def test_a_pipeline_runs_and_stops_with_the_spawn_start_method(tmp_path):
    """Windows always uses spawn. The own process keeps this process on its start method."""
    (tmp_path / "spawned.py").write_text(SPAWNED)
    done = subprocess.run([sys.executable, "spawned.py"], cwd=tmp_path, capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr[-2000:]
    assert (tmp_path / "got").exists() and (tmp_path / "stopped").exists()


def test_the_rate_keeps_its_times():
    scheduler = mp_scheduler.MPScheduler(Rate(20))
    began = time.time()
    scheduler.reset()
    times = [scheduler.next({}).now for _ in range(20)]
    for k, now in enumerate(times, start=1):
        assert -0.001 < now - (scheduler.next_tick - (20 - k) * 0.05) < 0.04
    assert times[-1] - began > 0.99


@pytest.mark.parametrize("clock", [Rate(0.2), Hybrid(hz=0.2, trigger=["a"])], ids=["rate", "hybrid"])
def test_a_stop_during_the_wait_starts_no_step(clock):
    scheduler = mp_scheduler.MPScheduler(clock)
    scheduler.reset()
    if isinstance(clock, Hybrid):
        assert scheduler.next({}).should_execute  # Hybrid runs its first tick at once.
    began = time.monotonic()
    scheduler.should_stop = lambda: time.monotonic() - began > 0.25
    while not scheduler.should_stop():
        assert not scheduler.next({}).should_execute
    assert time.monotonic() - began < 1.0
