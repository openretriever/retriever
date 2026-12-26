# SPDX-License-Identifier: Apache-2.0
"""Synchronized finds a match when one input runs ahead, for every edge policy."""

import logging
from queue import Queue

import pytest

from retriever.flow import Events, Flow, Hold, Latest, Pipeline, Prev, Rate, Window, io
from retriever.flow.adapter import Exact
from retriever.flow.clock import Synchronized
from retriever.flow.types import TimedBuffer
from retriever.rt.backend.multiprocessing import engine as mp_engine
from retriever.rt.backend.multiprocessing import scheduler as mp_scheduler


@io
class Frame:
    id: int = 0


@io
class Pair:
    left: int = 0
    right: int = 0
    side: int = 0


class Camera(Flow[None, Frame]):
    def step(self, _):
        return Frame(id=1)


class Join(Flow[Pair, Frame]):
    def step(self, pair):
        return Frame(id=pair.left)


class Runner:
    """Feed the inputs that a backend builds for the join and run its scheduler."""

    def __init__(self, backend, sync, monkeypatch, side=None):
        with Pipeline() as pipe:
            left, right, extra = ((Camera() @ Rate(20)).named(n) for n in "abc")
            join = (Join() @ Synchronized("left", "right")).named("join")
            left.then(join, sync=sync(), map={"id": "left"})
            right.then(join, sync=sync(), map={"id": "right"})
            extra.then(join, sync=Latest(), map={"id": "side"})
        ir = pipe.validate()
        self.adapters = {
            e.destination.port: e.instantiate_adapter() for e in ir.edges
        }
        self.backend = backend
        clock = Synchronized("left", "right")
        if backend == "dora":
            pytest.importorskip("dora")
            pytest.importorskip("pyarrow")
            from retriever.rt.backend.dora.executor import DoraExecutor
            from retriever.rt.backend.dora.scheduler import DoraScheduler

            self.inputs = {
                port: DoraExecutor._create_subscriber(port, adapter, clock)
                for port, adapter in self.adapters.items()
            }
            self.scheduler = DoraScheduler(clock)
        else:
            # Queues without a process, so that the test does not wait for one.
            monkeypatch.setattr(mp_engine.MP_CTX, "Queue", lambda maxsize=0: Queue())
            monkeypatch.setattr(mp_scheduler, "connection_wait", lambda *a, **k: [])
            engine = mp_engine.MPEngine(ir)
            engine._create_channels()
            self.inputs = {
                e.destination.port: engine.channels[e.id] for e in ir.edges
            }
            self.scheduler = mp_scheduler.MPScheduler(clock)

    def put(self, port, stamp, value):
        if self.backend == "dora":
            from retriever.rt.backend.dora.serde import serialize_arrow

            arrow, meta = serialize_arrow(value)
            meta["_timestamp"] = str(stamp)
            self.inputs[port].add_event({"value": arrow, "metadata": meta})
        else:
            self.inputs[port].queue.put((stamp, value))

    def poll(self):
        """Run every execution that is due and return what the join reads."""
        out = []
        while (result := self.scheduler.next(self.inputs)).should_execute:
            out.append((result.now, *(self.read(p, result.now) for p in ("left", "right"))))
        return out

    def read(self, port, now):
        return self.inputs[port].sample(self.adapters[port], now=now)


POLICIES = {
    "latest": Latest,
    "hold": Hold,
    "exact": Exact,
    "window": lambda: Window(4, 0.5),
}


@pytest.fixture(params=["multiprocessing", "dora"])
def backend(request):
    return request.param


@pytest.mark.parametrize("sync", POLICIES.values(), ids=POLICIES)
@pytest.mark.parametrize("ahead", [0, 1, 2, 9, 11, 50])
def test_a_lagging_branch_matches_every_frame(backend, sync, ahead, monkeypatch):
    run = Runner(backend, sync, monkeypatch)
    for k in range(ahead):
        run.put("left", float(k), k)
    seen = []
    for k in range(30):
        run.put("left", float(k + ahead), k + ahead)
        seen += run.poll() if ahead else []
        run.put("right", float(k), 100 + k)
        seen += run.poll()
    assert seen == [(float(k), k, 100 + k) for k in range(30)]


@pytest.mark.parametrize("sync", [Latest, Hold])
def test_a_slow_join_still_jumps_to_the_newest_match(backend, sync, monkeypatch):
    run = Runner(backend, sync, monkeypatch)
    for k in range(8):
        run.put("left", float(k), k)
        if k < 6:
            run.put("right", float(k), 100 + k)
    if backend == "multiprocessing":
        run.inputs["left"].drain(), run.inputs["right"].drain()
    assert run.poll() == [(5.0, 5, 105)]


def test_the_buffer_size_of_the_edge_bounds_the_waiting_matches(backend, monkeypatch):
    run = Runner(backend, lambda: Exact(buffer_size=3), monkeypatch)
    for k in range(8):
        run.put("left", float(k), k)
        run.put("right", float(k), 100 + k)
    assert [now for now, *_ in run.poll()] == [5.0, 6.0, 7.0]


def test_an_adapter_sees_no_more_records_than_its_buffer_size(backend, monkeypatch):
    run = Runner(backend, lambda: Events(3), monkeypatch)
    for k in range(9):
        run.put("left", float(k), k)
    run.put("right", 6.0, 106)
    ((now, left, right),) = run.poll()
    assert now == 6.0
    assert list(left) == [(4.0, 4), (5.0, 5), (6.0, 6)]
    assert list(right) == [(6.0, 106)]


def test_prev_reads_the_record_before_the_match(backend, monkeypatch):
    run = Runner(backend, lambda: Prev(initial=-1), monkeypatch)
    for k in range(6):
        run.put("left", float(k), k)
    seen = []
    for k in range(3):
        run.put("right", float(k), 100 + k)
        seen += run.poll()
    assert seen == [(0.0, -1, -1), (1.0, 0, 100), (2.0, 1, 101)]


def test_used_records_are_released(backend, monkeypatch):
    run = Runner(backend, Latest, monkeypatch)
    for k in range(100):
        run.put("left", float(k), k)
        run.put("right", float(k), k)
        run.poll()
        assert len(run.inputs["left"].get_all()) == 1


def test_inputs_that_never_match_stay_bounded_and_warn_once(backend, monkeypatch, caplog):
    run = Runner(backend, Latest, monkeypatch)
    with caplog.at_level(logging.WARNING):
        for k in range(600):
            run.put("left", float(k), k)
            run.put("right", k + 0.5, k)
            assert not run.poll()
    assert len(run.inputs["left"].get_all()) == 258
    texts = [r.getMessage() for r in caplog.records if "shared timestamp" in r.getMessage()]
    assert len(texts) == 1
    assert "'left', 'right'" in texts[0]


def test_one_fast_input_does_not_warn(backend, monkeypatch, caplog):
    run = Runner(backend, Latest, monkeypatch)
    seen = []
    with caplog.at_level(logging.WARNING):
        for k in range(3000):
            run.put("left", k / 1000, k)
            if k % 300 == 0:
                run.put("right", k / 1000, k)
            seen += run.poll()
    assert [left for _, left, _ in seen] == list(range(0, 3000, 300))
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


@pytest.mark.parametrize("ahead", [0, 100, 255])
@pytest.mark.parametrize("size", [3, 256, 300])
def test_a_long_window_keeps_its_length(backend, size, ahead, monkeypatch, caplog):
    run = Runner(backend, lambda: Events(size), monkeypatch)
    for k in range(ahead):
        run.put("left", float(k), k)
    seen = []
    with caplog.at_level(logging.WARNING):
        for k in range(700):
            run.put("left", float(k + ahead), k + ahead)
            seen += run.poll()
            run.put("right", float(k), k)
            seen += run.poll()
    assert len(seen) == 700
    for now, left, right in seen:
        first = max(0, int(now) - size + 1)
        assert [v for _, v in left] == [v for _, v in right] == list(range(first, int(now) + 1))
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


def test_other_inputs_keep_the_history_of_their_edge(backend, monkeypatch):
    run = Runner(backend, Latest, monkeypatch)
    for k in range(5):
        run.put("side", float(k), k)
    if backend == "multiprocessing":
        run.inputs["side"].drain()
    assert list(run.inputs["side"].get_all()) == [(4.0, 4)]


@pytest.mark.parametrize("now", [float("nan"), float("inf"), float("-inf")])
@pytest.mark.parametrize("backend", ["multiprocessing", "dora"])
def test_an_invalid_time_releases_no_record(backend, now, monkeypatch):
    runner = Runner(backend, Latest, monkeypatch)
    for i in range(257):
        runner.put("left", float(i), i)
    runner.poll()
    with pytest.raises(ValueError, match="finite"):
        runner.read("left", now)
    assert len(runner.inputs["left"].get_all()) == 257
    runner.put("right", 0.0, 1)
    assert runner.poll() == [(0.0, 0, 1)]


@pytest.mark.parametrize("sync, value", [(Latest, 99), (lambda: Prev(2, initial=-1), ValueError)])
def test_a_read_without_a_time_releases_no_record(backend, sync, value, monkeypatch):
    runner = Runner(backend, sync, monkeypatch)
    for i in range(100):
        runner.put("left", float(i), i)
    runner.poll()
    if value is ValueError:
        with pytest.raises(ValueError):
            runner.read("left", None)
    else:
        assert runner.read("left", None) == value
    assert len(runner.inputs["left"].get_all()) == 100


@pytest.mark.parametrize("sync, size, ahead", [
    (lambda: Window(10, 9.5, "mean"), 10, 256), (lambda: Events(10), 10, 250),
    (lambda: Prev(2, initial=-1), 2, 256), (lambda: Events(300), 300, 0),
])
def test_waiting_matches_read_their_whole_history(backend, sync, size, ahead, monkeypatch):
    runner, adapter = Runner(backend, sync, monkeypatch), sync()
    for i in range(ahead):
        runner.put("left", float(i), i)
    ran = 0
    for start in range(0, 600, size):
        for i in range(start, start + size):
            runner.put("left", float(i + ahead), i + ahead)
            runner.put("right", float(i), i)
        for now, left, _ in runner.poll():
            history = [(float(i), i) for i in range(max(0, int(now) - size + 1), int(now) + 1)]
            assert left == adapter.sample(TimedBuffer(history), now=now)
            ran += 1
    assert ran == 600
