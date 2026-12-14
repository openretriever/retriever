from types import SimpleNamespace

import pytest

from retriever import RecordConfig
from retriever.flow import Flow, Latest, Pipeline, Rate, StepFlow, StepInput, StepOutput, Tick, Trigger
from retriever.registry.pipeline import build_pipeline_flow, register_pipeline
from retriever.rt import stepper
from retriever.rt.step import step_program
from retriever.sim import Binding, SimFlow, SimSample
from retriever.storage import Storage

pytest.importorskip("pyarrow")


class Box:
    epoch = 7

    def __init__(self, name="box", *, interval=.01, origin=0.):
        self.name = name
        self.interval = interval
        self.origin = origin
        self.tick = 0
        self.samples = []

    def sample(self):
        self.samples.append(self.tick)
        return SimSample(self.epoch, self.tick, self.origin + self.tick * self.interval,
                         {f"body/{self.name}/x": self.tick})

    def advance(self):
        self.tick += 1


class Plain(Flow[StepInput, None]):
    def step(self, _):
        pass


class Driver(Flow[None, StepInput]):
    n = 0

    def step(self, _):
        sample = StepInput(t=self.n / 100, columns={"x": 1})
        self.n += 1
        return sample


@pytest.mark.parametrize("entry", ["step", "active step", "record", "run"])
def test_refuses_multirate_wall_step_before_flows_execute(tmp_path, monkeypatch, entry):
    box = Box()
    with Pipeline() as pipe:
        sim = (SimFlow(box) @ Rate(10)).named("sim")
        sim.then((Plain() @ Rate(20)).named("read"), sync=Latest())
    path = tmp_path / "multirate.recorded-run"
    monkeypatch.setattr(stepper, "time", SimpleNamespace(time=lambda: 0.))

    if entry == "active step":
        pipe.step(now=0., honor_rates=True, record=path)
        assert box.samples == [0]
    before = box.tick, box.samples[:]
    try:
        with pytest.raises(ValueError, match=(
            r"^recorded-run: flows at different rates need logical time; "
            r"use run_logical\(\) or step\(dt=\.\.\.\)$"
        )):
            if entry == "step":
                pipe.step(honor_rates=True, record=path)
            elif entry == "active step":
                pipe.step(honor_rates=True)
            elif entry == "record":
                pipe.record(path, steps=1)
            else:
                from retriever.rt.logging.config import LogConfig

                pipe.run(backend="in-process", blocking=True, duration=.01, record=path,
                         log_config=LogConfig(log_dir=str(tmp_path / "logs")))
        assert (box.tick, box.samples) == before
    finally:
        pipe.close_stepper()


def test_refuses_triggered_wall_step_before_flows_execute(tmp_path):
    box = Box(interval=.1)
    with Pipeline() as pipe:
        (SimFlow(box) @ Trigger("values")).named("sim")
    pipe.inject_input("sim", "values", 1, timestamp=0.)
    try:
        with pytest.raises(ValueError, match="flows at different rates need logical time"):
            pipe.step(record=tmp_path / "trigger.recorded-run")
        assert box.samples == []
    finally:
        pipe.close_stepper()


class Work(Flow[StepInput, None]):
    def __init__(self, calls):
        self.calls = calls

    def step(self, _):
        self.calls.append(1)


class CustomRate(Rate):
    pass


FLOW_EDIT_ERROR = r"^Pipeline: cannot change flows while recording; close the recording first$"


@pytest.mark.parametrize("change", ["add rate", "add trigger", "change hz", "rate subclass", "composite leaf"])
def test_wall_recording_uses_live_clocks(tmp_path, monkeypatch, change):
    calls = []
    other_rate = Rate(10)

    @register_pipeline("wall_recording_inner", overwrite=True)
    def inner():
        with Pipeline() as child:
            (Work(calls) @ CustomRate(20)).named("work")
        return child

    with Pipeline() as pipe:
        (Work(calls) @ Rate(10)).named("initial")
        if change == "rate subclass":
            (Work(calls) @ CustomRate(20)).named("other")
        elif change == "change hz":
            (Work(calls) @ other_rate).named("other")
        elif change == "composite leaf":
            (build_pipeline_flow("wall_recording_inner") @ Rate(10)).named("group")

    path = tmp_path / "live.recorded-run"
    monkeypatch.setattr(stepper, "time", SimpleNamespace(time=iter([0., .1]).__next__))
    try:
        if change in ("rate subclass", "composite leaf"):
            with pytest.raises(ValueError, match="flows at different rates need logical time"):
                pipe.step(record=path)
        else:
            pipe.step(record=path)
            assert len(calls) == (2 if change == "change hz" else 1)
            calls.clear()
            if change == "change hz":
                other_rate.hz = 20
                with pytest.raises(ValueError, match="flows at different rates need logical time"):
                    pipe.step()
            else:
                with pytest.raises(ValueError, match=FLOW_EDIT_ERROR), pipe:
                    clock = Rate(20) if change == "add rate" else Trigger("values")
                    (Work(calls) @ clock).named("added")
        assert calls == []
    finally:
        pipe.close_stepper()


def test_wall_recording_accepts_equivalent_periodic_clocks(tmp_path, monkeypatch):
    calls = []
    with Pipeline() as pipe:
        (Work(calls) @ Rate(10)).named("rate_int")
        (Work(calls) @ Rate(10.0)).named("rate_float")
        (Work(calls) @ Tick(10.0)).named("tick")
    path = tmp_path / "single-rate.recorded-run"
    monkeypatch.setattr(stepper, "time", SimpleNamespace(time=iter([0., .1]).__next__))
    try:
        assert set(pipe.step(record=path).executed) == {"rate_int", "rate_float", "tick"}
        assert set(pipe.step().executed) == {"rate_int", "rate_float", "tick"}
    finally:
        pipe.close_stepper()
    assert len(calls) == 6
    assert Storage.open(path).times.tolist() == [0., .1]


@pytest.mark.parametrize("edit", ["add", "replace", "replace with new id"])
def test_recording_refuses_flow_edit_and_preserves_next_sim_sample(tmp_path, edit):
    box = Box(interval=.1)
    with Pipeline() as pipe:
        sim = (SimFlow(box) @ Rate(10)).named("sim")
    added = Work([]) @ Rate(10)
    path = tmp_path / "sim.recorded-run"
    try:
        pipe.step(now=0., record=path)
        active_stepper = pipe._stepper
        with pytest.raises(ValueError, match=FLOW_EDIT_ERROR):
            if edit == "add":
                with pipe:
                    (Work([]) @ Rate(10)).named("added")
            else:
                pipe.replace(sim, added, keep_id=edit == "replace")
        assert pipe.get_handles() == [sim]
        assert pipe._stepper is active_stepper
        assert sim.pipeline is pipe and added.pipeline is None
        assert pipe.step(now=.1).outputs["sim"].t == .1
    finally:
        pipe.close_stepper()
    assert box.samples == [0, 1]
    assert Storage.open(path).times.tolist() == [0., .1]
    pipe.replace(sim, added)
    assert pipe.get_handles() == [added]


@pytest.mark.parametrize("entry", ["record", "run"])
def test_active_session_refuses_registration_from_a_flow(tmp_path, entry):
    from retriever.rt.logging.config import LogConfig

    errors = []

    class Edit(Flow[None, None]):
        def step(self, _):
            with pytest.raises(ValueError, match=FLOW_EDIT_ERROR) as error, pipe:
                (Work([]) @ Rate(20)).named("added")
            errors.append(str(error.value))

    with Pipeline() as pipe:
        (Edit() @ Rate(10)).named("edit")
    path = tmp_path / "session.recorded-run"
    try:
        if entry == "record":
            pipe.record(path, steps=1, dt=.1)
        else:
            pipe.run(backend="in-process", blocking=True, duration=.01, record=path,
                     log_config=LogConfig(log_dir=str(tmp_path / "logs")))
        assert errors
        assert [h.name for h in pipe.get_handles()] == ["edit"]
        with pipe:
            (Work([]) @ Rate(10)).named("added")
    finally:
        pipe.close_stepper()


def test_recording_refuses_rename_and_preserves_registered_id(tmp_path):
    class Counter(Flow[None, StepOutput]):
        def step(self, _):
            return StepOutput(t=0., values={"value": 1})

    with Pipeline() as pipe:
        node = (Counter() @ Rate(10)).named("before")
    path = tmp_path / "rename.recorded-run"
    try:
        assert pipe.step(now=0., record=path).executed == ["before"]
        with pytest.raises(ValueError, match=FLOW_EDIT_ERROR):
            node.named("before")
        with pytest.raises(ValueError, match=FLOW_EDIT_ERROR):
            node.named("after")
        assert node.name == pipe.get_node_id(node) == "before"
        assert pipe.step(now=.1).executed == ["before"]
    finally:
        pipe.close_stepper()
    store = Storage.open(path)
    assert store["before.value"].tolist() == [1, 1]
    node.named("after")
    assert pipe.get_node_id(node) == "after"


def test_refused_connection_does_not_declare_viz_policy(tmp_path):
    with Pipeline() as pipe:
        source = (Driver() @ Rate(10)).named("source")
        sink = (Plain() @ Rate(10)).named("sink")
    try:
        pipe.step(now=0., record=tmp_path / "viz.recorded-run")
        with pytest.raises(ValueError, match=FLOW_EDIT_ERROR):
            source.then(sink, viz=True)
        assert len(pipe.get_connections()) == 0
        assert source.viz_policy is None
    finally:
        pipe.close_stepper()
    assert source.then(sink, viz=False) is sink
    assert source.viz_policy is False
    assert len(pipe.get_connections()) == 1


@pytest.mark.skip(reason="known issue: wrapper keeps a stale child stepper after child.replace()")
def test_wrapper_steps_replacement_on_child_pipeline():
    old_calls, new_calls = [], []
    with Pipeline() as child:
        old = (Work(old_calls) @ Rate(10)).named("work")
    register_pipeline("wrapper_child_replacement", overwrite=True)(lambda: child)
    with Pipeline() as parent:
        (build_pipeline_flow("wrapper_child_replacement") @ Rate(10)).named("wrapper")
    try:
        parent.step(now=0.)
        assert old_calls == [1]
        child.replace(old, Work(new_calls) @ Rate(10))
        parent.step(now=.1)
        assert old_calls == new_calls == [1]
    finally:
        parent.close_stepper()


@pytest.mark.parametrize("mcap_position", [None, "primary", "mirror"])
def test_recorded_run_refuses_times_that_tie_as_float64(tmp_path, mcap_position):
    from retriever.recording import read_node_stream_from_recording

    class PrecisionSource(Flow[None, StepInput]):
        n = 0

        def step(self, _):
            sample = StepInput(t=2**53 + self.n, columns={"body.x.x": self.n})
            self.n += 1
            return sample

    with Pipeline() as pipe:
        (PrecisionSource() @ Rate(10)).named("source")
    path = tmp_path / "precision.recorded-run"
    mcap = tmp_path / "precision.mcap"
    config = path
    if mcap_position is not None:
        pytest.importorskip("mcap")
        primary, mirror = (mcap, path) if mcap_position == "primary" else (path, mcap)
        config = RecordConfig(primary, mirrors=(mirror,))
    try:
        pipe.step(now=0., record=config)
        with pytest.raises(ValueError, match="row at tick 1.*strictly increasing rows"):
            pipe.step(now=.1)
    finally:
        pipe.close_stepper()
    store = Storage.open(path)
    assert store.times.tolist() == [float(2**53)]
    assert Binding.from_storage(store).body("x").x.at(store.times[0]) == 0
    if mcap_position is not None:
        rows = read_node_stream_from_recording(mcap, "source")
        assert [row["columns"]["body.x.x"] for _, row in rows] == [0]


def test_blocking_wall_refusal_allows_logical_retry_to_same_path(tmp_path):
    pytest.importorskip("mcap")
    from retriever.rt.logging.config import LogConfig

    calls = []
    with Pipeline() as pipe:
        (Work(calls) @ Rate(10)).named("slow")
        (Work(calls) @ Rate(20)).named("fast")
    path = tmp_path / "retry.recorded-run"
    mirror = tmp_path / "retry.mcap"
    config = RecordConfig(path, mirrors=(mirror,))
    with pytest.raises(ValueError, match="flows at different rates need logical time"):
        pipe.run(backend="in-process", blocking=True, record=config,
                 log_config=LogConfig(log_dir=str(tmp_path / "logs")))
    assert calls == []
    assert not path.exists()
    assert not mirror.exists()

    pipe.run_logical(.11, record=config)
    store = Storage.open(path)
    assert store.times.tolist() == [0., .05, .1]
    assert store["slow.fired"].tolist() == [True, False, True]
    assert store["fast.fired"].tolist() == [True, True, True]


@pytest.mark.parametrize("source", ["wall simulator", "logical driver"])
def test_recorded_run_replays_dwell_on_input_sample_time(tmp_path, monkeypatch, source):
    if source == "wall simulator":
        flow, rate, key = SimFlow(Box()), 100, "body/box/x"
        def value(binding):
            return binding.body("box").x
    else:
        flow, rate, key = Driver(), 20, "x"
        def value(binding):
            return binding.value("input", "x")

    def program(binding):
        x = value(binding)
        return step_program({"done": (x >= 0).held_for(.02, eps=1e-9)}, inputs={key: x}, schedule="tick")

    schema = Binding.from_series([0.], {"body/box/x": [0], "input/x": [1]})
    with Pipeline() as pipe:
        source_handle = (flow @ Rate(rate)).named("source")
        source_handle.then((StepFlow(program(schema)) @ Rate(rate)).named("control"), sync=Latest())
    path = tmp_path / "dwell.recorded-run"
    try:
        if source == "wall simulator":
            monkeypatch.setattr(stepper, "time", SimpleNamespace(time=iter([0., .053, .106]).__next__))
            pipe.step(record=path)
            pipe.step()
            pipe.step()
        else:
            pipe.run_logical(.11, record=path)
    finally:
        pipe.close_stepper()
    store = Storage.open(path)
    replay = program(Binding.from_storage(store)).replay(store.times)[1]
    assert store["control.done"].tolist() == [False, False, True]
    assert [row["done"] for row in replay] == [False, False, True]
    assert store.times.tolist() == [0., .01, .02]


@pytest.mark.parametrize(("wall", "origin"), [
    ([10., 10., 10.1], 0.),
    ([10., 10.1, 10.05], 0.),
    ([1_700_000_000., 1_700_000_000.01, 1_700_000_000.02], 1e-8),
], ids=["tied", "backward", "epoch-precision"])
def test_recorded_run_preserves_samples_on_irregular_wall_time(tmp_path, monkeypatch, wall, origin):
    with Pipeline() as pipe:
        (SimFlow(Box(origin=origin)) @ Rate(100)).named("sim")
    path = tmp_path / "wall.recorded-run"
    monkeypatch.setattr(stepper, "time", SimpleNamespace(time=iter(wall).__next__))
    try:
        pipe.step(record=path)
        pipe.step()
        pipe.step()
    finally:
        pipe.close_stepper()
    store = Storage.open(path)
    assert store.times.tolist() == [origin + tick * .01 for tick in range(3)]
    assert body_replay(store, "box") == [0, 1, 2]


def body_replay(store, name):
    body = Binding.from_storage(store).body(name).x
    return [body.at(t) for t in store.times]


def test_slow_input_reports_scheduler_extrapolation(tmp_path):
    with Pipeline() as pipe:
        (Driver() @ Rate(10)).named("driver")
        (Plain() @ Rate(20)).named("plain")
    path = tmp_path / "slow.recorded-run"
    with pytest.raises(ValueError, match=r"driver.*sample clock fell behind the scheduler clock"):
        pipe.run_logical(.11, record=path)
    store = Storage.open(path)
    assert store.times.tolist() == [0., .05]
    assert store["input.x"].tolist() == [1, None]


def test_disjoint_simulator_clocks_reject_third_row(tmp_path):
    with Pipeline() as pipe:
        (SimFlow(Box("a", interval=.1)) @ Trigger("values")).named("a")
        (SimFlow(Box("b", interval=.1, origin=100.)) @ Trigger("values")).named("b")
    path = tmp_path / "disjoint.recorded-run"
    try:
        for i, flow in enumerate(("a", "b")):
            pipe.inject_input(flow, "values", 1, timestamp=i * .05)
            pipe.step(now=i * .05, honor_rates=True, record=path if not i else None)
        pipe.inject_input("a", "values", 1, timestamp=.1)
        with pytest.raises(ValueError, match=(
            r"input samples from a \(t=0\.1\) are behind the recording's time axis "
            r"\(t=100\.0\); one recorded run holds one sample clock"
        )):
            pipe.step(now=.1, honor_rates=True)
    finally:
        pipe.close_stepper()
    store = Storage.open(path)
    assert store.times.tolist() == [0., 100.]
    assert body_replay(store, "a") == [0, None]
    assert body_replay(store, "b") == [None, 0]


@pytest.mark.parametrize("new_epoch", [False, True])
def test_simulator_reset_keeps_earlier_rows(tmp_path, new_epoch):
    box = Box(interval=.1)
    sim = SimFlow(box)
    with Pipeline() as pipe:
        (sim @ Rate(10)).named("sim")
    path = tmp_path / "reset.recorded-run"
    try:
        pipe.step(now=0., record=path)
        pipe.step(now=.1)
        sim.reset()
        box.tick = 0
        if new_epoch:
            box.epoch += 1
        match = "simulator epoch changed at tick 2" if new_epoch else (
            r"simulator time went backward within epoch 7 at tick 2 "
            r"\(t=0\.0 after t=0\.1\); a reset must start a new epoch"
        )
        with pytest.raises(ValueError, match=match):
            pipe.step(now=.2)
    finally:
        pipe.close_stepper()
    store = Storage.open(path)
    assert store.times.tolist() == [0., .1]
    assert body_replay(store, "box") == [0, 1]


@pytest.mark.parametrize("origin", [0., 100.])
def test_cofiring_simulator_clocks(tmp_path, origin):
    with Pipeline() as pipe:
        (SimFlow(Box("a", interval=.1)) @ Rate(10)).named("a")
        (SimFlow(Box("b", interval=.1, origin=origin)) @ Rate(10)).named("b")
    path = tmp_path / "cofiring.recorded-run"
    if origin:
        with pytest.raises(ValueError, match="sample clocks disagree at tick 0"):
            pipe.run_logical(.21, record=path)
    else:
        pipe.run_logical(.21, record=path)
        store = Storage.open(path)
        assert store.times.tolist() == [0., .1, .2]
        assert body_replay(store, "a") == body_replay(store, "b") == [0, 1, 2]


def test_controller_can_use_sim_time_column_name(tmp_path):
    class Controller(Flow[StepInput, StepOutput]):
        def step(self, sample):
            return StepOutput(t=sample.t, values={"sim_time_s": 123})

    with Pipeline() as pipe:
        source = (SimFlow(Box(interval=.1)) @ Rate(10)).named("sim")
        source.then((Controller() @ Rate(10)).named("run"), sync=Latest())
    path = tmp_path / "column.recorded-run"
    pipe.run_logical(.11, record=path)
    assert Storage.open(path)["run.sim_time_s"].tolist() == [123, 123]


def test_active_wall_recording_refuses_replacing_a_flow(tmp_path, monkeypatch):
    box = Box()
    with Pipeline() as pipe:
        sim = (SimFlow(box) @ Rate(100)).named("sim")
        reader = (Plain() @ Rate(100)).named("read")
        sim.then(reader, sync=Latest())
    monkeypatch.setattr(stepper, "time", SimpleNamespace(time=iter([0., .01]).__next__))
    path = tmp_path / "replace.recorded-run"
    try:
        pipe.step(record=path)
        with pytest.raises(ValueError, match=FLOW_EDIT_ERROR):
            pipe.replace(reader, Plain() @ Rate(200))
        assert box.samples == [0]
        assert pipe.step().outputs["sim"].t == .01
    finally:
        pipe.close_stepper()
    assert Storage.open(path).times.tolist() == [0., .01]
