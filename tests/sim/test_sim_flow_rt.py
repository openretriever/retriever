import math

import numpy as np
import pytest

from retriever import Behavior
from retriever.flow import Flow, Latest, Pipeline, Prev, Rate, StepFlow, StepInput, StepOutput, Trigger
from retriever.rt.step import StepParity, step_program
from retriever.sim import Binding, SimFlow, SimSample
from retriever.storage import Storage, open_arrow_trace


class Box:
    """One adapter interval runs four internal physics substeps."""

    def __init__(self):
        self.tick = 0
        self.epoch = 7
        self.x = 0.
        self.v = 0.
        self.force = 0.
        self.calls = []

    def sample(self):
        from retriever.sim import SimSample

        self.calls.append(("sample", self.tick))
        return SimSample(self.epoch, self.tick, self.tick / 100, {
            "body/r00/x": self.x,
            "body/r00/v": self.v,
            "body/r00/vector": np.ma.array([self.x, 17.], mask=[False, True]),
        })

    def apply(self, effects):
        self.calls.append(("apply", self.tick + 1))
        assert (effects.epoch, effects.observed_tick, effects.apply_tick) == (self.epoch, self.tick, self.tick + 1)
        self.force = dict(effects.writes)["force"]

    def advance(self):
        self.tick += 1
        self.calls.append(("advance", self.tick, self.force))
        for _ in range(4):
            self.v += self.force * .0025
            self.x += self.v * .0025


def rules(sim):
    x, v = sim.body("r00").x, sim.body("r00").v
    return {"force": 2. * (1. - x) - .5 * v, "ready": (x >= 0.).held_for(.20, eps=1e-9)}


def schema():
    return Binding.from_series([0.], {"body/r00/x": [0.], "body/r00/v": [0.]})


def connect_box(skip_writes=(), *, plant_hz=100, act=None):
    from retriever.sim import SimEffects, SimFlow

    pipe = Pipeline("box", cycles="strict")
    box = Box()

    def apply_command(sample, cmd):
        if cmd is None or sample.tick + 1 in skip_writes:
            return None
        return SimEffects(sample.epoch, sample.tick, sample.time, sample.tick + 1, (("force", cmd.values["force"]),))

    program = step_program(rules(schema()), schedule="tick")
    plant = SimFlow(box, apply_command if act is None else act)
    plant.check_inputs(program)
    sim = (plant @ Rate(hz=plant_hz)).named("plant")
    control = (StepFlow(program) @ Rate(hz=10)).named("control")
    pipe.connect(sim, control, sync=Latest())
    pipe.connect(control, sim, sync=Prev())
    return pipe, box


def test_closed_loop_orders_ticks_holds_commands_and_stops_on_dwell():
    pipe, box = connect_box()
    results = pipe.run_logical(1., stop=lambda r: "control" in r.executed and r.outputs["control"].values["ready"])
    assert len(results) == 21 and results[-1].now == pytest.approx(.20)
    fired = [r for r in results if "control" in r.executed]
    assert all(r.executed == ["plant", "control"] for r in fired)
    assert [r.outputs["control"].values["ready"] for r in fired] == [False, False, True]
    assert box.calls[0] == ("sample", 0)
    for tick in range(1, 21):
        command = fired[(tick - 1) // 10].outputs["control"].values["force"]
        assert box.calls[3 * tick - 2:3 * tick + 1] == [
            ("apply", tick), ("advance", tick, command), ("sample", tick)
        ]
    assert 0. < box.x < 1.


@pytest.mark.parametrize("rate", [100, 50], ids=["matching", "mismatched"])
def test_sim_flow_compares_adapter_and_scheduler_intervals(rate):
    pipe, box = connect_box(plant_hz=rate)
    try:
        if rate == 100:
            results = pipe.run_logical(.025)
            assert [r.outputs["plant"].t for r in results] == [0., .01, .02]
            assert box.tick == 2
        else:
            with pytest.raises(ValueError, match=r"sample interval 0\.01.*scheduler interval 0\.02"):
                pipe.run_logical(.025)
            assert box.tick == 1
    finally:
        pipe.close_stepper()


@pytest.mark.parametrize("dt", [None, .01], ids=["wall-clock", "epoch-based-dt"])
def test_sim_flow_manual_steps_use_adapter_clock(monkeypatch, dt):
    from types import SimpleNamespace

    from retriever.rt import stepper

    wall_times = iter([1_800_000_000., 1_800_000_000.0103, 1_800_000_000.021])
    monkeypatch.setattr(stepper, "time", SimpleNamespace(time=lambda: next(wall_times)))
    pipe, _ = connect_box()
    try:
        results = [pipe.step(dt=dt) for _ in range(3)]
    finally:
        pipe.close_stepper()
    assert [r.outputs["plant"].t for r in results] == [0., .01, .02]


def test_held_commands_keep_their_observation_times():
    from retriever.sim import SimEffects

    times = []

    def act(sample, cmd):
        assert isinstance(cmd, StepOutput)
        times.append((sample.time, cmd.t))
        return SimEffects(sample.epoch, sample.tick, sample.time, sample.tick + 1, (("force", cmd.values["force"]),))

    pipe, _ = connect_box(act=act)
    try:
        pipe.run_logical(.13)
    finally:
        pipe.close_stepper()
    assert times == [(tick / 100, .0 if tick < 10 else .1) for tick in range(12)]


def test_act_can_handle_the_absence_of_a_command():
    from retriever.sim import SimFlow

    calls = []
    plant = SimFlow(Box(), lambda sample, cmd: calls.append((sample.tick, cmd)))
    plant.step(None)
    plant.step(StepOutput(t=None, values=None))
    plant.step(None)
    assert calls == [(0, None), (1, None)]


def test_sim_flow_reports_all_input_typos_and_fills_optional_paths():
    from retriever.rt.step import StepInputError
    from retriever.sim import SimFlow

    b = Binding.from_series([0.], {"body/r00/typo": [0.], "body/r00/aux": [0.]})
    program = step_program(b.body("r00").typo + b.body("r00").aux, schedule="tick")
    plant = SimFlow(Box())
    plant.check_inputs(program)
    with pytest.raises(StepInputError) as exc:
        plant.step(None)
    assert set(exc.value.missing) == {"body/r00/typo", "body/r00/aux"}
    optional = SimFlow(Box(), optional=("body/r00/typo", "body/r00/aux"))
    optional.check_inputs(program)
    assert StepFlow(program).step(optional.step(None)).values is None


@pytest.mark.parametrize("fault", ["epoch", "time"])
def test_sim_flow_validates_sample_clock_and_its_reset_is_local(fault):
    from retriever.sim import SimFlow

    box = Box()
    plant = SimFlow(box)
    plant.step(None)
    if fault == "epoch":
        box.epoch += 1
        tick = 1
    else:
        box.tick -= 1
        tick = 0
    with pytest.raises(ValueError, match=rf"tick {tick}.*{fault}"):
        plant.step(None)
    plant.reset()
    assert plant.step(None).t == tick / 100
    assert box.tick == tick


@pytest.mark.parametrize("kind", ["series-one", "series-two", "constructor", "storage"])
def test_own_schedule_guard_detects_exhaustion_and_preserves_replay(kind):
    times = [0., 1.] if kind == "series-two" else [0.]
    series = {"body/box/x": [3.] * len(times)}
    if kind == "constructor":
        binding = Binding(times, series)
    elif kind == "storage":
        storage = Storage.from_pylists(times, {"body.box.x": series["body/box/x"]}, backend="python")
        binding = Binding.from_storage(storage)
    else:
        binding = Binding.from_series(times, series)
    prev = binding.body("box").x.prev(0.)
    program = step_program(prev)
    assert program.schedule_mode == "own"
    with pytest.raises(AttributeError):
        program.schedule_mode = "tick"
    flow = StepFlow(program)
    rows = {next(iter(program.inputs)): 3.}
    outputs = [flow.step(StepInput(t=t, columns=rows)).values for t in times]
    with pytest.raises(ValueError, match="compile with schedule='tick'"):
        flow.step(StepInput(t=2., columns=rows))
    assert program.replay(times)[1] == outputs == [0., *([3.] * (len(times) - 1))]
    tick_flow = StepFlow(step_program(prev, schedule="tick"))
    assert tick_flow.step(StepInput(t=2., columns=rows)).values == 0.


def test_step_flow_accepts_a_one_row_binding_with_more_scheduled_times():
    binding = Binding.from_series([0.], {"body/box/x": [0.]}, on=[0., 1., 2.])
    flow = StepFlow(step_program(binding.body("box").x.prev(0.)))
    assert [flow.step(StepInput(t=t, columns={"body/box/x": value})).values
            for t, value in ((0., 3.), (1., 4.))] == [0., 3.]


def test_step_flow_keeps_a_dynamic_schedule_open():
    times = [0.]
    x = Behavior.sampled([0.], [3.]).on(lambda: times)
    flow = StepFlow(step_program(x.prev(0.), inputs={"x": x}))
    assert flow.step(StepInput(t=0., columns={"x": 3.})).values == 0.
    assert flow.step(StepInput(t=.5, columns={"x": 4.})).values == 0.
    times.append(1.)
    assert flow.step(StepInput(t=1., columns={"x": 5.})).values == 3.


@pytest.mark.parametrize("runner", ["logical", "step", "sink"])
def test_recorded_run_round_trip_and_multirate_rules_replay(tmp_path, runner):
    pytest.importorskip("pyarrow")
    from retriever.config import RecordConfig
    from retriever.recording import build_recording_sink, detect_recording_format

    skip_writes = (3,) if runner == "logical" else ()
    pipe, box = connect_box(skip_writes)
    path = tmp_path / "box.recorded-run"
    assert detect_recording_format(path) == "recorded-run"
    if runner == "logical":
        results = pipe.run_logical(.25, record=path, stop=lambda r: r.now >= .20)
    elif runner == "step":
        path = tmp_path / "explicit-format"
        config = RecordConfig(path, format="recorded-run")
        try:
            results = [pipe.step(now=i / 100, honor_rates=True, record=config) for i in range(21)]
        finally:
            pipe.close_stepper()
    else:
        sink = build_recording_sink(RecordConfig(path), app_id="box")
        results = pipe.run_logical(.21)
        sink.open()
        try:
            for i, result in enumerate(results):
                sink.write_step(result, i)
        finally:
            sink.close()
    assert detect_recording_format(path) == ("recorded-run" if path.suffix else None)
    trace = open_arrow_trace(path)
    store = Storage.open(path)
    assert trace.rows.names == store.names
    assert store["run.tick"].tolist() == list(range(21))
    assert store["run.epoch"].tolist() == [box.epoch] * 21
    assert store["plant.fired"].tolist() == [True] * 21
    assert store["control.fired"].tolist() == [i % 10 == 0 for i in range(21)]
    control_results = [r.outputs["control"].values for r in results if "control" in r.executed]
    force = [result["force"] for result in control_results]
    assert store["control.force"].tolist() == [force[i // 10] for i in range(21)]
    applied = [None if i in skip_writes else force[(i - 1) // 10] for i in range(1, 21)]
    assert store["effect.force"].tolist() == [None, *applied]
    np.testing.assert_allclose(store["body.r00.x"].numpy(), [r.outputs["plant"].columns["body/r00/x"] for r in results])
    vector = store["body.r00.vector"].numpy()
    assert np.ma.getmaskarray(vector).tolist() == [[False, True]] * 21

    times = store.times[store["control.fired"].numpy()]
    offline = Binding.from_storage(store, on=times)
    _, replay = step_program(rules(offline), schedule="tick").replay(times)
    assert len(replay) == len(times) == 3
    compared, mismatches = 0, {}
    for t, row in zip(times, replay):
        for name, value in row.items():
            compared += 1
            if value != offline.value("control", name).at(t):
                mismatches[name] = mismatches.get(name, 0) + 1
    parity = StepParity("mismatch" if mismatches else "match", len(times), compared, mismatches, {}, None)
    assert (parity.status, parity.compared, parity.mismatches) == ("match", 6, {})


@pytest.mark.parametrize("occupied", ["file", "directory"])
@pytest.mark.parametrize("entry", ["handle", "path", "logical", "config", "explicit"])
def test_recorded_run_refuses_occupied_path_before_first_step(tmp_path, occupied, entry):
    from retriever.config import RecordConfig

    path = tmp_path / "occupied.recorded-run"
    sentinel = path
    if occupied == "directory":
        path.mkdir()
        sentinel = path / "sentinel"
    sentinel.write_bytes(b"original contents")

    pipe, box = connect_box()
    plant = pipe.get_handle_for_node("plant")
    try:
        with pytest.raises(ValueError, match="destination must be a new path or an empty directory"):
            if entry == "handle":
                pipe.record(plant, path, steps=1)
            elif entry == "path":
                pipe.record(path, steps=1)
            elif entry == "logical":
                pipe.run_logical(.02, record=path)
            elif entry == "config":
                pipe.record(RecordConfig(path), steps=1)
            else:
                pipe.record(RecordConfig(path, format="recorded-run"), steps=1)
        assert box.calls == []
    finally:
        pipe.close_stepper()
    assert sentinel.read_bytes() == b"original contents"
    if occupied == "directory":
        assert list(path.iterdir()) == [sentinel]


def test_recorded_run_captures_injected_step_inputs(tmp_path):
    pytest.importorskip("pyarrow")
    x = Behavior.sampled([], [])
    program = step_program({"x": x}, inputs={"body/box/x": x}, schedule="tick")

    class Drain(Flow[StepOutput, None]):
        def step(self, value):
            return None

    pipe = Pipeline()
    control = (StepFlow(program) @ Rate(hz=10)).named("control")
    pipe.connect(control, Drain() @ Rate(hz=10), sync=Latest())
    path = tmp_path / "injected.recorded-run"
    try:
        pipe.inject_inputs({"control": {"t": 0.5, "columns": {"body/box/x": 1.25}}}, timestamp=0.)
        pipe.step(now=0., record=path)
    finally:
        pipe.close_stepper()
    store = Storage.open(path)
    assert store.times.tolist() == [0.]
    assert store["body.box.x"].tolist() == store["control.x"].tolist() == [1.25]


def test_recorded_run_uses_fresh_sim_samples_between_faster_ticks(tmp_path):
    pytest.importorskip("pyarrow")
    from retriever.sim import SimFlow

    class ReadBox(Flow[StepInput, StepOutput]):
        def step(self, sample):
            return StepOutput(t=sample.t, values=sample.columns["body/r00/x"])

    pipe = Pipeline()
    plant = (SimFlow(Box()) @ Rate(hz=100)).named("plant")
    reader = (ReadBox() @ Rate(hz=200)).named("reader")
    pipe.connect(plant, reader, sync=Latest())
    path = tmp_path / "slow-plant.recorded-run"
    try:
        pipe.run_logical(1.025, start=1., record=path)
    finally:
        pipe.close_stepper()
    store = Storage.open(path)
    assert store.times.tolist() == pytest.approx([0., .005, .01, .015, .02])
    assert store["plant.fired"].tolist() == [True, False, True, False, True]
    assert store["body.r00.x"].tolist() == [0., None, 0., None, 0.]


def test_multirate_wall_clock_recording_replays_simulator_samples(tmp_path, monkeypatch):
    pytest.importorskip("pyarrow")
    from types import SimpleNamespace

    from retriever.rt import stepper

    class WallClockBox(Box):
        def sample(self):
            return SimSample(self.epoch, self.tick, self.tick * .01, {"body/box/x": self.tick})

    class ReadBox(Flow[StepInput, StepOutput]):
        def step(self, sample):
            return StepOutput(t=sample.t, values=sample.columns["body/box/x"])

    wall_times = [0., .05, .10]
    monkeypatch.setattr(stepper, "time", SimpleNamespace(time=iter(wall_times).__next__))
    with Pipeline() as pipe:
        plant = (SimFlow(WallClockBox()) @ Rate(10)).named("plant")
        reader = (ReadBox() @ Rate(20)).named("reader")
        plant.then(reader, sync=Latest())

    path = tmp_path / "wall.recorded-run"
    try:
        results = [pipe.step(honor_rates=True, record=path if i == 0 else None) for i in range(3)]
    finally:
        pipe.close_stepper()

    assert [r.now for r in results] == wall_times
    assert [r.executed for r in results] == [["plant", "reader"], ["reader"], ["plant", "reader"]]
    store = Storage.open(path)
    assert store.times.tolist() == wall_times
    assert store["run.sim_time_s"].tolist() == [0., None, .01]
    live = [r.outputs["reader"].values for r in results]
    assert live == [0, 0, 1]
    binding = Binding.from_storage(store)
    assert [binding.value("reader", "value").at(t) for t in store.times] == live


class CountBox(Box):
    def sample(self):
        return SimSample(self.epoch, self.tick, self.tick / 10, {"body/box/x": self.tick})


def test_recorded_run_replays_each_multirate_row(tmp_path):
    pytest.importorskip("pyarrow")

    class Count(Flow[StepInput, StepOutput]):
        count = 0

        def step(self, sample):
            self.count += 1
            return StepOutput(t=sample.t, values=self.count)

    with Pipeline() as pipe:
        plant = (SimFlow(CountBox()) @ Rate(10)).named("sim")
        plant.then((Count() @ Rate(20)).named("count"), sync=Latest())
    path = tmp_path / "multirate.recorded-run"
    pipe.run_logical(.11, record=path)
    store = Storage.open(path)
    binding = Binding.from_storage(store)
    times = store.times.tolist()
    assert [binding.value("count", "value").at(t) for t in times] == [1, 2, 3]
    assert [binding.body("box").x.at(t) for t in times] == [0, None, 1]
    assert times == [0., .05, .1]
    assert store["run.sim_time_s"].tolist() == [0., None, .1]


def test_recorded_run_keeps_scheduler_clock_when_simulator_starts_late(tmp_path, monkeypatch):
    pytest.importorskip("pyarrow")
    from types import SimpleNamespace

    from retriever.rt import stepper

    class Plain(Flow[None, None]):
        def step(self, _):
            pass

    times = [1_700_000_000., 1_700_000_000.05]
    monkeypatch.setattr(stepper, "time", SimpleNamespace(time=iter(times).__next__))
    with Pipeline() as pipe:
        (Plain() @ Rate(20)).named("plain")
        (SimFlow(CountBox()) @ Trigger("values")).named("sim")
    path = tmp_path / "late.recorded-run"
    try:
        pipe.step(honor_rates=True, record=path)
        pipe.inject_input("sim", "values", 1, timestamp=times[1])
        pipe.step(honor_rates=True)
    finally:
        pipe.close_stepper()
    store = Storage.open(path)
    assert store.times.tolist() == times
    assert store["run.sim_time_s"].tolist() == [None, 0.]


def test_recorded_run_keeps_row_times_with_fresh_inputs(tmp_path):
    pytest.importorskip("pyarrow")

    class FastInput(Flow[None, StepInput]):
        tick = 0

        def step(self, _):
            result = StepInput(t=self.tick / 20, columns={"u": self.tick})
            self.tick += 1
            return result

    with Pipeline() as pipe:
        (SimFlow(CountBox()) @ Rate(10)).named("sim")
        (FastInput() @ Rate(20)).named("fast")
    path = tmp_path / "fresh-inputs.recorded-run"
    pipe.run_logical(.11, record=path)
    store = Storage.open(path)
    assert store.times.tolist() == [0., .05, .1]
    assert store["input.u"].tolist() == [0, 1, 2]


def test_single_rate_recorded_run_replays_live_simulator_values(tmp_path):
    pytest.importorskip("pyarrow")
    with Pipeline() as pipe:
        (SimFlow(CountBox()) @ Rate(10)).named("sim")
    path = tmp_path / "single-rate.recorded-run"
    results = pipe.run_logical(.71, record=path)
    store = Storage.open(path)
    times = store.times.tolist()
    for row_t, sim_t in zip(times, store["run.sim_time_s"].tolist(), strict=True):
        assert abs(row_t - sim_t) <= 8 * math.ulp(sim_t)
    binding = Binding.from_storage(store)
    assert [binding.body("box").x.at(t) for t in times] == [
        result.outputs["sim"].columns["body/box/x"] for result in results
    ]


def test_recorded_run_normalizes_slashes_and_namespaces_bare_inputs(tmp_path):
    pytest.importorskip("pyarrow")

    class Control(Flow[StepInput, StepOutput]):
        def step(self, sample):
            return StepOutput(t=sample.t, values={"arm/force": sample.columns["x"]})

    class Drain(Flow[StepOutput, None]):
        def step(self, value):
            return None

    pipe = Pipeline()
    control = (Control() @ Rate(hz=10)).named("control")
    pipe.connect(control, Drain() @ Rate(hz=10), sync=Latest())
    path = tmp_path / "names.recorded-run"
    try:
        pipe.inject_inputs({"control": {"t": .5, "columns": {"x": 1.25}}}, timestamp=0.)
        pipe.step(now=0., record=path)
        pipe.step(now=.1)
    finally:
        pipe.close_stepper()
    store = Storage.open(path)
    assert store["control.arm.force"].tolist() == [1.25, 1.25]
    assert store["input.x"].tolist() == [1.25, None]
    assert store.times.tolist() == [0., .1]
