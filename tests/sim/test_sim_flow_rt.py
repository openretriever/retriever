import numpy as np
import pytest

from retriever import Behavior
from retriever.flow import Flow, Latest, Pipeline, Prev, Rate, StepFlow, StepInput, StepOutput
from retriever.rt.step import StepParity, step_program
from retriever.sim import Binding
from retriever.storage import Storage, open_arrow_trace


class Box:
    """One adapter interval runs two internal physics substeps."""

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
        for _ in range(2):
            self.v += self.force * .005
            self.x += self.v * .005


def rules(sim):
    x, v = sim.body("r00").x, sim.body("r00").v
    return {"force": 2. * (1. - x) - .5 * v, "ready": (x >= 0.).held_for(.20, eps=1e-9)}


def schema():
    return Binding.from_series([0.], {"body/r00/x": [0.], "body/r00/v": [0.]})


def connect_box(skip_writes=()):
    from retriever.sim import SimEffects, SimFlow

    pipe = Pipeline("box", cycles="strict")
    box = Box()

    def act(sample, cmd):
        if sample.tick + 1 in skip_writes:
            return None
        return SimEffects(sample.epoch, sample.tick, sample.time, sample.tick + 1, (("force", cmd["force"]),))

    program = step_program(rules(schema()), schedule="tick")
    plant = SimFlow(box, act)
    plant.check_inputs(program)
    sim = (plant @ Rate(hz=100)).named("plant")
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


def test_own_schedule_guard_preserves_offline_replay():
    program = step_program(rules(schema()))
    assert program.schedule_mode == "own"
    with pytest.raises(AttributeError):
        program.schedule_mode = "tick"
    with pytest.raises(ValueError, match="compile with schedule='tick'"):
        StepFlow(program).step(StepInput(t=0., columns={"body/r00/x": 0., "body/r00/v": 0.}))
    _, replayed = program.replay([0.])
    assert replayed == [{"force": 2., "ready": False}]
    flow = StepFlow(step_program(rules(schema()), schedule="tick"))
    assert flow.program.schedule_mode == "tick"
    assert flow.step(StepInput(t=0., columns={"body/r00/x": 0., "body/r00/v": 0.})).values == replayed[0]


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
    assert detect_recording_format(path) == "recorded-run"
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
    assert store.times.tolist() == [0.5]
    assert store["body.box.x"].tolist() == store["control.x"].tolist() == [1.25]
