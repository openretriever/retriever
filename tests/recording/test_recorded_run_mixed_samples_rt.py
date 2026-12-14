import pytest

from retriever import Behavior
from retriever.flow import Flow, Latest, Pipeline, Rate, StepFlow, StepInput, StepOutput
from retriever.rt.step import step_program
from retriever.sim import SimFlow, SimSample


class _OneSample:
    def sample(self):
        return SimSample(1, 0, 0.0, {"body/box/x": 1.25})


class _Drain(Flow[StepOutput, None]):
    def step(self, value):
        return None


class _SimDrain(Flow[StepInput, None]):
    def step(self, value):
        return None


def test_recording_keeps_simulator_and_independently_injected_samples(tmp_path):
    pytest.importorskip("pyarrow")
    from retriever.storage import Storage

    target = Behavior.sampled([], [])
    program = step_program({"target": target}, inputs={"target": target}, schedule="tick")
    pipe = Pipeline()
    pipe.connect((SimFlow(_OneSample()) @ Rate(hz=10)).named("sim"),
                 _SimDrain() @ Rate(hz=10), sync=Latest())
    pipe.connect((StepFlow(program) @ Rate(hz=10)).named("control"),
                 _Drain() @ Rate(hz=10), sync=Latest())
    path = tmp_path / "mixed.recorded-run"
    try:
        pipe.inject_inputs({"control": {"t": 0.0, "columns": {"target": 42}}}, timestamp=0.0)
        result = pipe.step(now=0.0, record=path)
        assert result.outputs["control"].values == {"target": 42}
    finally:
        pipe.close_stepper()

    store = Storage.open(path)
    assert store["body.box.x"].tolist() == [1.25]
    assert store["input.target"].tolist() == [42]
