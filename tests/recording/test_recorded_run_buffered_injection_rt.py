import pytest

from retriever import Behavior
from retriever.flow import Flow, Latest, Pipeline, Rate, StepFlow, StepInput
from retriever.rt.step import step_program


class Silent(Flow[None, StepInput]):
    def step(self, _):
        return None


def test_recording_keeps_injection_sampled_before_newer_buffered_injection(tmp_path):
    pytest.importorskip("pyarrow")
    from retriever.storage import Storage

    target = Behavior.sampled([], [])
    program = step_program({"target": target}, inputs={"target": target}, schedule="tick")
    pipe = Pipeline()
    pipe.connect(Silent() @ Rate(hz=10), (StepFlow(program) @ Rate(hz=10)).named("control"),
                 sync=Latest(buffer_size=4))
    path = tmp_path / "injected.recorded-run"
    try:
        pipe.inject_inputs({"control": {"t": 0.0, "columns": {"target": 42}}}, timestamp=0.0)
        pipe.inject_inputs({"control": {"t": 1.0, "columns": {"target": 99}}}, timestamp=1.0)
        result = pipe.step(now=0.0, record=path)
        assert result.outputs["control"].values == {"target": 42}
    finally:
        pipe.close_stepper()

    assert Storage.open(path)["input.target"].tolist() == [42]
