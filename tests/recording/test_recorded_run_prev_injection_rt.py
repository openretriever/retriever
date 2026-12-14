import pytest

from retriever import Behavior
from retriever.flow import Flow, Pipeline, Prev, Rate, StepFlow, StepInput
from retriever.rt.step import step_program


class Silent(Flow[None, StepInput]):
    def step(self, _):
        return None


def test_recording_keeps_injection_sampled_by_prev_on_later_tick(tmp_path):
    pytest.importorskip("pyarrow")
    from retriever.storage import Storage

    target = Behavior.sampled([], [])
    program = step_program({"target": target}, inputs={"target": target}, schedule="tick")
    pipe = Pipeline()
    pipe.connect(Silent() @ Rate(hz=10), (StepFlow(program) @ Rate(hz=10)).named("control"),
                 sync={"t": Prev(initial=-0.1), "columns": Prev(initial={"target": -1})})
    path = tmp_path / "injected.recorded-run"
    try:
        # The channel timestamp controls visibility. The payload time is
        # the next controller tick and must also advance the recording clock.
        pipe.inject_inputs({"control": {"t": 0.1, "columns": {"target": 42}}}, timestamp=0.0)
        first = pipe.step(now=0.0, record=path)
        assert first.outputs["control"].values == {"target": -1}
        result = pipe.step(now=0.1)
        assert result.outputs["control"].values == {"target": 42}
    finally:
        pipe.close_stepper()

    assert Storage.open(path)["input.target"].tolist() == [None, 42]
