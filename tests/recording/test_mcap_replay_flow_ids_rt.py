import pytest

from retriever.config import RecordConfig
from retriever.flow import Flow, Pipeline, Rate, io
from retriever.flow.config import FlowConfig
from retriever.flow.temporal import TemporalFlow
from retriever.recording import build_recording_sink, open_recording_reader
from retriever.rt.stepper import StepResult


@io
class Value:
    value: int


class Source(Flow[None, Value]):
    def step(self, _):
        return Value(value=-1)


@pytest.fixture
def named_recording(tmp_path):
    path = tmp_path / "named.mcap"
    sink = build_recording_sink(RecordConfig(path=path), app_id="named-replay")
    sink.open()
    try:
        for index, now in enumerate((0.1, 0.2)):
            outputs = {
                "aux_left": Value(value=5 + index),
                "aux_left/mod": Value(value=6 + index),
                "cam/left": Value(value=8 + index),
            }
            sink.write_step(StepResult(now=now, executed=list(outputs), inputs={}, outputs=outputs), index)
    finally:
        sink.close()
    return path


@pytest.mark.parametrize("timestamped", [False, True])
@pytest.mark.parametrize(
    "node_id, expected",
    [("aux_left", [5, 6]), ("aux_left/mod", [6, 7]), ("cam/left", [8, 9])],
)
def test_pipeline_replays_exact_recorded_flow_name(named_recording, timestamped, node_id, expected):
    with Pipeline("replay") as pipe:
        # Recorded IDs can contain paths, while named() accepts identifiers.
        source = TemporalFlow(Source(), FlowConfig(clock=Rate(hz=10)), name=node_id)
    try:
        pipe.replay(source, path=named_recording, timestamped=timestamped)
        assert [pipe.step(now=now).outputs[node_id].value for now in (0.1, 0.2)] == expected
    finally:
        pipe.close_stepper()


def test_path_named_mcap_stream_spec_uses_full_id(named_recording):
    reader = open_recording_reader(named_recording)

    assert reader.list_node_ids() == ["aux_left", "aux_left/mod", "cam/left"]
    spec = reader.get_stream_spec("cam/left")
    assert spec is not None
    assert spec.node_id == "cam/left"
    assert str(spec.stream_id) == "cam/left/output"
