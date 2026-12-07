import json

import numpy as np
import pytest
from mcap.reader import make_reader

from retriever.flow import Flow, Latest, Pipeline, Rate, io
from retriever.lib.mcap import MCAPWriter
from retriever.rt.stepper import StepResult


@io
class Sample:
    array: np.ndarray


class Source(Flow[None, Sample]):
    def step(self, _):
        raise AssertionError("Replay must replace the source")


class Sink(Flow[Sample, Sample]):
    def step(self, value):
        return Sample(array=value.array)


@pytest.mark.parametrize("shape", [(0,), (0, 3), (2, 0), (2, 3)])
def test_default_mcap_session_replays_recorded_array_shape(tmp_path, shape):
    array = np.arange(np.prod(shape), dtype=np.int16).reshape(shape)
    path = tmp_path / "array.mcap"
    with MCAPWriter(path) as writer:
        writer.write_step(StepResult(1.0, ["source"], {}, {"source": Sample(array)}), 0)

    with path.open("rb") as stream:
        [(_, channel, message)] = make_reader(stream).iter_messages(
            topics=["/retriever/flows/source/output"]
        )
        assert channel.message_encoding == "json"
        assert json.loads(message.data)["array"]["shape"] == list(shape)

    pipe = Pipeline("array_replay")
    source = (Source() @ Rate(10)).named("source")
    sink = (Sink() @ Rate(10)).named("sink")
    pipe.connect(source, sink, sync=Latest())
    pipe.replay(source, path=path)
    try:
        output = pipe.step(now=1.0).outputs["sink"].array
        assert output.shape == shape
        assert output.dtype == array.dtype
        np.testing.assert_array_equal(output, array)
    finally:
        pipe.close_stepper()
