import sys
from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest

from retriever.config import RecordConfig
from retriever.lib.mcap import MCAPWriter
from retriever.recording import CompositeRecordingSink, build_recording_sink, open_recording_reader
from retriever.rt.stepper import StepResult


@dataclass
class Sample:
    image: np.ndarray
    metadata: dict[str, Any]


def test_typed_lossless_mcap_replay_without_rerun(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "rerun", None)
    path = tmp_path / "session.mcap"
    sink = build_recording_sink(RecordConfig(path=path, mcap_lossless=True), app_id="lossless")
    pixels = np.arange(6, dtype=np.uint8).reshape(2, 3)
    metadata = {"pair": (1, 2), "raw": b"abc", "literal": {"__bytes__": "YWJj"}}
    sink.open()
    try:
        sink.write_step(
            StepResult(now=0.1, executed=["Source"], inputs={}, outputs={"Source": Sample(pixels, metadata)}),
            0,
        )
    finally:
        sink.close()

    reader = open_recording_reader(path)
    [(stamp, sample)] = reader.read_node_stream("Source", output_type=Sample)
    assert stamp == 0.1
    np.testing.assert_array_equal(sample.image, pixels, strict=True)
    assert sample.metadata == metadata
    assert reader.get_stream_spec("Source").io_kind == "output"


@pytest.mark.parametrize("preserve_step_time", [False, True])
def test_typed_mcap_replay_preserves_legacy_markers(tmp_path, preserve_step_time):
    path = tmp_path / "legacy.mcap"
    outputs = {"Source": {"payload": {"__bytes__": "YWJj"}}}
    with MCAPWriter(path) as writer:
        writer.write_step(
            StepResult(now=0.1, executed=["Source"], inputs={}, outputs=outputs), 0
        )

    reader = open_recording_reader(path)
    assert reader.read_node_stream(
        "Source", output_type=dict[str, Any], preserve_step_time=preserve_step_time
    ) == [(0.1, {"payload": b"abc"})]


@pytest.mark.parametrize("occupied", ["primary", "mirror"])
def test_recording_preflights_occupied_destinations(tmp_path, monkeypatch, occupied):
    from retriever import Pipeline

    recorded_run = tmp_path / "run.recorded-run"
    mcap = tmp_path / "session.mcap"
    if occupied == "mirror":
        mcap.write_bytes(b"original mcap")
        config = RecordConfig(mcap, mirrors=(recorded_run,))
    else:
        config = RecordConfig(recorded_run, mirrors=(mcap,))
    recorded_run.write_bytes(b"existing trace")

    pipe = Pipeline()
    monkeypatch.setattr(pipe, "step", lambda **kwargs: pytest.fail("recording reached the first step"))
    with pytest.raises(ValueError, match="destination must be a new path"):
        pipe.record(config, steps=1)

    assert recorded_run.read_bytes() == b"existing trace"
    if occupied == "mirror":
        assert mcap.read_bytes() == b"original mcap"
    else:
        assert not mcap.exists()


def test_composite_recording_closes_opened_sinks_on_open_failure():
    from unittest.mock import Mock

    first, second = Mock(), Mock()
    second.open.side_effect = OSError("could not open mirror")
    sink = CompositeRecordingSink([first, second])

    with pytest.raises(OSError, match="could not open mirror"):
        sink.open()

    first.open.assert_called_once_with()
    first.close.assert_called_once_with()
