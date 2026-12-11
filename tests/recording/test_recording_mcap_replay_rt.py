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

    from retriever.recording import RecordingSink

    first, second = Mock(spec=RecordingSink), Mock(spec=RecordingSink)
    second.open.side_effect = OSError("could not open mirror")
    sink = CompositeRecordingSink([first, second])

    with pytest.raises(OSError, match="could not open mirror"):
        sink.open()

    first.open.assert_called_once_with()
    first.close.assert_called_once_with()


@pytest.mark.parametrize("suffix", [".mcap", ".rrd"])
def test_recording_directory_mirror_allows_retry_without_publishing(tmp_path, suffix):
    from retriever import Pipeline

    path = tmp_path / "first.recorded-run"
    mirror = tmp_path / f"mirror{suffix}"
    mirror.mkdir()
    config = RecordConfig(path, mirrors=(mirror,))
    failures = []
    for _ in range(2):
        with pytest.raises((OSError, ValueError)) as caught:
            Pipeline().record(config, steps=1)
        failures.append(type(caught.value))
    assert failures == [IsADirectoryError, IsADirectoryError]
    assert not path.exists()


def test_recording_preflights_file_mirrors_before_truncating_mcap(tmp_path):
    from retriever import Pipeline

    primary = tmp_path / "primary.mcap"
    primary.write_bytes(b"original")
    mirror = tmp_path / "mirror.mcap"
    mirror.mkdir()
    with pytest.raises(IsADirectoryError):
        Pipeline().record(RecordConfig(primary, mirrors=(mirror,)), steps=1)
    assert primary.read_bytes() == b"original"


@pytest.mark.parametrize("existing_directory", [False, True])
def test_recording_rolls_back_opened_sinks_when_mirror_start_fails(tmp_path, existing_directory):
    from unittest.mock import Mock

    pytest.importorskip("pyarrow")
    path = tmp_path / "first.recorded-run"
    if existing_directory:
        path.mkdir()
    mcap = tmp_path / "existing.mcap"
    mcap.write_bytes(b"original")
    sink = build_recording_sink(RecordConfig(path, mirrors=(mcap,)), app_id="test")
    broken = Mock()
    broken.open.side_effect = OSError("could not start mirror")
    composite = CompositeRecordingSink([*sink._sinks, broken])

    with pytest.raises(OSError, match="could not start mirror"):
        composite.open()
    assert set(tmp_path.iterdir()) == ({path, mcap} if existing_directory else {mcap})
    if existing_directory:
        assert not list(path.iterdir())
    assert mcap.read_bytes() == b"original"


def test_mcap_sink_closes_file_when_writer_start_fails(tmp_path, monkeypatch):
    from mcap.writer import Writer

    from retriever.recording import McapRecordingSink

    first, second = [McapRecordingSink(tmp_path / f"{index}.mcap") for index in range(2)]
    start = Writer.start
    enter = MCAPWriter.__enter__
    writers = []

    def capture_writer(writer):
        writers.append(writer)
        return enter(writer)

    def fail_second_start(writer, *args, **kwargs):
        if len(writers) == 2:
            raise OSError("start failed")
        return start(writer, *args, **kwargs)

    monkeypatch.setattr(MCAPWriter, "__enter__", capture_writer)
    monkeypatch.setattr(Writer, "start", fail_second_start)
    try:
        with pytest.raises(OSError, match="start failed"):
            CompositeRecordingSink([first, second]).open()
        assert writers[1]._file.closed
        assert first._writer is second._writer is None
        assert not list(tmp_path.iterdir())
    finally:
        for writer in writers:
            if not writer._file.closed:
                writer._file.close()
