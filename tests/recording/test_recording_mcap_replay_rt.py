import sys
from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest

from retriever.config import RecordConfig
from retriever.flow import Flow, Pipeline, Rate, io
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
    primary = tmp_path / "primary.mcap"
    primary.write_bytes(b"original")
    mirror = tmp_path / "mirror.mcap"
    mirror.mkdir()
    with pytest.raises(IsADirectoryError):
        Pipeline().record(RecordConfig(primary, mirrors=(mirror,)), steps=1)
    assert primary.read_bytes() == b"original"


@pytest.mark.parametrize("suffix", [".mcap", ".rrd", ".recorded-run"])
def test_recording_preflights_mirror_parent_before_opening_primary(tmp_path, monkeypatch, suffix):
    primary = tmp_path / "primary.mcap"
    primary.write_bytes(b"original")
    parent = tmp_path / "parent"
    parent.touch()
    mirror = parent / f"mirror{suffix}"
    monkeypatch.setattr(MCAPWriter, "__enter__", lambda self: pytest.fail("primary writer opened"))

    with pytest.raises(FileExistsError):
        Pipeline().record(RecordConfig(primary, mirrors=(mirror,)), steps=1)

    assert primary.read_bytes() == b"original"


@pytest.mark.parametrize("existing_directory", [False, True])
def test_recording_rolls_back_opened_sinks_when_mirror_start_fails(tmp_path, existing_directory):
    from unittest.mock import Mock

    pytest.importorskip("pyarrow")
    mcap = tmp_path / "primary.mcap"
    path = tmp_path / "mirror.recorded-run"
    if existing_directory:
        path.mkdir()
    initial_entries = {path} if existing_directory else set()
    entries_at_failure = set()

    def fail_start():
        entries_at_failure.update(tmp_path.rglob("*"))
        raise OSError("could not start mirror")

    sink = build_recording_sink(RecordConfig(mcap, mirrors=(path,)), app_id="test")
    broken = Mock()
    broken.open.side_effect = fail_start
    composite = CompositeRecordingSink([*sink._sinks, broken])

    with pytest.raises(OSError, match="could not start mirror"):
        composite.open()
    assert set(tmp_path.rglob("*")) == initial_entries
    assert entries_at_failure == initial_entries | {mcap}


@pytest.mark.parametrize("existing_primary", [False, True])
def test_mcap_sink_closes_file_when_writer_start_fails(tmp_path, monkeypatch, existing_primary):
    from mcap.writer import Writer

    from retriever.recording import McapRecordingSink

    first, second = [McapRecordingSink(tmp_path / f"{index}.mcap") for index in range(2)]
    if existing_primary:
        first.path.write_bytes(b"original")
        primary_inode = first.path.stat().st_ino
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
        assert set(tmp_path.iterdir()) == ({first.path} if existing_primary else set())
        if existing_primary:
            assert first.path.stat().st_ino == primary_inode
    finally:
        for writer in writers:
            if not writer._file.closed:
                writer._file.close()


def test_recording_keeps_partial_mcap_when_flow_raises(tmp_path):
    path = tmp_path / "partial.mcap"
    entries_after_first_step = set()

    @io
    class Value:
        value: int

    class Source(Flow[None, Value]):
        def reset(self):
            self.steps = 0

        def step(self, _):
            self.steps += 1
            if self.steps == 2:
                entries_after_first_step.update(tmp_path.iterdir())
                raise RuntimeError("flow stopped")
            return Value(value=self.steps)

    with Pipeline() as pipe:
        (Source() @ Rate(10)).named("source")
    try:
        with pytest.raises(RuntimeError, match="flow stopped"):
            pipe.record(path, steps=3, dt=0.1)
    finally:
        pipe.close_stepper()

    reader = open_recording_reader(path)
    [(_, value)] = reader.read_node_stream("source", output_type=Value)
    assert value.value == 1
    assert entries_after_first_step == {path}
    assert set(tmp_path.iterdir()) == {path}
