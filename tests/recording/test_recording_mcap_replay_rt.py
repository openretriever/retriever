import os
import sys
from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest

from retriever.config import RecordConfig
from retriever.flow import Flow, Pipeline, Rate, io
from retriever.lib.mcap import MCAPWriter
from retriever.recording import (
    CompositeRecordingSink,
    McapRecordingSink,
    RrdRecordingSink,
    build_recording_sink,
    open_recording_reader,
)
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
def test_recording_rolls_back_opened_sinks_when_mirror_start_fails(tmp_path, monkeypatch, existing_directory):
    from unittest.mock import Mock

    pytest.importorskip("pyarrow")
    mcap = tmp_path / "primary.mcap"
    path = tmp_path / "mirror.recorded-run"
    last = tmp_path / "last.mcap"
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
    composite = CompositeRecordingSink([*sink._sinks, broken, McapRecordingSink(last)])
    enter = MCAPWriter.__enter__

    def check_claims(writer):
        assert set(tmp_path.iterdir()) == {mcap, path, last}
        return enter(writer)

    monkeypatch.setattr(MCAPWriter, "__enter__", check_claims)

    with pytest.raises(OSError, match="could not start mirror"):
        composite.open()
    assert set(tmp_path.rglob("*")) == initial_entries
    assert entries_at_failure == {mcap, path, last}


@pytest.mark.parametrize("existing_primary", [False, True])
def test_mcap_sink_closes_file_when_writer_start_fails(tmp_path, monkeypatch, existing_primary):
    from mcap.writer import Writer

    from retriever.recording import McapRecordingSink

    first, second = [McapRecordingSink(tmp_path / f"{index}.mcap") for index in range(2)]
    if existing_primary:
        first.path.write_bytes(b"original")
    start = Writer.start
    enter = MCAPWriter.__enter__
    writers = []

    def capture_writer(writer):
        writers.append(writer)
        return enter(writer)

    def fail_second_start(writer, *args, **kwargs):
        if writers[-1].path == second.path:
            raise OSError("start failed")
        return start(writer, *args, **kwargs)

    monkeypatch.setattr(MCAPWriter, "__enter__", capture_writer)
    monkeypatch.setattr(Writer, "start", fail_second_start)
    try:
        with pytest.raises(OSError, match="start failed"):
            CompositeRecordingSink([first, second]).open()
        assert all(writer._file.closed for writer in writers)
        assert first._writer is second._writer is None
        assert set(tmp_path.iterdir()) == ({first.path} if existing_primary else set())
        if existing_primary:
            assert first.path.read_bytes() == b"original"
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


@pytest.mark.skipif(
    not hasattr(os, "geteuid") or os.geteuid() == 0,
    reason="requires POSIX permission checks as a non-root user",
)
@pytest.mark.parametrize(("suffix", "destination"), [
    (".mcap", "parent"), (".rrd", "parent"), (".recorded-run", "parent"),
    (".mcap", "file"), (".rrd", "file"),
])
def test_recording_checks_permissions_before_opening_primary(tmp_path, suffix, destination):
    primary = tmp_path / "primary.mcap"
    primary.write_bytes(b"original")
    parent = tmp_path / "parent"
    parent.mkdir()
    mirror = parent / f"mirror{suffix}"
    if destination == "file":
        mirror.write_bytes(b"mirror")
        unwritable = mirror
    else:
        unwritable = parent
    unwritable.chmod(0o555)
    try:
        with pytest.raises(PermissionError):
            Pipeline().record(RecordConfig(primary, mirrors=(mirror,)), steps=1)
        assert primary.read_bytes() == b"original"
        if destination == "file":
            assert mirror.read_bytes() == b"mirror"
        else:
            assert not mirror.exists()
    finally:
        unwritable.chmod(0o755)


def test_failed_start_removes_dangling_symlink_target(tmp_path, monkeypatch):
    from mcap.writer import Writer

    target = tmp_path / "actual.mcap"
    link = tmp_path / "link.mcap"
    link.symlink_to(target)

    def fail_start(*args, **kwargs):
        raise OSError("start failed")

    monkeypatch.setattr(Writer, "start", fail_start)
    with pytest.raises(OSError, match="start failed"):
        Pipeline().record(RecordConfig(link), steps=1)
    assert link.is_symlink()
    assert not target.exists()


@pytest.mark.parametrize("existing_directory", [False, True])
def test_recording_to_parent_alias_publishes_once(tmp_path, existing_directory):
    pytest.importorskip("pyarrow")
    from retriever.storage import Storage

    parent = tmp_path / "real"
    parent.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(parent, target_is_directory=True)
    first = parent / "run.recorded-run"
    if existing_directory:
        first.mkdir()
    mirror = alias / first.name
    Pipeline().record(RecordConfig(first, mirrors=(mirror,)), steps=1)
    assert Storage.open(first)["run.tick"].tolist() == [0]


@pytest.mark.parametrize("primary_suffix", [".rrd", ".mcap"])
def test_recording_refuses_two_rrd_destinations_before_open(tmp_path, monkeypatch, primary_suffix):
    pytest.importorskip("rerun")
    primary = tmp_path / "new" / f"primary{primary_suffix}"
    first_rrd = tmp_path / "new" / "first.rrd"
    second_rrd = tmp_path / "new" / "second.rrd"
    mirrors = (first_rrd,) if primary_suffix == ".rrd" else (first_rrd, second_rrd)
    opened = []

    def track_open(open_sink):
        def tracked(sink):
            opened.append(sink.path)
            return open_sink(sink)
        return tracked

    for sink_type in (McapRecordingSink, RrdRecordingSink):
        monkeypatch.setattr(sink_type, "open", track_open(sink_type.open))

    with pytest.raises(ValueError, match=r"^RecordConfig: at most one \.rrd destination per recording$"):
        Pipeline().record(RecordConfig(primary, mirrors=mirrors), steps=1, dt=.1)
    assert opened == []
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("hard_link", [True, False], ids=["hard-link", "same-path"])
def test_recording_refuses_conflicting_formats_for_same_file(tmp_path, monkeypatch, hard_link):
    mirror = tmp_path / "mirror.rrd"
    primary = tmp_path / "primary.mcap" if hard_link else mirror
    primary.write_bytes(b"original")
    if hard_link:
        os.link(primary, mirror)

    def unexpected_open(sink):
        pytest.fail(f"opened {sink.path} before checking file identity")

    monkeypatch.setattr(McapRecordingSink, "open", unexpected_open)
    monkeypatch.setattr(RrdRecordingSink, "open", unexpected_open)
    with pytest.raises(ValueError, match="conflicting formats for destination"):
        Pipeline().record(RecordConfig(primary, format="mcap", mirrors=(mirror,)), steps=1, dt=.1)
    assert os.path.samefile(primary, mirror)
    assert primary.read_bytes() == mirror.read_bytes() == b"original"


@pytest.fixture
def case_insensitive_path(tmp_path):
    with (tmp_path / "fscheck").open("xb"):
        insensitive = (tmp_path / "FSCHECK").exists()
    (tmp_path / "fscheck").unlink()
    if not insensitive:
        pytest.skip("destination filesystem is case-sensitive")
    return tmp_path


def test_recording_refuses_absent_case_alias_before_open(case_insensitive_path, monkeypatch):
    root = case_insensitive_path

    def unexpected_open(sink):
        pytest.fail(f"opened {sink.path} before checking file identity")

    for sink_type in (McapRecordingSink, RrdRecordingSink):
        monkeypatch.setattr(sink_type, "open", unexpected_open)
    config = RecordConfig(root / "CASE.mcap", format="rrd", mirrors=(root / "case.mcap",))
    with pytest.raises(ValueError, match="conflicting formats for destination"):
        Pipeline().record(config, steps=2, dt=.1)
    assert list(root.iterdir()) == []


@pytest.mark.parametrize("alias", ["case", "symlink"])
def test_recording_refuses_nested_alias_before_open(tmp_path, monkeypatch, request, alias):
    if alias == "case":
        request.getfixturevalue("case_insensitive_path")
        outer = tmp_path / "OUTER.mcap"
        parent = tmp_path / "outer.mcap"
    else:
        outer = tmp_path / "outer.mcap"
        parent = tmp_path / "directory"
        parent.mkdir()
        outer.symlink_to(parent, target_is_directory=True)
    keep = tmp_path / "keep.mcap"
    keep.write_bytes(b"original")
    before = set(tmp_path.rglob("*"))
    opened = []
    open_sink = McapRecordingSink.open

    def track_open(sink):
        opened.append(sink.path)
        return open_sink(sink)

    monkeypatch.setattr(McapRecordingSink, "open", track_open)
    inner = parent / "inner.mcap"
    config = RecordConfig(keep, mirrors=(outer, inner))
    with pytest.raises(ValueError, match=r"^RecordConfig: destination .* is inside destination .*$"):
        Pipeline().record(config, steps=1, dt=.1)
    assert opened == []
    assert keep.read_bytes() == b"original"
    assert set(tmp_path.rglob("*")) == before


def test_recording_deduplicates_absent_recorded_run_case_alias(case_insensitive_path):
    pytest.importorskip("pyarrow")
    from retriever.storage import Storage

    primary = case_insensitive_path / "CASE.recorded-run"
    mirror = case_insensitive_path / "case.recorded-run"
    Pipeline().record(RecordConfig(primary, mirrors=(mirror,)), steps=1, dt=.1)
    assert os.path.samefile(primary, mirror)
    assert Storage.open(primary)["run.tick"].tolist() == [0]


def test_recording_rechecks_identity_after_claim(tmp_path, monkeypatch):
    from pathlib import Path

    primary, mirror = tmp_path / "fresh.mcap", tmp_path / "linked.rrd"
    open_path = Path.open

    def link_on_claim(path, mode="r", *args, **kwargs):
        handle = open_path(path, mode, *args, **kwargs)
        if path == primary and mode == "xb":
            os.link(primary, mirror)
        return handle

    def unexpected_writer(writer):
        pytest.fail(f"opened {writer.path} before checking the new file identity")

    monkeypatch.setattr(Path, "open", link_on_claim)
    monkeypatch.setattr(MCAPWriter, "__enter__", unexpected_writer)
    with pytest.raises(ValueError, match="conflicting formats for destination"):
        Pipeline().record(RecordConfig(primary, mirrors=(mirror,)), steps=1, dt=.1)
    assert list(tmp_path.iterdir()) == [mirror]
    assert mirror.read_bytes() == b""


@pytest.mark.parametrize("suffix", [".mcap", ".rrd"])
def test_recording_deduplicates_same_format_hard_links(tmp_path, monkeypatch, suffix):
    if suffix == ".rrd":
        pytest.importorskip("rerun")
    primary = tmp_path / f"primary{suffix}"
    mirror = tmp_path / f"mirror{suffix}"
    primary.touch()
    os.link(primary, mirror)
    sink_type = McapRecordingSink if suffix == ".mcap" else RrdRecordingSink
    open_sink = sink_type.open
    opened = []

    def track_open(sink):
        opened.append(sink.path)
        return open_sink(sink)

    monkeypatch.setattr(sink_type, "open", track_open)
    Pipeline().record(RecordConfig(primary, mirrors=(mirror,)), steps=1, dt=.1)
    assert opened == [primary]
    assert os.path.samefile(primary, mirror)
    assert primary.stat().st_size > 0


@pytest.mark.parametrize("outer_is_primary", [True, False])
@pytest.mark.parametrize(("outer_suffix", "inner_suffix"), [
    (".recorded-run", ".mcap"), (".recorded-run", ".recorded-run"), (".mcap", ".mcap"),
])
def test_recording_refuses_nested_destinations(tmp_path, outer_is_primary, outer_suffix, inner_suffix):
    calls = []

    class Count(Flow[None, None]):
        def step(self, _):
            calls.append(1)

    with Pipeline() as pipe:
        (Count() @ Rate(10)).named("count")
    outer = tmp_path / "new" / f"outer{outer_suffix}"
    inner = outer / "subdir" / f"inner{inner_suffix}"
    primary, mirror = (outer, inner) if outer_is_primary else (inner, outer)
    with pytest.raises(ValueError, match=r"^RecordConfig: destination .* is inside destination .*$"):
        pipe.record(RecordConfig(primary, mirrors=(mirror,)), steps=1, dt=.1)
    assert calls == []
    assert list(tmp_path.iterdir()) == []


def test_in_process_viewer_start_failure_rolls_back_recording(tmp_path, monkeypatch):
    rerun = pytest.importorskip("rerun")
    pytest.importorskip("pyarrow")
    from retriever.lib.rerun import RerunManager
    from retriever.rt.logging.config import LogConfig

    class Tick(Flow[None, None]):
        def step(self, _):
            pytest.fail("startup failure reached the first flow")

    with Pipeline() as pipe:
        (Tick() @ Rate(10)).named("tick")
    path = tmp_path / "fresh.mcap"
    mirror = tmp_path / "fresh.recorded-run"
    enter = MCAPWriter.__enter__
    handles = []

    def capture(writer):
        entered = enter(writer)
        handles.append(entered._file)
        return entered

    def fail_viewer(self):
        raise OSError("viewer start failed")

    for name in ("RERUN_CONNECT_ADDR", "RERUN_APP_ID", "RERUN_RECORDING_ID"):
        monkeypatch.setenv(name, os.environ.get(name, ""))
    monkeypatch.setattr(rerun, "spawn", lambda *args, **kwargs: None)
    monkeypatch.setattr(MCAPWriter, "__enter__", capture)
    monkeypatch.setattr(RerunManager, "init", fail_viewer)
    try:
        with pytest.raises(OSError, match="viewer start failed"):
            pipe.run(backend="in-process", blocking=True, duration=.01,
                     record=RecordConfig(path, mirrors=(mirror,)),
                     log_config=LogConfig(log_dir=str(tmp_path / "logs")),
                     backend_config={"rerun_config": {"mode": "spawn"}})
        assert len(handles) == 1 and handles[0].closed
        assert not path.exists()
        assert not mirror.exists()
    finally:
        for handle in handles:
            handle.close()
