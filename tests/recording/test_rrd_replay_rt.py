import sys
from pathlib import Path
from types import ModuleType
from uuid import uuid4

import numpy as np
import pytest

from retriever import recording


@pytest.mark.parametrize("missing", ["rerun", "rerun.chunk", "RrdReader"])
def test_rrd_open_explains_missing_reader(tmp_path, monkeypatch, missing):
    sdk = ModuleType("rerun")
    sdk.__version__ = "0.23.4"
    monkeypatch.setitem(sys.modules, "rerun", None if missing == "rerun" else sdk)
    chunk = ModuleType("rerun.chunk") if missing == "RrdReader" else None
    monkeypatch.setitem(sys.modules, "rerun.chunk", chunk)

    with pytest.raises(ImportError, match=">=0.38,<0.46") as caught:
        recording.open_recording_reader(tmp_path / "session.rrd")

    message = str(caught.value)
    installed = "rerun-sdk is not installed" if missing == "rerun" else sdk.__version__
    assert installed in message
    assert 'pip install "retriever-core[recording]"' in message
    assert "Pixi" in message
    assert caught.value.__cause__.name == missing


def test_rrd_open_propagates_unrelated_import_error(tmp_path, monkeypatch):
    missing_dependency = ModuleNotFoundError("No module named 'pyarrow'", name="pyarrow")

    def import_module(name):
        if name == "rerun":
            return ModuleType("rerun")
        raise missing_dependency

    monkeypatch.setattr(recording, "import_module", import_module)
    with pytest.raises(ModuleNotFoundError) as caught:
        recording.open_recording_reader(tmp_path / "session.rrd")
    assert caught.value is missing_dependency


def _write_payload_rows(path, rows, *, absolute=False):
    rr = pytest.importorskip("rerun")
    stream = rr.RecordingStream("rrd-replay-regression", recording_id=uuid4())
    stream.save(path)
    try:
        for step, stamp, value in rows:
            stream.reset_time()
            if step is not None:
                stream.set_time("step", sequence=step)
            if absolute:
                stream.set_time("retriever_time", timestamp=stamp)
            else:
                stream.set_time("retriever_time", duration=stamp)
            payload = recording._serialize_rrd_replay_value(value)
            data = np.frombuffer(payload, dtype=np.uint8)
            stream.log("retriever_recording/flows/Source/output/payload", rr.Tensor(data))
            stream.flush()
    finally:
        stream.disconnect()


@pytest.mark.parametrize(
    "steps,values,expected",
    [
        ((4, 2, 4), (9, 7, 9), [(2.0, 7), (4.0, 9)]),
        ((None, None), (7, 9), [(0.0, 7), (1.0, 9)]),
    ],
    ids=["indexed-deduplicated", "unindexed"],
)
def test_rrd_replay_orders_rows_and_uses_step_time(tmp_path, steps, values, expected):
    path = tmp_path / "steps.rrd"
    _write_payload_rows(path, [(step, 0.1, value) for step, value in zip(steps, values, strict=True)])
    assert recording.open_recording_reader(path).read_node_stream("Source") == expected


@pytest.mark.parametrize(
    "steps,message",
    [
        ((4, 4), "Conflicting RRD replay rows.*step 4"),
        ((None, 0), "Mixed indexed and unindexed RRD replay rows"),
        ((0, None), "Mixed indexed and unindexed RRD replay rows"),
    ],
    ids=["conflicting-duplicate", "unindexed-first", "indexed-first"],
)
def test_rrd_replay_rejects_ambiguous_steps(tmp_path, steps, message):
    path = tmp_path / "steps.rrd"
    _write_payload_rows(path, [(steps[0], 0.1, 7), (steps[1], 0.1, 9)])
    reader = recording.open_recording_reader(path)
    with pytest.raises(RuntimeError, match=message):
        reader.read_node_stream("Source")


def test_rrd_replay_preserves_absolute_timestamps(tmp_path):
    path = tmp_path / "absolute.rrd"
    first = np.datetime64(2_000_000_042, "ns")
    second = np.datetime64(4_123_456_789, "ns")
    _write_payload_rows(path, [(2, first, 7), (5, second, 9)], absolute=True)
    assert recording.open_recording_reader(path).read_node_stream("Source") == [
        (2.000000042, 7),
        (4.123456789, 9),
    ]


def test_rrd_replay_reads_sdk_0234_recording():
    pytest.importorskip("rerun")
    path = Path(__file__).resolve().parents[1] / "fixtures" / "rrd" / "sdk-0.23.4.rrd"
    reader = recording.open_recording_reader(path)

    assert reader.list_node_ids() == ["Source"]
    spec = reader.get_stream_spec("Source")
    assert spec is not None
    assert str(spec.stream_id) == "Source/output"
    assert spec.schema.name == "int"
    assert reader.read_node_stream("Source", output_type=int) == [(0.0, 7)]
