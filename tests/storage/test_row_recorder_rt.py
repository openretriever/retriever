import math
from sys import float_info

import pytest

np = pytest.importorskip("numpy")


def test_row_recorder_keeps_trailing_rows_events_and_masks(tmp_path):
    pytest.importorskip("pyarrow")
    from retriever.storage import RecordReceipt, RowRecorder, Storage, open_arrow_trace

    path = tmp_path / "run"
    with RowRecorder(path, time="clock", keep_last_s=2., compression=None, metadata={"episode": "test"}) as writer:
        writer.append({"clock": 0., "body": {"box": {"vector": [1., 2.]}}})
        writer.event({"kind": "expired"})
        writer.append({"clock": 1., "body": {"box": {"vector": np.ma.array([3., 4.], mask=[False, True])}}})
        writer.event({"kind": "kept"})
        writer.append({"clock": 3., "body": {"box": {"vector": [5., 6.], "force": 9.}}})
        writer.event({"kind": "hit", "impulse": 2.})
        writer.event("done")
    assert writer.close() == RecordReceipt(path, 2, 3)
    trace = open_arrow_trace(path)
    assert trace.rows.times.tolist() == [1., 3.]
    assert trace.rows.metadata["episode"] == "test"
    assert trace.rows["body.box.force"].tolist() == [None, 9.]
    assert Storage.open(path)["body.box.vector"].tolist() == [[3., None], [5., 6.]]
    assert trace.events["row"].tolist() == [0, 1, 1]
    assert trace.events["time"].tolist() == [1., 3., 3.]
    assert trace.events["item"].tolist() == [{"kind": "kept"}, {"kind": "hit", "impulse": 2.}, "done"]
    with pytest.raises(ValueError, match="closed"):
        writer.append({"clock": 4.})


def test_row_recorder_checks_order_and_can_close_empty(tmp_path):
    pytest.importorskip("pyarrow")
    from retriever.storage import RowRecorder, open_arrow_trace

    path = tmp_path / "empty"
    writer = RowRecorder(path)
    with pytest.raises(ValueError, match="row"):
        writer.event("unattached")
    with pytest.raises(ValueError, match="finite"):
        writer.append({"time_s": float("nan")})
    assert writer.close().rows == 0
    assert open_arrow_trace(path).rows.num_rows == 0
    with RowRecorder(tmp_path / "filled") as writer:
        writer.append({"time_s": 1.})
        with pytest.raises(ValueError, match="nondecreasing"):
            writer.append({"time_s": 0.})
        writer.append({"time_s": 1.})
    assert writer.close().rows == 2


@pytest.mark.parametrize("existing", ["file", "nonempty"])
def test_row_recorder_rejects_existing_destination_on_construction(tmp_path, existing):
    from retriever.recording import detect_recording_format
    from retriever.storage import RowRecorder

    path = tmp_path / "run.recorded-run"
    if existing == "file":
        path.write_text("keep me")
    else:
        path.mkdir()
        (path / "rows.arrow").write_text("keep me")
    with pytest.raises(ValueError, match="new path or an empty directory"):
        RowRecorder(path)
    assert detect_recording_format(path) == "recorded-run"


def test_row_recorder_rechecks_destination_before_publishing(tmp_path):
    pytest.importorskip("pyarrow")
    from retriever.storage import RowRecorder

    path = tmp_path / "run.recorded-run"
    path.mkdir()
    writer = RowRecorder(path)
    writer.append({"time_s": 0.})
    marker = path / "rows.arrow"
    marker.write_text("keep me")
    with pytest.raises(ValueError, match="new path or an empty directory"):
        writer.close()
    assert marker.read_text() == "keep me"
    marker.unlink()
    assert writer.close().rows == 1


@pytest.mark.parametrize(("latest", "boundary"), [
    (.1, 0.),
    (.4, .3),
    (1000.4, math.nextafter(1000.3, -math.inf)),
])
def test_row_recorder_keeps_rows_on_the_trailing_window_boundary(tmp_path, latest, boundary):
    pytest.importorskip("pyarrow")
    from retriever.storage import RowRecorder, Storage

    path = tmp_path / "run"
    with RowRecorder(path, keep_last_s=.1) as writer:
        writer.append({"time_s": boundary - 2e-9})
        writer.append({"time_s": boundary})
        writer.append({"time_s": latest})
    assert Storage.open(path).times.tolist() == [boundary, latest]


def test_row_recorder_expires_rows_outside_short_epoch_window(tmp_path):
    pytest.importorskip("pyarrow")
    from retriever.storage import RowRecorder, Storage

    path = tmp_path / "run"
    latest = 1700000000.001
    with RowRecorder(path, keep_last_s=.0001) as writer:
        writer.append({"time_s": 1700000000.})
        writer.append({"time_s": latest})
    assert writer.close().rows == 1
    assert Storage.open(path).times.tolist() == [latest]


def test_row_recorder_keeps_cutoff_when_latest_is_near_zero(tmp_path):
    pytest.importorskip("pyarrow")
    from retriever.storage import RowRecorder, Storage

    first, latest, window = -.0337, -.0023, .0314
    path = tmp_path / "run"
    with RowRecorder(path, keep_last_s=window) as writer:
        writer.append({"time_s": first})
        writer.append({"time_s": latest})
    assert Storage.open(path).times.tolist() == [first, latest]


def test_row_recorder_zero_window_keeps_only_latest_timestamp(tmp_path):
    pytest.importorskip("pyarrow")
    from retriever.storage import RowRecorder, Storage

    latest = 1_700_000_000.
    path = tmp_path / "run"
    with RowRecorder(path, keep_last_s=0.) as writer:
        for t in (math.nextafter(latest, -math.inf), latest, latest):
            writer.append({"time_s": t})
    assert Storage.open(path).times.tolist() == [latest, latest]


@pytest.mark.parametrize(("latest", "rows"), [
    (1e308, 1),
    (math.nextafter(float_info.max / 2, math.inf), 2),
], ids=["outside", "within-tolerance"])
def test_finite_retention_window_handles_overflowing_elapsed_time(tmp_path, latest, rows):
    pytest.importorskip("pyarrow")
    from retriever.storage import RowRecorder

    writer = RowRecorder(tmp_path / "max-window.recorded-run", keep_last_s=float_info.max)
    assert math.isinf(latest - (-latest))
    for t in (-latest, latest):
        writer.append({"time_s": t})
    assert writer.close().rows == rows


def test_record_config_supports_recorded_run_and_rejects_unknown_suffix(tmp_path):
    from pathlib import Path
    from retriever.config import RecordConfig, _detect_session_recording_format

    assert _detect_session_recording_format(Path("x.recorded-run")) == "recorded-run"
    assert RecordConfig(tmp_path / "x.mcap").format == "mcap"
    assert RecordConfig(tmp_path / "x.rrd").format == "rrd"
    assert RecordConfig(tmp_path / "x.recorded-run").format == "recorded-run"
    assert RecordConfig(tmp_path / "x.mcap", mirrors=(tmp_path / "y.recorded-run",)).format == "mcap"
    with pytest.raises(ValueError, match="Unsupported persisted recording path"):
        RecordConfig(tmp_path / "x.json")
    nonempty = tmp_path / "existing.recorded-run"
    nonempty.mkdir()
    (nonempty / "marker").write_text("x")
    with pytest.raises(ValueError, match="RowRecorder: destination must be a new path or an empty directory"):
        RecordConfig(nonempty)


def test_row_recorder_event_snapshots_mutable_elements_in_masked_object_array(tmp_path):
    pytest.importorskip("pyarrow")
    from retriever.storage import RowRecorder, open_arrow_trace

    payload = {"v": [1]}
    masked = np.ma.array([payload, None], mask=[False, True], dtype=object)
    path = tmp_path / "masked-event"
    with RowRecorder(path) as writer:
        writer.append({"time_s": 0.})
        writer.event(masked)
        payload["v"].append(2)
        payload["extra"] = "mutated"

    trace = open_arrow_trace(path)
    assert trace.events["item"].tolist() == [[{"v": [1]}, None]]


@pytest.mark.parametrize(("values", "dtype"), [
    ([0, .5], "float64"),
    ([1, None, 2.5], "float64"),
    ([1., np.float64(2.)], "float64"),
    ([np.float32(.1), .25], "float64"),
    ([1, np.int64(2)], "int64"),
    ([True, np.bool_(False)], "bool"),
    ([True, 2], "int64"),  # a flag that turns into a number is stored as a number
])
def test_row_recorder_keeps_a_scalar_column_that_changes_numeric_type(tmp_path, values, dtype):
    pytest.importorskip("pyarrow")
    from retriever.storage import RecordReceipt, RowRecorder, open_arrow_trace

    path = tmp_path / "run"
    with RowRecorder(path) as writer:
        for t, value in enumerate(values):
            writer.append({"time_s": t, "u": value, "other": t})
    assert writer.close() == RecordReceipt(path, len(values), 0)
    rows = open_arrow_trace(path).rows
    assert rows["u"].dtype == np.dtype(dtype)
    assert rows["u"].tolist() == values
    assert rows["other"].tolist() == list(range(len(values)))


def test_row_recorder_keeps_nan_in_a_column_that_changes_numeric_type(tmp_path):
    pytest.importorskip("pyarrow")
    from retriever.storage import RowRecorder, open_arrow_trace

    path = tmp_path / "run"
    with RowRecorder(path) as writer:
        for t, value in enumerate([math.nan, 3]):
            writer.append({"time_s": t, "u": value})
    first, second = open_arrow_trace(path).rows["u"].tolist()
    assert math.isnan(first) and second == 3.


@pytest.mark.parametrize("values", [
    [2**53 + 1, .5], [np.int64(2**53 + 1), .5], [np.uint64(2**64 - 1), np.int64(-1)], [1, 2**64 - 1], [2**64, 1],
])
def test_storage_save_does_not_round_mixed_numbers(tmp_path, values):
    pytest.importorskip("pyarrow")
    from retriever.storage import Storage

    table = Storage.from_pylists([0., 1.], {"u": values})
    with pytest.raises(TypeError, match="encoding='json'"):
        table.save(tmp_path / "rows.arrow")
