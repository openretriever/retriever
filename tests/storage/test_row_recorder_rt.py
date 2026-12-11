import numpy as np
import pytest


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
