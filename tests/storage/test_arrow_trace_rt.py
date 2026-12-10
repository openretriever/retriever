import pytest

pa = pytest.importorskip("pyarrow")

from retriever.storage import META_FORMAT, META_TIME, RECORDED_EVENTS_FORMAT, RECORDED_RUN_FORMAT, open_arrow_trace


def write(path, columns, fmt, **meta):
    table = pa.table(columns).replace_schema_metadata({META_FORMAT: fmt, **meta})
    with pa.OSFile(str(path), "wb") as file, pa.ipc.new_file(file, table.schema) as writer:
        writer.write_table(table)


def rows(path, times=(1., 1., 2.), **meta):
    write(path / "rows.arrow", {"t": list(times), "value": [True, None, False]}, RECORDED_RUN_FORMAT, **meta)


def events(path, **overrides):
    cols = {"row": [1, 0, 2], "time": [1., 1., 2.], "item": ["b", None, "c"], "extra": [5, 4, 3]}
    cols.update(overrides)
    write(path / "events.arrow", cols, RECORDED_EVENTS_FORMAT)


@pytest.mark.parametrize("mmap", [False, True])
def test_projection_preserves_clock_event_order_and_nulls(tmp_path, mmap):
    rows(tmp_path, **{META_TIME: "t"})
    assert open_arrow_trace(tmp_path).events is None
    events(tmp_path)
    trace = open_arrow_trace(tmp_path / "rows.arrow", columns=[], mmap=mmap)
    assert trace.rows.names == ("t",)
    assert trace.rows.times.tolist() == [1., 1., 2.]
    assert trace.events["item"].tolist() == ["b", None, "c"]
    assert trace.events["extra"].tolist() == [5, 4, 3]
    assert open_arrow_trace(tmp_path).rows["value"].tolist() == [True, None, False]


def test_present_empty_events(tmp_path):
    rows(tmp_path, **{META_TIME: "t"})
    write(tmp_path / "events.arrow", {"row": pa.array([], type=pa.int64()),
          "time": pa.array([], type=pa.float64()), "item": pa.array([], type=pa.string())},
          RECORDED_EVENTS_FORMAT)
    assert open_arrow_trace(tmp_path).events.num_rows == 0


@pytest.mark.parametrize(("column", "values"), [
    ("row", [1, 0, 3]), ("row", [-1, 0, 2]), ("row", [1., 0., 2.]), ("row", [1, None, 2]),
    ("time", [1., None, 2.]), ("time", [1., float("inf"), 2.]), ("time", [1., float("nan"), 2.]),
    ("time", ["1", "2", "3"]),
])
def test_bad_event_index_or_time(tmp_path, column, values):
    rows(tmp_path, **{META_TIME: "t"})
    events(tmp_path, **{column: values})
    with pytest.raises(ValueError, match=column):
        open_arrow_trace(tmp_path)


def test_require_declared_time_even_if_storage_infers_one(tmp_path):
    write(tmp_path / "rows.arrow", {"time_s": [0.]}, RECORDED_RUN_FORMAT)
    with pytest.raises(ValueError, match="declared"):
        open_arrow_trace(tmp_path)


@pytest.mark.parametrize("times", [[1., 0., 2.], [0., None, 1.], [0., 1., float("nan")]])
def test_validate_clock_before_projection(tmp_path, times):
    rows(tmp_path, times, **{META_TIME: "t"})
    with pytest.raises(ValueError):
        open_arrow_trace(tmp_path, columns=[])


def test_require_both_format_tags_and_item_column(tmp_path):
    write(tmp_path / "rows.arrow", {"t": [0.]}, "unknown", **{META_TIME: "t"})
    with pytest.raises(ValueError, match=RECORDED_RUN_FORMAT):
        open_arrow_trace(tmp_path)
    rows(tmp_path, **{META_TIME: "t"})
    write(tmp_path / "events.arrow", {"row": [0], "time": [0.]}, "unknown")
    with pytest.raises(ValueError, match=RECORDED_EVENTS_FORMAT):
        open_arrow_trace(tmp_path)
    write(tmp_path / "events.arrow", {"row": [0], "time": [0.]}, RECORDED_EVENTS_FORMAT)
    with pytest.raises(ValueError, match="item"):
        open_arrow_trace(tmp_path)
