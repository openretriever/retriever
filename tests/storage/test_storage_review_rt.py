"""Storage contracts across backends: JSON and list columns, schedules, missing values, copies."""

from __future__ import annotations

import warnings

import pytest

np = pytest.importorskip("numpy")
pa = pytest.importorskip("pyarrow")

from retriever.flow.types import Behavior  # noqa: E402
from retriever.storage import Storage, numpy_to_column  # noqa: E402

BACKENDS = ("arrow", "numpy", "python")


def _json_file(tmp_path):
    values = np.empty(3, dtype=object)
    values[:] = [{"a": 1}, None, "text"]
    arr, meta = numpy_to_column(values, encoding="json")
    schema = pa.schema([pa.field("time_s", pa.float64()), pa.field("j", arr.type, metadata=meta)])
    path = tmp_path / "json.arrow"
    Storage.from_arrow(pa.table({"time_s": [0.0, 1.0, 2.0], "j": arr}, schema=schema)).save(path)
    return path


@pytest.mark.parametrize("backend", BACKENDS)
def test_json_column_is_decoded_on_every_backend_and_round_trips(tmp_path, backend):
    path = _json_file(tmp_path)
    store = Storage.open(path, backend=backend)
    col = store.column("j")
    assert col.encoding == "json"
    assert col.tolist() == [{"a": 1}, None, "text"]
    assert list(col.numpy()) == [{"a": 1}, None, "text"]
    out = tmp_path / f"again-{backend}.arrow"
    store.save(out)
    back = Storage.open(out)
    assert back.column("j").encoding == "json"
    assert back.column("j").tolist() == [{"a": 1}, None, "text"]


def test_backend_environment_variable_keeps_json_columns(tmp_path, monkeypatch):
    path = _json_file(tmp_path)
    for backend in ("numpy", "python"):
        monkeypatch.setenv("RETRIEVER_STORAGE_BACKEND", backend)
        store = Storage.open(path)
        assert store.backend == backend
        assert store.column("j").arrow().to_pylist() == ['{"a": 1}', None, '"text"']


@pytest.mark.parametrize("backend", ("numpy", "python"))
def test_list_item_nulls_survive_other_backends(tmp_path, backend):
    lists = pa.array([[1.0, None], [2.0], None], type=pa.list_(pa.float64()))
    Storage.from_arrow(pa.table({"time_s": [0.0, 1.0, 2.0], "l": lists})).save(tmp_path / "a.arrow")
    store = Storage.open(tmp_path / "a.arrow", backend=backend)
    assert store.column("l").tolist() == [[1.0, None], [2.0], None]
    store.save(tmp_path / "b.arrow")
    assert Storage.open(tmp_path / "b.arrow").column("l").tolist() == [[1.0, None], [2.0], None]
    first = store.behavior("l").at(0.0)
    assert np.ma.getmaskarray(first).tolist() == [False, True]


def test_python_lists_with_none_items():
    store = Storage.from_pylists([0.0, 1.0], {"l": [[1.0, None], [2.0]]})
    assert store.to_arrow().column("l").to_pylist() == [[1.0, None], [2.0]]


def test_python_backend_holds_masked_tensors(tmp_path):
    x = np.ma.array(np.arange(12.0).reshape(3, 2, 2), mask=False)
    x.mask[1, 0, 0] = True
    Storage.from_numpy([0.0, 1.0, 2.0], {"x": x}).save(tmp_path / "t.arrow")
    py = Storage.open(tmp_path / "t.arrow", backend="python")
    assert py.column("x").tolist()[1] == [[None, 5.0], [6.0, 7.0]]
    got = py.column("x").numpy()
    assert got.shape == (3, 2, 2) and np.ma.getmaskarray(got)[1].tolist() == [[True, False], [False, False]]
    py.save(tmp_path / "t2.arrow")
    assert Storage.open(tmp_path / "t2.arrow").column("x").tolist() == py.column("x").tolist()


def test_nullable_counts_element_nulls_on_every_backend(tmp_path):
    x = np.ma.array(np.ones((3, 2)), mask=[[0, 1], [0, 0], [0, 0]])
    Storage.from_numpy(np.arange(3.0), {"x": x}).save(tmp_path / "e.arrow", compression=None)
    for backend in BACKENDS:
        assert Storage.open(tmp_path / "e.arrow", backend=backend).schema["x"].nullable, backend


@pytest.mark.parametrize("backend", BACKENDS)
def test_views_over_the_same_rows_share_one_schedule(backend):
    t = np.arange(5.0)
    store = Storage.from_numpy(t, {"a": t > 1, "b": t > 2}, backend=backend)
    a, b = store.select("a").behavior("a"), store.select("b").behavior("b")
    assert a.schedule == b.schedule == store.behavior("a").schedule
    assert (a & b).held_for(1.0).at(4.0) is True
    w1, w2 = store.between(1, 5), store.between(1, 5)
    assert w1.times is w2.times
    assert (w1.behavior("a") & w2.behavior("b")).held_for(1.0).at(4.0) is True
    assert store.rows(0, 5).times is store.times
    assert store.rows(0, 4).times is not store.times


def test_nan_ingest_parity_between_storage_and_sampled():
    t = np.round(np.arange(0.0, 2.01, 0.1), 10)
    ok = np.ones_like(t)
    ok[3:6] = np.nan
    via_storage = Storage.from_numpy(t, {"ok": ok}).behavior("ok")
    via_sampled = Behavior.sampled(t, ok)
    for window in (0.2, 0.5):
        a, b = via_storage.held_for(window), via_sampled.held_for(window)
        assert [a.at(x) for x in t] == [b.at(x) for x in t]
    assert (via_storage | False).at(0.4) is None and (via_sampled | False).at(0.4) is None
    assert [via_storage.latch().at(x) for x in t] == [via_sampled.latch().at(x) for x in t]


def test_events_follow_the_behavior_missing_rule():
    values = np.ma.array([1.0, np.nan, 3.0], mask=[0, 0, 1])
    for backend in BACKENDS:
        store = Storage.from_numpy(np.arange(3.0), {"x": values}, backend=backend)
        events = list(store.events("x").events())
        assert events == [(0.0, 1.0), (1.0, None), (2.0, None)], backend
        assert [store.behavior("x").at(t) for t, _ in events] == [v for _, v in events]
    grid = Storage.from_numpy(np.arange(2.0), {"g": np.array([[1.0, np.nan], [2.0, 3.0]])})
    first = list(grid.events("g").events())[0][1]
    assert np.ma.getmaskarray(first).tolist() == [False, True]


def test_numpy_backend_is_read_only_and_owns_its_times():
    x = np.array([1.0, 2.0, 3.0])
    t = np.array([0.0, 1.0, 2.0])
    store = Storage.from_numpy(t, {"x": x, "m": np.ma.array(x, mask=[0, 1, 0])})
    with pytest.raises(ValueError):
        store.column("x").numpy()[0] = 99.0
    with pytest.raises(ValueError):
        store.column("m").numpy()[0] = 99.0
    t[2] = -5.0
    assert store.times.tolist() == [0.0, 1.0, 2.0]


def test_copy_writeability():
    x = np.array([1.0, 2.0, 3.0])
    numpy_copy = Storage.from_numpy(np.arange(3.0), {"x": x}).copy()
    values = numpy_copy.column("x").numpy()
    assert values.flags.writeable and not np.shares_memory(values, x)
    arrow = Storage.from_numpy(np.arange(3.0), {"x": x}, backend="arrow")
    assert not arrow.copy().column("x").numpy().flags.writeable  # Arrow arrays are immutable
    assert arrow.copy(backend="numpy").column("x").numpy().flags.writeable


def test_copy_writable_object_column_reclassifies_after_edit(tmp_path):
    vals = np.empty(1, dtype=object)
    vals[0] = ["red"]
    store = Storage.from_numpy(np.array([0.0]), {"vals": vals})
    assert store.column("vals").encoding == "string_list"  # inferred before copy()
    assert "vals" not in store._encodings

    copied = store.copy()
    assert "vals" not in copied._encodings
    copied.column("vals").numpy()[0] = [123]
    assert copied.column("vals").encoding is None
    assert copied.column("vals").tolist() == [[123]]
    int_path = tmp_path / "edited_int.arrow"
    copied.save(int_path)
    reopened_int = Storage.open(int_path)
    assert reopened_int.to_arrow().schema.field("vals").type == pa.list_(pa.int64())
    assert reopened_int.column("vals").tolist() == [[123]]

    control_blue = store.copy()
    control_blue.column("vals").numpy()[0] = ["blue"]
    blue_path = tmp_path / "edited_blue.arrow"
    control_blue.save(blue_path)
    reopened_blue = Storage.open(blue_path)
    assert reopened_blue.to_arrow().schema.field("vals").type == pa.list_(pa.string())
    assert reopened_blue.column("vals").tolist() == [["blue"]]

    control_empty = store.copy()
    control_empty.column("vals").numpy()[0] = []
    assert control_empty.column("vals").encoding is None
    empty_path = tmp_path / "edited_empty.arrow"
    control_empty.save(empty_path)
    reopened_empty = Storage.open(empty_path)
    assert reopened_empty.to_arrow().schema.field("vals").type == pa.list_(pa.float64())
    assert reopened_empty.column("vals").tolist() == [[]]

    # Negative-cache control: start from [], read encoding before copy(), then write ["blue"]
    empty_vals = np.empty(1, dtype=object)
    empty_vals[0] = []
    empty_store = Storage.from_numpy(np.array([0.0]), {"vals": empty_vals})
    assert empty_store.column("vals").encoding is None
    assert "vals" not in empty_store._encodings
    edited_blue = empty_store.copy()
    assert "vals" not in edited_blue._encodings
    edited_blue.column("vals").numpy()[0] = ["blue"]
    assert edited_blue.column("vals").encoding == "string_list"
    neg_path = tmp_path / "edited_from_empty.arrow"
    edited_blue.save(neg_path)
    reopened_neg = Storage.open(neg_path)
    assert reopened_neg.to_arrow().schema.field("vals").type == pa.list_(pa.string())
    assert reopened_neg.column("vals").tolist() == [["blue"]]


def test_inferred_encoding_cache_is_separated_and_readonly_copies_preserve_string_list(tmp_path):
    vals = np.empty(2, dtype=object)
    vals[0] = ["red"]
    vals[1] = [123]
    mixed = Storage.from_numpy(np.array([0.0, 1.0]), {"vals": vals})
    assert mixed.column("vals").encoding is None
    assert mixed.rows(0, 1).column("vals").encoding == "string_list"
    assert mixed.rows(1, 2).column("vals").encoding is None
    assert "vals" not in mixed._encodings

    np_ro = Storage.from_pylists([0.0], {"vals": [["red"]]}, backend="numpy")
    assert np_ro.column("vals").encoding == "string_list"
    assert "vals" not in np_ro._encodings
    assert np_ro.copy(backend="arrow").to_arrow().schema.field("vals").type == pa.list_(pa.string())

    py_ro = Storage.from_pylists([0.0], {"vals": [["red"]]}, backend="python")
    assert py_ro.column("vals").encoding == "string_list"
    assert "vals" not in py_ro._encodings
    py_copy = py_ro.copy()
    assert py_copy.column("vals").encoding == "string_list"
    assert py_copy.to_arrow().schema.field("vals").type == pa.list_(pa.string())

    # Explicit Arrow list<string> (even when all rows are empty lists) stays explicit across copies.
    arrow_empty = Storage.from_arrow(
        pa.table({"time_s": [0.0], "vals": pa.array([[]], type=pa.list_(pa.string()))})
    )
    np_from_arrow = arrow_empty.copy(backend="numpy")
    assert np_from_arrow._encodings["vals"] == "string_list"
    assert np_from_arrow.column("vals").encoding == "string_list"
    path = tmp_path / "explicit_empty_string_list.arrow"
    np_from_arrow.save(path)
    assert Storage.open(path).to_arrow().schema.field("vals").type == pa.list_(pa.string())


def test_copy_isolates_nested_lists_from_source_encoding_cache():
    vals = np.empty(1, dtype=object)
    vals[0] = ["red"]
    store = Storage.from_numpy(np.array([0.0]), {"vals": vals})
    assert store.column("vals").encoding == "string_list"

    copied = store.copy()
    copied.column("vals").numpy()[0][0] = 123
    assert store.column("vals").tolist() == [["red"]]
    assert store.column("vals").encoding == "string_list"
    assert store.to_arrow().schema.field("vals").type == pa.list_(pa.string())
    assert copied.column("vals").encoding is None
    assert copied.to_arrow().schema.field("vals").type == pa.list_(pa.int64())


def test_column_index_takes_sample_dims_only():
    store = Storage.from_numpy(np.arange(3.0), {"pose": np.arange(21.0).reshape(3, 7)})
    assert store.column("pose")[..., :3].numpy().tolist() == [[0, 1, 2], [7, 8, 9], [14, 15, 16]]
    assert store.column("pose")[:3].shape == (3,)
    with pytest.raises(IndexError):
        store.column("pose")[:, :3]  # the row axis is implied


def test_null_typed_column_without_metadata_is_an_object_column():
    store = Storage.from_arrow(pa.table({"time_s": pa.array([0.0, 1.0]), "z": pa.nulls(2)}))
    assert store.schema["z"].dtype is None and store.schema["z"].shape is None
    values = store.column("z").numpy()
    assert values.dtype == object and values.tolist() == [None, None]


def test_multi_batch_file_warns_that_it_copies(tmp_path):
    table = pa.table({"time_s": np.arange(10.0), "v": np.arange(10.0)})
    with pa.ipc.new_file(str(tmp_path / "mb.arrow"), table.schema) as writer:
        writer.write_table(table, max_chunksize=3)
    with pytest.warns(RuntimeWarning, match="4 record batches"):
        store = Storage.open(tmp_path / "mb.arrow")
    assert store.column("v").numpy().tolist() == list(range(10))
    Storage.from_arrow(table).save(tmp_path / "one.arrow", compression=None)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        Storage.open(tmp_path / "one.arrow")


def test_select_keeps_a_repeated_name_once():
    store = Storage.from_numpy(np.arange(2.0), {"x": np.arange(2.0), "y": np.arange(2.0)})
    assert store.select("y", "x", "y").names == ("time_s", "y", "x")
    assert store.select("x", "x").to_arrow().schema.names == ["time_s", "x"]


def test_dlpack_copy_and_device(tmp_path):
    Storage.from_numpy(np.arange(3.0), {"v": np.arange(3.0)}).save(tmp_path / "f.arrow", compression=None)
    col = Storage.open(tmp_path / "f.arrow").column("v")
    shared = np.from_dlpack(col)
    assert shared.tolist() == [0.0, 1.0, 2.0] and np.shares_memory(shared, col.numpy())

    class Copied:
        def __dlpack__(self, **kw):
            return col.__dlpack__(copy=True, **kw)

        def __dlpack_device__(self):
            return col.__dlpack_device__()

    copied = np.from_dlpack(Copied())
    assert copied.tolist() == [0.0, 1.0, 2.0] and not np.shares_memory(copied, col.numpy())
    with pytest.raises(BufferError):
        col.__dlpack__(dl_device=(2, 0))


@pytest.mark.parametrize("backend", BACKENDS)
def test_from_numpy_rejects_masked_timestamps(backend):
    times = np.ma.array([0.0, 1.0], mask=[False, True])
    with pytest.raises(ValueError, match="nulls"):
        Storage.from_numpy(times, {"x": np.array([1.0, 2.0])}, backend=backend)


def test_from_numpy_unions_masked_column_and_external_masks(tmp_path):
    values = np.ma.array([42, 12, 7], mask=[True, False, False])
    masks = {"x": [False, True, False]}
    for backend in BACKENDS:
        store = Storage.from_numpy([0.0, 1.0, 2.0], {"x": values}, masks=masks, backend=backend)
        assert store.column("x").tolist() == [None, None, 7], backend
        got = store.column("x").numpy()
        assert np.ma.getmaskarray(got).tolist() == [True, True, False], backend
    arrow_store = Storage.from_numpy([0.0, 1.0, 2.0], {"x": values}, masks=masks, backend="arrow")
    path = tmp_path / "union.arrow"
    arrow_store.save(path)
    back = Storage.open(path)
    assert back.column("x").tolist() == [None, None, 7]
    assert np.ma.getmaskarray(back.column("x").numpy()).tolist() == [True, True, False]
    with pytest.raises(ValueError, match="shape"):
        Storage.from_numpy([0.0, 1.0, 2.0], {"x": values}, masks={"x": [False, True]})


def test_from_pylists_rejects_time_column_collision():
    with pytest.raises(ValueError, match="time column's name"):
        Storage.from_pylists([0.0, 1.0], {"time_s": [9.0, 10.0]})
    with pytest.raises(ValueError, match="time column's name"):
        Storage.from_pylists([0.0, 1.0], {"t": [9.0, 10.0]}, time="t")


@pytest.mark.parametrize("backend", BACKENDS)
def test_chained_column_indexing_applies_each_step_to_sample_dims(backend):
    arr = np.arange(24).reshape(2, 3, 4)
    store = Storage.from_numpy([0.0, 1.0], {"x": arr}, backend=backend)
    sliced = store["x"][:2][1]
    assert sliced.shape == (4,)
    assert sliced.numpy().tolist() == [[4, 5, 6, 7], [16, 17, 18, 19]]
    assert sliced.tolist() == [[4, 5, 6, 7], [16, 17, 18, 19]]
    assert sliced.behavior().at(1.0).tolist() == [16, 17, 18, 19]
    assert [v.tolist() for _, v in sliced.events().events()] == [[4, 5, 6, 7], [16, 17, 18, 19]]
    assert store["x"][..., :2][0].numpy().tolist() == [[0, 1], [12, 13]]
    assert store["x"][None][0].shape == (3, 4)
    with pytest.raises(IndexError):
        _ = store["x"][:2][2]
