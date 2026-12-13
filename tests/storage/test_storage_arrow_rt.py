"""Arrow storage: zero-copy views, nulls and masks, bool8, slicing, streams, backends."""

from __future__ import annotations

import json
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pa = pytest.importorskip("pyarrow")

from retriever.flow.types import Behavior, EventStream  # noqa: E402
from retriever.storage import (  # noqa: E402
    BACKEND_ENV,
    META_FORMAT,
    META_TIME,
    RECORDED_RUN_FORMAT,
    Storage,
    column_to_numpy,
    numpy_to_column,
    recorded_run_metadata,
)

SRC = str(Path(__file__).resolve().parents[2] / "src")


def _inside(arr, buffer) -> bool:
    """True when the numpy data pointer lies inside an Arrow buffer (for example a file mapping)."""
    ptr = np.ma.getdata(arr).__array_interface__["data"][0]
    return buffer.address <= ptr < buffer.address + buffer.size


def _sample(n: int = 8):
    times = np.arange(n) * 0.5
    columns = dict(
        speed=np.linspace(0.0, 1.0, n),
        steps=np.arange(n, dtype=np.int64) * 10,
        closed=np.arange(n) % 3 == 0,
        pose=np.arange(n * 7, dtype=np.float32).reshape(n, 7),
        grid=np.arange(n * 6, dtype=np.int32).reshape(n, 2, 3),
    )
    return times, columns


@pytest.fixture
def plain_file(tmp_path):
    times, columns = _sample()
    path = tmp_path / "rows.arrow"
    Storage.from_numpy(times, columns).save(path, compression=None)
    return path, times, columns


# -- zero-copy -----------------------------------------------------------------


def test_uncompressed_mmap_columns_are_views_of_the_mapping(plain_file):
    path, times, columns = plain_file
    store = Storage.open(path)
    assert store.backend == "arrow"
    for name in ("time_s", "speed", "steps", "closed", "pose", "grid"):
        values = store.column(name).numpy()
        assert _inside(values, store._buffer), name
        assert not values.flags.writeable, name
    np.testing.assert_array_equal(store.times, times)
    np.testing.assert_array_equal(store.column("pose").numpy(), columns["pose"])
    assert store.column("closed").numpy().dtype == bool
    assert store.schema["grid"].shape == (2, 3)
    assert store.schema["grid"].dtype == np.int32


def test_times_is_one_shared_readonly_object(plain_file):
    store = Storage.open(plain_file[0])
    assert store.times is store.times
    assert not store.times.flags.writeable
    speed, closed = store.behavior("speed"), store.behavior("closed")
    assert speed.schedule == closed.schedule  # one schedule for every column of one storage
    assert speed.schedule() is store.times


def test_slices_and_windows_stay_inside_the_mapping(plain_file):
    store = Storage.open(plain_file[0])
    window = store.between(1.0, 2.5)
    assert window.num_rows == 3
    np.testing.assert_array_equal(window.times, [1.0, 1.5, 2.0])
    for name in ("speed", "closed", "pose"):
        assert _inside(window.column(name).numpy(), store._buffer), name
    np.testing.assert_array_equal(window.column("pose").numpy(), plain_file[2]["pose"][2:5])


def test_compressed_file_is_decompressed_into_process_memory(tmp_path):
    times, columns = _sample()
    path = tmp_path / "rows.arrow"
    Storage.from_numpy(times, columns).save(path)  # zstd by default
    store = Storage.open(path)
    values = store.column("speed").numpy()
    assert not _inside(values, store._buffer)
    np.testing.assert_array_equal(values, columns["speed"])
    assert not values.flags.writeable  # still read-only


def test_numpy_to_arrow_is_zero_copy_for_contiguous_input():
    data = np.arange(10.0)
    arr, meta = numpy_to_column(data)
    assert arr.buffers()[1].address == data.__array_interface__["data"][0]
    assert json.loads(meta["retriever.shape"]) == []
    tensor = np.arange(12.0).reshape(4, 3)
    arr, meta = numpy_to_column(tensor)
    assert isinstance(arr.type, pa.FixedShapeTensorType)
    assert json.loads(meta["retriever.shape"]) == [3]
    assert np.shares_memory(column_to_numpy(arr), tensor)


@pytest.mark.parametrize("encoding", [None, "json"])
def test_arrow_string_lists_round_trip(encoding):
    rows = [["red", None], None, [], ["blue"], [None]]
    values = np.empty(len(rows), dtype=object)
    values[:] = rows
    arr, _ = numpy_to_column(values, encoding=encoding)
    assert arr.type == (pa.list_(pa.string()) if encoding is None else pa.string())
    restored = column_to_numpy(arr, encoding=encoding)
    assert restored.shape == values.shape and restored.dtype == object
    assert restored.tolist() == rows
    assert column_to_numpy(arr.slice(1, 3), encoding=encoding).tolist() == rows[1:4]


def test_arrow_string_list_mixed_items_require_json():
    values = np.empty(2, dtype=object)
    values[:] = [["text", 8], []]
    with pytest.raises(TypeError, match="pass encoding='json'"):
        numpy_to_column(values)
    arr, _ = numpy_to_column(values, encoding="json")
    assert column_to_numpy(arr, encoding="json").tolist() == values.tolist()


def test_storage_saves_and_opens_arrow_string_lists(tmp_path):
    rows = [["red", None], None, [], ["blue"]]
    values = np.empty(len(rows), dtype=object)
    values[:] = rows
    path = tmp_path / "labels.arrow"
    Storage.from_numpy(np.arange(len(rows)), {"labels": values}).save(path, compression=None)
    col = Storage.open(path)["labels"]
    assert col.arrow().type == pa.list_(pa.string())
    assert col.numpy().tolist() == col.tolist() == rows
    assert col.row_mask().tolist() == [False, True, False, False]


@pytest.mark.parametrize("backend,start,stop", [
    ("numpy", 1, 3), ("python", 1, 3), ("numpy", 1, 2), ("python", 1, 2),
])
def test_storage_preserves_string_list_type_when_resaving_a_view(tmp_path, backend, start, stop):
    rows = [["red", None], None, [], ["blue"]]
    values = np.empty(len(rows), dtype=object)
    values[:] = rows
    path = tmp_path / "labels.arrow"
    Storage.from_numpy(np.arange(len(rows)), {"labels": values}).save(path, compression=None)
    field = pa.ipc.open_file(str(path)).schema.field("labels")
    assert field.type == pa.list_(pa.string())
    view = Storage.open(path, backend=backend).rows(start, stop)
    sliced = tmp_path / "sliced.arrow"
    view.save(sliced, compression=None)
    restored = Storage.open(sliced)["labels"]
    assert restored.arrow().type == field.type
    assert field.metadata[b"retriever.encoding"] == b"string_list"
    assert restored.dtype is None
    assert restored.tolist() == rows[start:stop]


def test_storage_preserves_unmarked_arrow_string_lists():
    array = pa.array([[], None], type=pa.list_(pa.string()))
    table = pa.table({"labels": array})
    store = Storage.from_arrow(table, backend="numpy")
    restored = store.to_arrow()
    assert restored.schema.field("labels").type == array.type
    assert restored["labels"].to_pylist() == [[], None]


def test_arrow_string_list_accepts_one_dimensional_numpy_rows_and_tuples():
    values = np.empty(4, dtype=object)
    values[:] = [np.array(["red"], dtype="U"), np.array(["blue", None], dtype=object), ("green",), []]
    arr, meta = numpy_to_column(values)
    assert arr.type == pa.list_(pa.string())
    assert column_to_numpy(arr, encoding=meta["retriever.encoding"]).tolist() == [
        ["red"], ["blue", None], ["green"], [],
    ]


def test_share_maps_the_same_file_in_another_process(tmp_path):
    times, columns = _sample()
    store = Storage.from_numpy(times, columns)
    path = store.share(tmp_path)
    code = textwrap.dedent(
        f"""
        import sys, numpy as np
        sys.path.insert(0, {SRC!r})
        from retriever.storage import Storage
        s = Storage.open({str(path)!r})
        v = s.column("pose").numpy()
        ptr = v.__array_interface__["data"][0]
        b = s._buffer
        print(int(b.address <= ptr < b.address + b.size), float(v.sum()))
        """
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    inside, total = out.stdout.split()
    assert inside == "1"
    assert float(total) == float(columns["pose"].sum())
    path.unlink()


def test_dlpack_shares_memory_and_refuses_nulls(plain_file):
    store = Storage.open(plain_file[0])
    col = store.column("speed")
    via = np.from_dlpack(col)
    assert np.shares_memory(via, col.numpy())
    masked = Storage.from_numpy([0.0, 1.0], {"x": np.ma.array([1.0, 2.0], mask=[0, 1])}, backend="arrow")
    with pytest.raises(BufferError):
        masked.column("x").__dlpack__()


# -- nulls and masks -------------------------------------------------------------


def test_null_round_trips(tmp_path):
    n = 5
    times = np.arange(n, dtype=float)
    speed = np.ma.array(np.arange(n, dtype=float), mask=[0, 1, 0, 0, 1])
    count = np.ma.array(np.arange(n, dtype=np.int64), mask=[1, 0, 0, 0, 0])
    flag = np.ma.array(np.array([1, 0, 1, 0, 1], bool), mask=[0, 0, 1, 0, 0])
    # Row 1 is null as a whole; row 3 has one null element.
    pose_mask = np.zeros((n, 3), bool)
    pose_mask[1] = True
    pose_mask[3, 2] = True
    pose = np.ma.array(np.arange(n * 3, dtype=np.float32).reshape(n, 3), mask=pose_mask)
    names = np.array(["a", None, "c", "d", None], dtype=object)
    store = Storage.from_numpy(times, dict(speed=speed, count=count, flag=flag, pose=pose, names=names))
    path = tmp_path / "nulls.arrow"
    store.save(path)
    back = Storage.open(path)
    for name, original in dict(speed=speed, count=count, flag=flag, pose=pose).items():
        got = back.column(name).numpy()
        assert np.ma.isMaskedArray(got), name
        assert got.dtype == original.dtype, name
        np.testing.assert_array_equal(np.ma.getmaskarray(got), np.ma.getmaskarray(original), err_msg=name)
        np.testing.assert_array_equal(got.compressed(), original.compressed(), err_msg=name)
        assert back.schema[name].nullable
    np.testing.assert_array_equal(back.column("pose").row_mask(), [False, True, False, False, False])
    assert list(back.column("names").numpy()) == ["a", None, "c", "d", None]
    field = back.to_arrow().schema.field("flag")
    assert field.type == pa.bool8()


def test_validity_is_applied_to_tensor_data():
    """to_numpy_ndarray() ignores validity; the reader must not."""
    data = np.arange(12.0).reshape(4, 3)
    fsl = pa.FixedSizeListArray.from_arrays(pa.array(data.reshape(-1)), 3,
                                            mask=pa.array([False, True, False, False]))
    arr = pa.ExtensionArray.from_storage(pa.fixed_shape_tensor(pa.float64(), [3]), fsl)
    try:
        assert arr.to_numpy_ndarray()[1].tolist() == [3.0, 4.0, 5.0]  # the trap (older pyarrow)
    except pa.ArrowInvalid:
        pass  # newer pyarrow refuses nulls here instead of ignoring them
    got = column_to_numpy(arr)
    assert np.ma.getmaskarray(got)[1].all() and not np.ma.getmaskarray(got)[[0, 2, 3]].any()


def test_variable_length_lists(tmp_path):
    rows = np.empty(4, dtype=object)
    rows[0] = np.array([1, 2], dtype=np.int32)
    rows[1] = None
    rows[2] = np.array([], dtype=np.int32)
    rows[3] = np.array([4, 5, 6], dtype=np.int32)
    store = Storage.from_numpy(np.arange(4.0), {"ids": rows})
    path = tmp_path / "lists.arrow"
    store.save(path)
    back = Storage.open(path)
    assert back.schema["ids"].dtype == np.int32 and back.schema["ids"].shape is None
    got = back.column("ids").numpy()
    assert got[1] is None
    assert [list(v) for v in got[[0, 2, 3]]] == [[1, 2], [], [4, 5, 6]]
    window = back.rows(2, 4).column("ids").numpy()  # sliced list array keeps absolute offsets
    assert [list(v) for v in window] == [[], [4, 5, 6]]
    assert back.behavior("ids").shape is None


def test_json_encoded_column_round_trip(tmp_path):
    values = np.empty(3, dtype=object)
    values[:] = [{"a": 1, "b": [1, 2]}, None, {"a": 2}]
    arr, meta = numpy_to_column(values, encoding="json")
    table = pa.table({"time_s": pa.array([0.0, 1.0, 2.0])})
    table = table.append_column(pa.field("state", arr.type, metadata=meta), arr)
    path = tmp_path / "json.arrow"
    Storage.from_arrow(table).save(path)
    got = Storage.open(path).column("state").numpy()
    assert list(got) == [{"a": 1, "b": [1, 2]}, None, {"a": 2}]
    with pytest.raises(TypeError, match="encoding='json'"):
        numpy_to_column(values)


def test_all_null_columns_keep_dtype_and_shape(tmp_path):
    n = 4
    empty = np.ma.array(np.zeros((n, 2), np.float32), mask=True)
    store = Storage.from_numpy(np.arange(n, dtype=float), {"empty": empty})
    path = tmp_path / "empty.arrow"
    store.save(path)
    back = Storage.open(path)
    got = back.column("empty").numpy()
    assert got.dtype == np.float32 and got.shape == (n, 2) and np.ma.getmaskarray(got).all()
    b = back.behavior("empty")
    assert (b.dtype, b.shape) == (np.float32, (2,))
    assert b.at(1.0) is not None and np.ma.getmaskarray(b.at(1.0)).all()

    # A column of Arrow null type has no dtype; the field metadata gives it back.
    field = pa.field("held_since", pa.null(), metadata={"retriever.dtype": "int64", "retriever.shape": "[]"})
    table = pa.Table.from_arrays([pa.array(np.arange(n, dtype=float)), pa.nulls(n)],
                                 schema=pa.schema([pa.field("time_s", pa.float64()), field]))
    nulls = Storage.from_arrow(table)
    got = nulls.column("held_since").numpy()
    assert got.dtype == np.int64 and np.ma.getmaskarray(got).all()
    b = nulls.behavior("held_since")
    assert b.dtype == np.int64 and b.shape == () and b.at(2.0) is None


def test_nan_is_missing_at_ingest_but_kept_in_the_file(tmp_path):
    values = np.array([1.0, np.nan, 3.0])
    store = Storage.from_numpy([0.0, 1.0, 2.0], {"x": values})
    path = tmp_path / "nan.arrow"
    store.save(path)
    back = Storage.open(path)
    raw = back.column("x").numpy()
    assert not np.ma.isMaskedArray(raw) and np.isnan(raw[1])   # file value stays NaN (not null)
    b = back.behavior("x")
    assert b.at(1.5) is None and b.at(2.0) == 3.0                 # NaN reads as missing


# -- bool8 -------------------------------------------------------------------------


def test_bool8_is_zero_copy_and_plain_bool_copies(tmp_path):
    flags = np.array([True, False, True, True])
    arr, meta = numpy_to_column(flags)
    assert arr.type == pa.bool8()
    assert meta["retriever.dtype"] == "bool"
    assert np.shares_memory(column_to_numpy(arr), flags)
    packed = pa.array(flags)                       # plain Arrow bool: bit-packed
    got = column_to_numpy(packed)
    assert got.dtype == bool and got.tolist() == flags.tolist()
    with_null = pa.ExtensionArray.from_storage(
        pa.bool8(), pa.array(np.array([1, 0, 1], np.int8), mask=np.array([False, True, False])))
    got = column_to_numpy(with_null)
    assert got.dtype == bool and np.ma.getmaskarray(got).tolist() == [False, True, False]
    assert got[0] and got[2]


def test_bool_tensor_round_trip(tmp_path):
    grid = np.array([[True, False], [False, False], [True, True]])
    store = Storage.from_numpy([0.0, 1.0, 2.0], {"grid": grid})
    path = tmp_path / "grid.arrow"
    store.save(path, compression=None)
    back = Storage.open(path)
    got = back.column("grid").numpy()
    assert got.dtype == bool and got.tolist() == grid.tolist()
    assert _inside(got, back._buffer)


# -- views -------------------------------------------------------------------------


def test_rows_between_select_and_column_index(plain_file):
    path, times, columns = plain_file
    store = Storage.open(path)
    assert store.rows(-2, None).times.tolist() == times[-2:].tolist()
    assert store.rows(3, 1).num_rows == 0
    assert store.between(1.0, 1.0).num_rows == 0
    assert store.between(-5.0, 100.0).num_rows == len(times)
    assert store.between(1.0, 2.0).times.tolist() == [1.0, 1.5]     # half-open [t0, t1)
    sel = store.select("pose")
    assert sel.names == ("time_s", "pose")
    with pytest.raises(KeyError):
        sel.column("speed")
    xyz = store.column("pose")[..., :3]
    assert xyz.shape == (3,)
    assert np.shares_memory(xyz.numpy(), store.column("pose").numpy())
    np.testing.assert_array_equal(xyz.numpy(), columns["pose"][:, :3])
    nested = store.rows(2, 6).between(1.5, 2.6)
    assert nested.times.tolist() == [1.5, 2.0, 2.5]


def test_sliced_tensor_applies_element_nulls_of_its_own_rows():
    n = 6
    mask = np.zeros((n, 2), bool)
    mask[4, 1] = True
    values = np.ma.array(np.arange(n * 2, dtype=float).reshape(n, 2), mask=mask)
    store = Storage.from_numpy(np.arange(n, dtype=float), {"v": values}, backend="arrow")
    got = store.rows(3, 6).column("v").numpy()
    np.testing.assert_array_equal(np.ma.getmaskarray(got), mask[3:6])


def test_copy_owns_its_memory(plain_file):
    store = Storage.open(plain_file[0])
    window = store.rows(1, 4)
    owned = window.copy()
    assert not _inside(owned.column("speed").numpy(), store._buffer)
    np.testing.assert_array_equal(owned.column("speed").numpy(), window.column("speed").numpy())
    times, columns = _sample()
    values = Storage.from_numpy(times, columns).rows(0, 3).copy().column("speed").numpy()
    assert values.flags.writeable and not np.shares_memory(values, columns["speed"])


# -- streams ------------------------------------------------------------------------


def test_streams_are_views_with_column_metadata(plain_file):
    store = Storage.open(plain_file[0])
    pose = store.behavior("pose")
    assert isinstance(pose, Behavior)
    assert (pose.dtype, pose.shape) == (np.float32, (7,))
    np.testing.assert_array_equal(pose.at(1.2), plain_file[2]["pose"][2])
    assert np.shares_memory(pose.expr.params["values"], store.column("pose").numpy())
    closed = store.behavior("closed")
    assert (closed.dtype, closed.shape) == (np.dtype(bool), ())
    held = closed.held_time()
    assert held.at(0.0) == 0.0
    ev = store.events("steps")
    assert isinstance(ev, EventStream)
    assert (ev.dtype, ev.shape) == (np.int64, ())
    assert ev.between(1.0, 2.0).events() == [(1.0, 20), (1.5, 30)]
    assert ev.events()[0] == (0.0, 0)


def test_time_axis_is_validated_once():
    with pytest.raises(ValueError, match="sorted"):
        Storage.from_numpy([0.0, 2.0, 1.0], {"x": [1, 2, 3]})
    with pytest.raises(ValueError, match="finite"):
        Storage.from_numpy([0.0, np.nan, 1.0], {"x": [1, 2, 3]})
    with pytest.raises(ValueError, match="rows"):
        Storage.from_numpy([0.0, 1.0], {"x": [1, 2, 3]})


# -- recorded-run format and backends ---------------------------------------------


def test_recorded_run_schema_metadata(tmp_path):
    meta = recorded_run_metadata(time="t", extra={"quaternion_order": "xyzw"})
    store = Storage.from_numpy([0.0, 0.1], {"x": [1.0, 2.0]}, time="t", metadata=meta)
    path = tmp_path / "run"
    path.mkdir()
    store.save(path / "rows.arrow")
    schema = pa.ipc.open_file(str(path / "rows.arrow")).schema
    smeta = {k.decode(): v.decode() for k, v in schema.metadata.items()}
    assert smeta[META_FORMAT] == RECORDED_RUN_FORMAT
    assert smeta[META_TIME] == "t" and smeta["quaternion_order"] == "xyzw"
    assert not schema.field("t").nullable
    back = Storage.open(path)                       # a directory opens rows.arrow
    assert back.time_name == "t" and back.times.tolist() == [0.0, 0.1]


def test_backend_choice_order(tmp_path, monkeypatch):
    times, columns = _sample()
    path = tmp_path / "rows.arrow"
    Storage.from_numpy(times, columns).save(path)
    monkeypatch.delenv(BACKEND_ENV, raising=False)
    assert Storage.open(path).backend == "arrow"                   # auto from the file type
    assert Storage.from_numpy(times, columns).backend == "numpy"   # auto from the input type
    assert Storage.from_pylists([0.0], {"x": [1]}).backend == "python"
    monkeypatch.setenv(BACKEND_ENV, "numpy")
    assert Storage.open(path).backend == "numpy"                   # environment variable
    assert Storage.open(path, backend="arrow").backend == "arrow"  # explicit wins
    monkeypatch.setenv(BACKEND_ENV, "torch")
    with pytest.raises(ValueError, match=BACKEND_ENV):
        Storage.open(path)


def test_numpy_and_python_backends(tmp_path):
    times, columns = _sample()
    store = Storage.from_numpy(times, columns)
    npz = tmp_path / "rows.npz"
    masked = dict(columns, speed=np.ma.array(columns["speed"], mask=np.arange(8) == 2))
    Storage.from_numpy(times, masked).save(npz)
    back = Storage.open(npz)
    assert back.backend == "numpy"
    assert np.ma.getmaskarray(back.column("speed").numpy()).tolist() == (np.arange(8) == 2).tolist()
    np.testing.assert_array_equal(back.column("grid").numpy(), columns["grid"])

    py = Storage.from_pylists([0.0, 1.0, 2.0], {"x": [1.0, None, 3.0], "name": ["a", "b", None]})
    assert py.between(0.5, 3.0).column("x").tolist() == [None, 3.0]
    assert py.times == (0.0, 1.0, 2.0)
    assert py.behavior("x").at(1.5) is None
    as_arrow = py._convert("arrow")
    assert as_arrow.column("x").numpy().mask.tolist() == [False, True, False]
    assert store._convert("python").column("closed").tolist() == columns["closed"].tolist()
