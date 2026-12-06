import json

import pytest

np = pytest.importorskip("numpy")

from retriever.storage import Storage


def test_npz_preserves_double_underscore_columns(tmp_path):
    path = tmp_path / "columns.npz"
    col = np.ma.array([3, 7], mask=[False, True])
    Storage.from_numpy([0, 1], {"__quality": col}).save(path)
    assert Storage.open(path).column("__quality").tolist() == [3, None]
    np.savez(path, time_s=[0, 1], __quality=[3, 7])
    assert Storage.open(path).column("__quality").tolist() == [3, 7]


@pytest.mark.parametrize("name", ["__retriever__", "__mask__/x", "file", "allow_pickle"])
def test_reserved_npz_name_fails_before_writing(tmp_path, name):
    path = tmp_path / "original.npz"
    path.write_bytes(b"original")
    cols = {"x": np.ma.array([3], mask=[True]), name: [4]}
    with pytest.raises(ValueError, match="reserved"):
        Storage.from_numpy([0], cols).save(path)
    assert path.read_bytes() == b"original"


@pytest.mark.parametrize("reserved", ["__retriever__", "__mask__/x"])
def test_npz_rejects_reserved_declared_column_even_on_projection(tmp_path, reserved):
    path = tmp_path / "columns.npz"
    info = json.dumps({"time": "time_s", "columns": ["time_s", "x", reserved]})
    np.savez(path, time_s=[0], x=[4], __retriever__=info)
    with pytest.raises(ValueError, match="reserved"):
        Storage.open(path, columns=["x"])


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("columns", [None, ["x"], ["x.npy"]])
def test_npz_uses_exact_members_for_data_and_masks(tmp_path, reverse, columns):
    path = tmp_path / "names.npz"
    pairs = [("x", np.ma.array([3, 4], mask=[False, True])),
             ("x.npy", np.ma.array([7, 8], mask=[True, False]))]
    Storage.from_numpy([0, 1], dict(reversed(pairs) if reverse else pairs)).save(path)
    loaded = Storage.open(path, columns=columns)
    expected = {"x": [3, None], "x.npy": [None, 8]}
    chosen = list(expected) if columns is None else columns
    assert set(loaded.names) == {"time_s", *chosen}
    for name in chosen:
        assert loaded[name].tolist() == expected[name]


@pytest.mark.parametrize("columns", [None, ["x"]])
def test_npz_explicit_time_overrides_stored_axis(tmp_path, columns):
    path = tmp_path / "clock.npz"
    Storage.from_numpy([0, 1], {"t": [10, 20], "x": [7, 8]}).save(path)
    selected = Storage.open(path, time="t", columns=columns)
    assert selected.time_name == "t"
    assert list(selected.times) == [10, 20]
    assert set(selected.names) == ({"t", "x", "time_s"} if columns is None else {"t", "x"})


def test_npz_missing_requested_column_raises(tmp_path):
    path = tmp_path / "clock.npz"
    np.savez(path, t=[10, 20], x=[7, 8])
    with pytest.raises(KeyError, match="absent"):
        Storage.open(path, time="t", columns=iter(["x", "absent"]))
    assert list(Storage.open(path, time="t", columns=[]).times) == [10, 20]


@pytest.mark.parametrize("columns", [None, ["a"], []])
def test_plain_npz_without_a_time_column(tmp_path, columns):
    path = tmp_path / "plain.npz"
    np.savez(path, a=[1, 2], b=[3, 4])
    store = Storage.open(path, columns=columns)
    assert store.time_name is None and store.num_rows == 2
    assert list(store.names) == (["a", "b"] if columns is None else columns)
    if "a" in store.names:
        assert store.column("a").tolist() == [1, 2]
    with pytest.raises(KeyError, match="absent"):
        Storage.open(path, time="absent", columns=columns)


@pytest.mark.parametrize("columns", [None, ["a"]])
def test_timeless_arrow_npz_round_trip(tmp_path, columns):
    pa = pytest.importorskip("pyarrow")
    original = Storage.from_arrow(pa.table({"a": [1, None], "b": [3, 4]}))
    npz = tmp_path / "values.npz"
    arrow = tmp_path / "values.arrow"
    original.save(npz)
    reopened = Storage.open(npz, columns=columns)
    reopened.save(arrow)
    for store in (reopened, Storage.open(arrow, columns=columns)):
        assert store.time_name is None and store.num_rows == 2
        assert list(store.names) == (["a", "b"] if columns is None else columns)
        assert store.column("a").tolist() == [1, None]


def test_npz_empty_projection_save_keeps_rows(tmp_path):
    path = tmp_path / "plain.npz"
    saved = tmp_path / "empty.npz"
    np.savez(path, a=[1, 2])
    Storage.open(path, columns=[]).save(saved)
    with np.load(saved) as archive:
        assert json.loads(str(archive["__retriever__"]))["num_rows"] == 2
    for projection in (None, []):
        reopened = Storage.open(saved, columns=projection)
        assert (reopened.num_rows, tuple(reopened.names), reopened.time_name) == (2, (), None)


@pytest.mark.parametrize("columns", [None, ["a"], ["b"], []])
def test_npz_rejects_inconsistent_rows_before_projection(tmp_path, columns):
    path = tmp_path / "rows.npz"
    np.savez(path, a=[1, 2], b=[3, 4, 5])
    with pytest.raises(ValueError, match="rows"):
        Storage.open(path, columns=columns)
    np.savez(path, a=[1, 2], b=[3, 4], __retriever__=json.dumps({"num_rows": 3}))
    with pytest.raises(ValueError, match="rows"):
        Storage.open(path, columns=columns)


@pytest.mark.parametrize("columns", [None, ["a"], []])
def test_npz_checks_scalar_and_mask_shape_before_projection(tmp_path, columns):
    path = tmp_path / "shape.npz"
    np.savez(path, a=[1, 2], b=np.array(3))
    with pytest.raises(ValueError, match="row"):
        Storage.open(path, columns=columns)
    np.savez(path, a=[1, 2], b=[[1], [2]], **{"__mask__/b": [True, False]})
    with pytest.raises(ValueError, match="mask.*shape"):
        Storage.open(path, columns=columns)


@pytest.mark.parametrize("columns", [[], ["a"]])
def test_projection_reads_only_header_of_unused_npz_member(tmp_path, monkeypatch, columns):
    import zipfile

    path = tmp_path / "compressed.npz"
    np.savez_compressed(path, unused=np.zeros((2, 8192)), a=[1, 2])
    read_sizes = []
    read = zipfile.ZipExtFile.read

    def track(stream, size=-1):
        data = read(stream, size)
        if stream.name == "unused.npy":
            read_sizes.append(len(data))
        return data

    monkeypatch.setattr(zipfile.ZipExtFile, "read", track)
    assert Storage.open(path, columns=columns).num_rows == 2
    assert 0 < sum(read_sizes) < 512


def test_empty_arrow_projection_preserves_rows_and_time_axis(tmp_path):
    pa = pytest.importorskip("pyarrow")
    for timed in (False, True):
        path = tmp_path / "values.arrow"
        data = {"a": [7, 8]}
        if timed:
            data["time_s"] = [0.0, 1.0]
        Storage.from_arrow(pa.table(data)).save(path)
        result = Storage.open(path, columns=[])
        assert result.num_rows == 2
        assert tuple(result.names) == (("time_s",) if timed else ())


@pytest.mark.parametrize("shape", [(-1,), (2, -1), (-1, -1)])
@pytest.mark.parametrize("columns", [None, [], ["invalid"]])
def test_npz_rejects_negative_dimensions_before_projection(tmp_path, columns, shape):
    import io
    import zipfile

    path = tmp_path / "invalid.npz"

    header = io.BytesIO()
    np.lib.format.write_array_header_1_0(header, {
        "descr": "<i4", "fortran_order": False, "shape": shape,
    })
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("invalid.npy", header.getvalue())
    with pytest.raises(ValueError, match="negative dimension"):
        Storage.open(path, columns=columns)


@pytest.mark.parametrize("backend", ["python", "numpy", "arrow"])
@pytest.mark.parametrize("kind", ["none", "scalar", "masked"])
@pytest.mark.parametrize("n", [0, 2])
@pytest.mark.parametrize("timed", [False, True])
def test_storage_row_count_matrix(tmp_path, timed, n, kind, backend):
    pa = pytest.importorskip("pyarrow")
    times = np.arange(n, dtype=float)
    full_values = {"none": [], "scalar": [3, 4], "masked": [[3, None], [5, 6]]}[kind]
    values = full_values[:n]
    time = "time_s" if timed else None
    data = {} if kind == "none" else {"x": values}
    expected = ({"time_s": times.tolist()} if timed else {}) | data

    def check(store, rows, columns):
        assert (store.num_rows, store.names, store.time_name) == (rows, tuple(columns), time)
        for name, items in columns.items():
            assert store[name].tolist() == items
            assert store[name].row_mask().tolist() == [item is None for item in items]

    # Dropping a dummy field supplies the row count even for zero columns.
    table = pa.table({"dummy": pa.nulls(n)})
    arrays = {}
    if timed:
        table = table.append_column(time, pa.array(times))
    if kind == "scalar":
        arrays["x"] = np.array(values, dtype=np.int32)
        table = table.append_column("x", pa.array(values, type=pa.int32()))
    elif kind == "masked":
        arrays["x"] = np.ma.array([[3, 4], [5, 6]], mask=[[False, True], [False, False]])[:n]
        tensor = pa.fixed_shape_tensor(pa.int64(), [2])
        column = pa.ExtensionArray.from_storage(tensor, pa.array(values, type=tensor.storage_type))
        table = table.append_column("x", column)
    stores = [Storage.from_arrow(table.select(list(expected)), backend=backend)]
    if timed:
        stores.append(Storage.from_numpy(times, arrays, backend=backend))
        # Empty Python lists carry no dtype or sample shape; check their observable values.
        listed = Storage.from_pylists(times.tolist(), data, backend=backend)
        check(listed, n, expected)
        if n and kind == "masked":
            assert listed["x"].nullable
        if n or not data:
            stores.append(listed)
        else:
            full = Storage.from_pylists([0., 1.], {"x": full_values}, backend=backend)
            stores.append(full.rows(0, 0))

    for store in stores:
        check(store, n, expected)
        check(store.select(*data), n, expected)
        empty = {time: expected[time]} if timed else {}
        projected = store.select()
        check(projected, n, empty)
        check(Storage.from_arrow(projected.to_arrow()), n, empty)
        for start, stop in ((0, 0), (1, None), (-1, None), (2, 1)):
            size = len(range(n)[start:stop])
            subset = {key: col[start:stop] for key, col in expected.items()}
            view = store.rows(start, stop)
            check(view, size, subset)
            check(view.contiguous(), size, subset)
            check(Storage.from_arrow(view.to_arrow()), size, subset)
        if timed:
            check(store.between(0, 1), min(n, 1), {k: v[:1] for k, v in expected.items()})
        for dest in ("python", "numpy", "arrow"):
            check(store.copy(backend=dest), n, expected)
            check(store._convert(dest), n, expected)
        check(Storage.from_arrow(store.to_arrow(), backend=backend), n, expected)
        for suffix in ("arrow", "npz"):
            path = tmp_path / ("values." + suffix)
            store.save(path)
            for selection in (None, [], ["x"]):
                if selection and not data:
                    with pytest.raises(KeyError):
                        Storage.open(path, columns=selection, backend=backend)
                else:
                    check(Storage.open(path, columns=selection, backend=backend),
                          n, expected if selection != [] else empty)
        check(Storage.open(store.share(tmp_path), backend=backend), n, expected)


@pytest.mark.parametrize("columns", [None, []])
@pytest.mark.parametrize("count", [1_000_000, 2])
def test_npz_member_size_must_match_header(tmp_path, columns, count):
    import io
    import zipfile

    header = io.BytesIO()
    np.lib.format.write_array_header_1_0(header, {
        "shape": (count,), "descr": "<f8", "fortran_order": False,
    })
    path = tmp_path / "size.npz"
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("x.npy", header.getvalue() + bytes(24))
    with pytest.raises(ValueError, match="size.*'x'"):
        Storage.open(path, columns=columns)


def test_npz_manifest_row_count_fits_python_length(tmp_path):
    import sys

    path = tmp_path / "empty.npz"
    for rows in (sys.maxsize, sys.maxsize + 1, 2**70):
        np.savez(path, __retriever__=json.dumps({"columns": [], "num_rows": rows}))
        if rows == sys.maxsize:
            assert len(Storage.open(path)) == rows
        else:
            with pytest.raises(ValueError, match="num_rows"):
                Storage.open(path)


def test_npz_missing_manifest_member_names_column(tmp_path):
    path = tmp_path / "missing.npz"
    np.savez(path, a=[1], __retriever__=json.dumps({"columns": ["a", "ghost"]}))
    with pytest.raises(KeyError, match="missing.*member.*ghost"):
        Storage.open(path, columns=["a"])


_SAMPLE_SHAPES = [(), (1,), (3,), (0,), (0, 2), (2, 0), (2, 3), (1, 0, 4)]


@pytest.fixture
def sample_matrix_dir(tmp_path_factory):
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory(dir=tmp_path_factory.getbasetemp()) as directory:
        yield Path(directory)


@pytest.mark.parametrize("backend", ["python", "numpy", "arrow"])
@pytest.mark.parametrize("timed", [False, True])
@pytest.mark.parametrize("dtype,shape", [
    (dtype, shape) for shape in _SAMPLE_SHAPES for dtype in ("int64", "float64", "bool", "object")
], ids=str)
@pytest.mark.parametrize("mask_mode", ["absent", "false", "mixed", "true"])
@pytest.mark.parametrize("n", [0, 1, 2])
def test_sample_shape_round_trip(sample_matrix_dir, backend, timed, dtype, shape, mask_mode, n):
    pa = pytest.importorskip("pyarrow")
    size = int(np.prod(shape))
    raw = np.arange(n * size).reshape((n,) + shape)
    strings = dtype == "object"
    data = raw.astype(str).astype(object) if strings else raw.astype(dtype)
    if strings:
        data.flat[1::3] = None
    mask = np.zeros(data.shape, bool)
    if mask_mode == "true":
        mask.fill(True)
    elif mask_mode == "mixed":
        mask.flat[::2] = True
    values = data if mask_mode == "absent" else np.ma.array(data, mask=mask)
    if strings:
        mask = mask | np.equal(data, None)
    row_null = mask.reshape(n, size).all(axis=1) if size else np.zeros(n, bool)
    listed = np.ma.array(data, mask=mask).tolist()
    listed = [None if missing else value for missing, value in zip(row_null, listed)]
    times = np.arange(n, dtype=float)
    axis = "time_s" if timed else None

    def check(store, sl=slice(None), has_x=True, axis=axis):
        stamps = times[sl]
        names = (("time_s",) if axis else ()) + (("x",) if has_x else ())
        assert (len(store), store.names, store.time_name) == (len(stamps), names, axis)
        if axis:
            assert list(store.times) == stamps.tolist()
        if not has_x:
            return
        col = store["x"]
        actual = col.numpy()
        assert actual.shape == (len(stamps),) + shape
        assert actual.dtype == np.dtype(dtype)
        assert (col.dtype, col.shape) == ((None, None) if strings and not shape else (data.dtype, shape))
        assert col.tolist() == listed[sl]
        assert col.row_mask().dtype == np.dtype(bool) and col.row_mask().shape == (len(stamps),)
        np.testing.assert_array_equal(col.row_mask(), row_null[sl])
        observed = np.ma.getmaskarray(actual)
        if strings:
            observed = observed | np.equal(np.ma.getdata(actual), None)
        np.testing.assert_array_equal(observed, mask[sl])
        keep = ~mask[sl]
        np.testing.assert_array_equal(np.ma.getdata(actual)[keep], data[sl][keep])
        if shape:
            indexed = col[..., :1].numpy()
            subset_mask = mask[sl][..., :1]
            assert indexed.shape == subset_mask.shape
            indexed_mask = np.ma.getmaskarray(indexed)
            if strings:
                indexed_mask = indexed_mask | np.equal(np.ma.getdata(indexed), None)
            np.testing.assert_array_equal(indexed_mask, subset_mask)
            np.testing.assert_array_equal(np.ma.getdata(indexed)[~subset_mask],
                                          data[sl][..., :1][~subset_mask])

    source = Storage.from_numpy(times, {"x": values})
    table = source.to_arrow()
    if not timed:
        table = table.select(["x"]).replace_schema_metadata(None)
    store = (Storage.from_numpy(times, {"x": values}, backend=backend) if timed
             else Storage.from_arrow(table, backend=backend))
    check(store)
    if timed and strings:
        leaf = store.behavior("x")
        assert leaf.dtype is None and leaf.shape is None
    check(Storage.from_arrow(table, backend=backend))
    if timed:
        # Untyped lists cannot express trailing axes behind a zero dimension,
        # or identify a numeric dtype without a present leaf.
        python_input = Storage.from_pylists(times.tolist(), {"x": listed})
        assert python_input["x"].tolist() == listed
        if n and size and (~mask).any() and not (strings and shape):
            check(Storage.from_pylists(times.tolist(), {"x": listed}, backend=backend))
    check(store.select("x"))
    check(store.select(), has_x=False)
    part = slice(1, None)
    check(store.rows(part.start, part.stop), part)
    check(store.rows(0, 0).contiguous(), slice(0, 0))
    if timed:
        check(store.between(0., 1.), slice(0, 1))
    for dest in ("python", "numpy", "arrow"):
        check(store._convert(dest))
        check(store.copy(backend=dest))
    check(Storage.from_arrow(store.to_arrow()))
    for ext in ("arrow", "npz"):
        path = sample_matrix_dir / ("column." + ext)
        if strings and ext == "npz":
            # Object arrays need pickle and are excluded from the numeric NPZ format.
            with pytest.raises(TypeError, match="numeric"):
                store.save(path)
            continue
        store.save(path)
        for projection in (None, [], ["x"]):
            check(Storage.open(path, columns=projection, backend=backend), has_x=projection != [])
    shared = store.share(sample_matrix_dir)
    check(Storage.open(shared, backend=backend))


@pytest.mark.parametrize("shape", _SAMPLE_SHAPES)
@pytest.mark.parametrize("mode", ["absent", "false", "mixed", "true"])
@pytest.mark.parametrize("n", [0, 1, 2])
def test_fixed_width_text_numpy_npz(sample_matrix_dir, shape, mode, n):
    # Fixed-width Unicode tensors retain their NumPy dtype in NPZ files.
    size = int(np.prod(shape))
    data = np.arange(n * size).astype("U3").reshape((n,) + shape)
    mask = np.zeros(data.shape, bool)
    if mode == "mixed":
        mask.flat[::2] = True
    elif mode == "true":
        mask.fill(True)
    values = data if mode == "absent" else np.ma.array(data, mask=mask)
    expected_rows = mask.reshape(n, size).all(axis=1) if size else np.zeros(n, bool)
    store = Storage.from_numpy(np.arange(n), {"x": values})
    path = sample_matrix_dir / "text.npz"
    store.save(path)
    for s in (store, store.copy(), Storage.open(path, columns=["x"])):
        result = s["x"].numpy()
        assert result.dtype == data.dtype and result.shape == data.shape
        np.testing.assert_array_equal(s["x"].row_mask(), expected_rows)
        np.testing.assert_array_equal(np.ma.getmaskarray(result), mask)
        np.testing.assert_array_equal(np.ma.getdata(result)[~mask], data[~mask])

@pytest.mark.parametrize("explicit_mask", [False, True])
def test_object_matrix_row_mask(explicit_mask):
    values = np.array([["a", None], [None, None], ["c", "d"]], dtype=object)
    if explicit_mask:
        values = np.ma.array(values, mask=[[True, False], [False, False], [False, True]])
    result = Storage.from_numpy([0, 1, 2], {"x": values})["x"].row_mask()
    assert result.dtype == np.dtype(bool)
    np.testing.assert_array_equal(result, [explicit_mask, True, False])


@pytest.mark.parametrize("backend", ["numpy", "python", "arrow"])
def test_nested_string_lists_keep_partial_and_missing_rows(backend):
    if backend == "arrow":
        pytest.importorskip("pyarrow")
    rows = [["a", None], [None, None], ["c", "d"]]
    if backend == "arrow":
        with pytest.raises(TypeError):
            Storage.from_pylists([0, 1, 2], {"x": rows}, backend=backend)
    else:
        col = Storage.from_pylists([0, 1, 2], {"x": rows}, backend=backend)["x"]
        assert col.tolist() == rows
        np.testing.assert_array_equal(col.row_mask(), [False, False, False])


@pytest.mark.parametrize("bad", [b"raw-id", bytearray(b"raw-id"), 7, 1.5, ["nested"]])
@pytest.mark.parametrize("mode", ["present", "masked", "null_row"])
@pytest.mark.parametrize("backend", ["numpy", "python", "arrow"])
def test_string_tensor_validates_present_cells(tmp_path, bad, mode, backend):
    pytest.importorskip("pyarrow")
    data = np.array([[None, "keep"], [np.str_("accepted"), None]], dtype=object)
    data[0, 0] = bad
    mask = np.zeros(data.shape, dtype=bool)
    mask[0, 0] = mode != "present"
    mask[0, 1] = mode == "null_row"
    values = np.ma.array(data, mask=mask)
    path = tmp_path / "strings.arrow"

    if mode == "present":
        if backend == "arrow":
            with pytest.raises(TypeError):
                Storage.from_numpy([0, 1], {"x": values}, backend=backend)
        else:
            store = Storage.from_numpy([0, 1], {"x": values}, backend=backend)
            for encode in (store.to_arrow, lambda: store._convert("arrow"), lambda: store.save(path)):
                error = ValueError if backend == 'python' and isinstance(bad, (bytearray, list)) else TypeError
                with pytest.raises(error):
                    encode()
        return

    store = Storage.from_numpy([0, 1], {"x": values}, backend=backend)
    store.save(path)
    result = Storage.open(path, backend=backend)["x"]
    assert result.tolist() == [None if mode == "null_row" else [None, "keep"], ["accepted", None]]
    assert result.row_mask().tolist() == [mode == "null_row", False]


@pytest.mark.parametrize("bad", [b"raw-id", bytearray(b"raw-id"), 7, 1.5, ["nested"]])
def test_string_tensor_ignores_explicit_parent_nulls(bad):
    pa = pytest.importorskip("pyarrow")
    from retriever.storage import _arrow

    data = np.array([[None, "ignored"], [np.str_("accepted"), None]], dtype=object)
    data[0, 0] = bad
    arr, metadata = _arrow.numpy_to_column(data, rows_null=[True, False])
    field = pa.field("x", arr.type, metadata=metadata)
    table = pa.Table.from_arrays([arr], schema=pa.schema([field]))
    for backend in ("numpy", "python", "arrow"):
        col = Storage.from_arrow(table, backend=backend)["x"]
        assert col.tolist() == [None, ["accepted", None]]
        assert col.row_mask().tolist() == [True, False]


@pytest.mark.parametrize("backend", ["python", "numpy", "arrow"])
def test_python_list_constructor_does_not_decode_string_tensor_bytes(backend):
    pytest.importorskip("pyarrow")
    with pytest.raises(TypeError):
        Storage.from_pylists([0], {"x": [["keep", b"raw-id"]]}, backend=backend).to_arrow()

@pytest.mark.parametrize("depth_shape", [(4, 4), (4, 4, 3), (3, 5)])
@pytest.mark.parametrize("backend", ["python", "numpy"])
def test_python_rows_of_arrays_preserve_dimensions(backend, depth_shape):
    row = [np.arange(48).reshape(4, 4, 3), np.zeros(depth_shape)]
    col = Storage.from_pylists([0, 1], {"x": [row, row]}, backend=backend)["x"]
    for sample in col.tolist():
        for expected, actual in zip(row, sample, strict=True):
            np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("first", [1, 1.5])
def test_python_backend_object_numbers_save_as_arrow_lists(tmp_path, first):
    pa = pytest.importorskip("pyarrow")
    rows = [[first, None], [first, first]]
    store = Storage.from_numpy([0, 1], {"x": np.array(rows, dtype=object)}, backend="python")
    path = tmp_path / "numbers.arrow"
    store.save(path)
    for restored in (store._convert("arrow"), Storage.open(path)):
        expected_type = pa.float64() if isinstance(first, float) else pa.int64()
        assert restored["x"].arrow().type == pa.list_(expected_type)
        assert restored["x"].tolist() == rows


@pytest.mark.parametrize("backend", ["python", "numpy"])
def test_python_list_behavior_and_events_keep_lists_and_none(backend):
    rows = [["cup", "table"], None, ["cup", None]]
    store = Storage.from_pylists([0, 1, 2], {"labels": rows}, backend=backend)
    b = store.behavior("labels")
    assert [b.at(t) for t in (0, 1, 2)] == rows
    assert [v for _, v in store.events("labels").events()] == rows


@pytest.mark.parametrize("bad,row", [
    (b"raw", 0), (1, 0), (2, 2), (np.bytes_(b"raw"), 0), (b"visible", 0),
    (np.array(["q"]), 1), (["q"], 1), (np.ma.masked, 0), (np.nan, 0),
])
def test_mixed_schema_survives_text_only_row_views(tmp_path, bad, row):
    pytest.importorskip("pyarrow")
    values = np.array([["a", "b"], ["c", "d"], ["e", "f"]], dtype=object)
    values[row, 1] = bad
    if isinstance(bad, bytes) and bad == b"visible":
        values = np.ma.array(values, mask=[[1, 0], [0, 0], [0, 0]])
    store = Storage.from_numpy(np.arange(3.), {"x": values})
    for view in (store.rows(1, None), store.rows(0, 1), store.between(1., 3.)):
        for convert in (lambda: view.save(tmp_path / "view.arrow"), lambda: view.share(tmp_path),
                        lambda: view.copy().save(tmp_path / "copy.arrow"), lambda: view._convert("arrow"),
                        lambda: view.copy(backend="arrow"), lambda: view["x"].arrow()):
            with pytest.raises(TypeError, match="object columns must be 1-D"):
                convert()
        assert not list(tmp_path.iterdir())


def test_text_views_keep_tensor_shape(tmp_path):
    pa = pytest.importorskip("pyarrow")
    rows = [["a", "b"], ["c", None], ["e", "f"]]
    store = Storage.from_numpy(np.arange(3.), {"x": np.array(rows, dtype=object)})
    for view in (store.rows(1, None), store.between(1., 3.)):
        path = tmp_path / "view.arrow"
        view.save(path)
        field = pa.ipc.open_file(str(path)).schema.field("x")
        assert field.metadata[b"retriever.encoding"] == b"string_tensor"
        for backend in ("arrow", "numpy", "python"):
            col = Storage.open(path, backend=backend)["x"]
            assert col.shape == (2,) and col.tolist() == rows[1:]


@pytest.mark.parametrize("shape", [None, b"null"])
def test_string_tensor_requires_shape_on_read(shape):
    pa = pytest.importorskip("pyarrow")
    arr = pa.array([["a", "b"]], type=pa.list_(pa.string(), 2))
    metadata = {b"retriever.encoding": b"string_tensor"}
    if shape is not None:
        metadata[b"retriever.shape"] = shape
    schema = pa.schema([pa.field("labels", arr.type, metadata=metadata)])
    with pytest.raises(ValueError, match="column 'labels'.*string_tensor.*shape"):
        Storage.from_arrow(pa.Table.from_arrays([arr], schema=schema))


@pytest.mark.parametrize("sequence", [list, tuple])
@pytest.mark.parametrize("kind", ["numeric", "strings", "nested"])
def test_numpy_to_column_accepts_python_sequences(sequence, kind):
    pa = pytest.importorskip("pyarrow")
    from retriever.storage._arrow import numpy_to_column

    if kind == "nested":
        values = sequence([sequence(["a", "b"]), sequence(["c", "d"])])
        with pytest.raises(TypeError, match="object columns must be 1-D"):
            numpy_to_column(values)
        return

    if kind == "numeric":
        values, arrow_type = [1, 2], pa.int64()
        metadata = {"retriever.dtype": "int64", "retriever.shape": "[]"}
    else:
        values, arrow_type = ["abc", "def"], pa.string()
        metadata = {"retriever.shape": "null"}
    column, field = numpy_to_column(sequence(values))
    assert column.type == arrow_type
    assert column.to_pylist() == values
    assert field == metadata
