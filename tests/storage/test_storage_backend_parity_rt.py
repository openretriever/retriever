"""Row counts, projections, and sample shapes across storage backends."""

import pytest

np = pytest.importorskip("numpy")

from retriever.storage import Storage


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
