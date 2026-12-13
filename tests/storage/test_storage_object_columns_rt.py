"""Object-valued samples and Arrow string-tensor encoding."""

import pytest

np = pytest.importorskip("numpy")

from retriever.storage import Storage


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


@pytest.mark.parametrize("encoding", [None, "string_list"])
def test_masked_string_ndarray_row_encodes_as_string_list(encoding):
    pa = pytest.importorskip("pyarrow")
    from retriever.storage._arrow import numpy_to_column

    values = np.empty(1, dtype=object)
    values[0] = np.ma.array(["red", "blue"], mask=[False, True])
    column, field = numpy_to_column(values, encoding=encoding)
    assert column.type == pa.list_(pa.string())
    assert column.to_pylist() == [["red", None]]
    assert field["retriever.encoding"] == "string_list"


@pytest.mark.parametrize("backend", ["numpy", "python"])
def test_sliced_string_list_views_preserve_encoding_while_all_empty_stays_numeric(backend):
    pa = pytest.importorskip("pyarrow")
    store = Storage.from_pylists(
        [0, 1, 2],
        {"colors": [["red"], None, []]},
        backend=backend,
    )
    view = store.rows(1, 3)
    for table in (view.to_arrow(), view.copy().to_arrow(), view._convert("python").to_arrow()):
        field = table.schema.field("colors")
        assert field.type == pa.list_(pa.string())
        assert field.metadata[b"retriever.encoding"] == b"string_list"
        assert table["colors"].to_pylist() == [None, []]

    empty_arr = np.empty(2, dtype=object)
    empty_arr[0], empty_arr[1] = [], None
    empty_store = Storage.from_numpy([0, 1], {"empty": empty_arr}, backend=backend)
    empty_view = empty_store.rows(0, 2)
    for table in (empty_view.to_arrow(), empty_view.copy().to_arrow(), empty_view._convert("python").to_arrow()):
        field = table.schema.field("empty")
        assert field.type == pa.list_(pa.float64())
        assert b"retriever.encoding" not in (field.metadata or {})
        assert table["empty"].to_pylist() == [[], None]

    num_store = Storage.from_pylists([0, 1, 2], {"nums": [[1.0], None, []]}, backend=backend)
    num_view = num_store.rows(1, 3)
    for table in (num_view.to_arrow(), num_view.copy().to_arrow(), num_view._convert("python").to_arrow()):
        field = table.schema.field("nums")
        assert field.type == pa.list_(pa.float64())
        assert b"retriever.encoding" not in (field.metadata or {})
        assert table["nums"].to_pylist() == [None, []]


def test_infer_object_encoding_works_without_numpy(monkeypatch):
    from retriever.storage import _arrow

    monkeypatch.setattr(_arrow, "np_or_none", lambda: None)
    assert _arrow.infer_object_encoding([["red"], None, []]) == _arrow.ENCODING_STRING_LIST
    assert _arrow.infer_object_encoding([[], None]) is None
    assert _arrow.infer_object_encoding(["red", None]) is None
