import math
import warnings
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


class _NoNumpy:
    """An array type that numpy cannot convert, like a tensor that needs a gradient."""

    def __init__(self, items, error=RuntimeError):
        self.items = items
        self.error = error

    def __array__(self, *args, **kwargs):
        raise self.error("not convertible")

    def tolist(self):
        return self.items


@pytest.mark.parametrize(("values", "saved", "note"), [
    ([1, "a"], [1, "a"], "JSON text"),
    ([True, None, "a"], [True, None, "a"], "JSON text"),
    ([1, [1, 2]], [1, [1, 2]], "JSON text"),
    ([2**53 + 1, .5], [2**53 + 1, .5], "JSON text"),
    (["\ud800", "a"], ["\ud800", "a"], "JSON text"),
    ([_NoNumpy([1., 2.]), None], [[1., 2.], None], "JSON text"),
    ([[_NoNumpy(1.)], [_NoNumpy(2.), 3.]], [[1.], [2., 3.]], "JSON text"),
    ([b"\x00", 1], [repr(b"\x00"), 1], "JSON text with repr text"),
    ([1 + 2j, 3.], ["(1+2j)", 3.], "JSON text with repr text"),
    ([[{(1, 2): 3}], 4], [[{"(1, 2)": 3}], 4], "JSON text with repr text"),
])
def test_row_recorder_saves_a_column_without_a_common_type_as_json(tmp_path, values, saved, note):
    pytest.importorskip("pyarrow")
    from retriever.storage import RecordReceipt, RowRecorder, open_arrow_trace

    path = tmp_path / "run"
    writer = RowRecorder(path, metadata={"episode": "test"})
    for t, value in enumerate(values):
        writer.append({"time_s": t, "u": value, "other": t})
    with pytest.warns(RuntimeWarning) as seen:
        assert writer.close() == RecordReceipt(path, len(values), 0)
    assert [str(w.message) for w in seen] == [f"RowRecorder: column 'u' is stored as {note}"]
    rows = open_arrow_trace(path).rows
    assert rows.times.tolist() == list(range(len(values)))
    assert rows.metadata["episode"] == "test"
    assert (rows["u"].encoding, rows["u"].tolist()) == ("json", saved)
    assert (rows["other"].dtype, rows["other"].tolist()) == (np.dtype("int64"), list(range(len(values))))


def test_row_recorder_saves_events_that_json_cannot_hold(tmp_path):
    pytest.importorskip("pyarrow")
    from retriever.storage import RecordReceipt, RowRecorder, open_arrow_trace

    path = tmp_path / "run"
    writer = RowRecorder(path)
    writer.append({"time_s": 0., "u": 1})
    for item in ({"kind": "ok"}, None, {"raw": b"x", "n": np.int64(2)}, {(1, 2): 3}):
        writer.event(item)
    with pytest.warns(RuntimeWarning, match="event payloads are stored with repr text"):
        assert writer.close() == RecordReceipt(path, 1, 4)
    trace = open_arrow_trace(path)
    assert trace.rows["u"].tolist() == [1]
    assert trace.events["item"].tolist() == [{"kind": "ok"}, None, {"raw": repr(b"x"), "n": 2}, {"(1, 2)": 3}]


def test_row_recorder_saves_before_it_warns(tmp_path):
    pytest.importorskip("pyarrow")
    from retriever.storage import RecordReceipt, RowRecorder, open_arrow_trace

    path = tmp_path / "run"
    writer = RowRecorder(path)
    writer.append({"time_s": 0., "u": b"x"})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(RuntimeWarning, match="column 'u'"):
            writer.close()
    assert open_arrow_trace(path).rows["u"].tolist() == [repr(b"x")]
    assert writer.close() == RecordReceipt(path, 1, 0)


class _OwnError(Exception):
    """An error type that only the value's own library knows."""


class _Raises:
    """An object whose own methods fail."""

    def __init__(self, error):
        self.error = error

    def __repr__(self):
        raise self.error("no repr")

    def tolist(self):
        raise self.error("no list")


@pytest.mark.parametrize("value", [
    10**5000,
    *(_Raises(error) for error in (AssertionError, AttributeError, KeyError, OSError, ZeroDivisionError, _OwnError)),
], ids=lambda value: getattr(getattr(value, "error", None), "__name__", "int"))
def test_row_recorder_saves_values_that_have_no_text(tmp_path, value):
    pytest.importorskip("pyarrow")
    from retriever.storage import RecordReceipt, RowRecorder, open_arrow_trace

    path = tmp_path / "run"
    writer = RowRecorder(path)
    writer.append({"time_s": 0., "u": 1, "x": value})
    writer.event(value)
    with pytest.warns(RuntimeWarning, match="'x' is stored as JSON text with repr text; some event payloads"):
        assert writer.close() == RecordReceipt(path, 1, 1)
    trace = open_arrow_trace(path)
    assert trace.rows["u"].tolist() == [1]
    assert trace.rows["x"].tolist() == trace.events["item"].tolist() == [f"<{type(value).__name__}>"]


@pytest.mark.parametrize("error", [AssertionError, AttributeError, KeyError, OSError, _OwnError])
def test_row_recorder_saves_arrays_that_numpy_cannot_read(tmp_path, error):
    pytest.importorskip("pyarrow")
    from retriever.storage import RowRecorder, open_arrow_trace

    path = tmp_path / "run"
    writer = RowRecorder(path)
    writer.append({"time_s": 0., "x": _NoNumpy(1., error), "y": [_NoNumpy(2., error)]})
    writer.append({"time_s": 1., "x": 3, "y": [4.]})
    with pytest.warns(RuntimeWarning, match="'x' is stored as JSON text; column 'y'"):
        writer.close()
    rows = open_arrow_trace(path).rows
    assert (rows["x"].tolist(), rows["y"].tolist()) == ([1., 3], [[2.], [4.]])


@pytest.mark.parametrize(("row", "name", "keys"), [
    ({"a.b": 2}, "a.b_", "'a.b'"),
    ({"a.b": 2, "a.b_": 3}, "a.b_", "'a.b'"),
    ({"time": {"s": 2}}, "time.s_", "'time', 's'"),
    ({7: 2}, "7", "7"),
    ({"a": {7: 2}}, "a.7", "'a', 7"),
    ({"a": {(1, "x"): 2}}, "a.(1, 'x')", "'a', (1, 'x')"),
    ({"\ud800": 2}, "\\ud800", "'\\ud800'"),
])
def test_row_recorder_saves_a_row_whose_keys_cannot_be_its_column_name(tmp_path, row, name, keys):
    pytest.importorskip("pyarrow")
    from retriever.storage import RowRecorder, Storage

    path = tmp_path / "run"
    writer = RowRecorder(path, time="time.s")
    writer.append({"time.s": 0., "a": {"b": 1}})
    writer.append({"time.s": 1., **row})
    with pytest.warns(RuntimeWarning) as seen:
        assert writer.close().rows == 2
    rows = Storage.open(path)
    assert rows.times.tolist() == [0., 1.]
    assert rows["a.b"].tolist() == [1, None]
    assert rows[name].tolist() == [None, 2]
    assert str(seen[0].message).startswith(f"RowRecorder: keys ({keys}) are stored as column {name!r}")


class _NoCompare:
    """A key like ``pandas.NA``: it hashes, but comparing it with another value has no truth value."""

    def __hash__(self):
        return 7

    def __eq__(self, other):
        raise TypeError("ambiguous")

    def __repr__(self):
        return "<NA>"


def test_row_recorder_saves_a_row_with_a_key_that_cannot_be_compared(tmp_path):
    pytest.importorskip("pyarrow")
    from retriever.storage import RowRecorder, open_arrow_trace

    path = tmp_path / "run"
    writer = RowRecorder(path)
    writer.append({"time_s": 0., _NoCompare(): 5, "b": {_NoCompare(): 6}})
    with pytest.warns(RuntimeWarning, match="stored as column '<NA>'; keys .* stored as column 'b.<NA>'"):
        writer.close()
    rows = open_arrow_trace(path).rows
    assert (rows["<NA>"].tolist(), rows["b.<NA>"].tolist()) == ([5], [6])


class _PlainArray:
    """An array type with the plain form of ``__array__``, which takes no dtype."""

    def __array__(self):
        return np.array(3.)

    def __repr__(self):
        return "plain"


class _BadItems(dict):
    def items(self):
        raise KeyError("no items")


class _GivesBadItems:
    def tolist(self):
        return _BadItems(a=1)


@pytest.mark.parametrize(("value", "saved"), [
    ([None, _PlainArray()], [None, "plain"]),
    (_GivesBadItems(), None),
], ids=["array without dtype", "dict without items"])
def test_row_recorder_saves_the_other_columns_next_to_a_value_that_fails(tmp_path, value, saved):
    pytest.importorskip("pyarrow")
    from retriever.storage import RowRecorder, open_arrow_trace

    path = tmp_path / "run"
    writer = RowRecorder(path)
    writer.append({"time_s": 0., "u": value, "other": 1})
    with pytest.warns(RuntimeWarning, match="'u' is stored as JSON text with repr text"):
        writer.close()
    rows = open_arrow_trace(path).rows
    assert rows["other"].tolist() == [1]
    assert saved is None or rows["u"].tolist() == [saved]


@pytest.mark.parametrize("error", [MemoryError, KeyboardInterrupt])
def test_row_recorder_can_retry_after_an_error_that_is_not_the_value(tmp_path, error):
    pytest.importorskip("pyarrow")
    from retriever.storage import RowRecorder, open_arrow_trace

    path = tmp_path / "run"
    value = _NoNumpy([1., 2.], error)
    writer = RowRecorder(path)
    writer.append({"time_s": 0., "u": [value]})
    kept = writer._rows[0][0]["u"][0]
    with pytest.raises(error):
        writer.close()
    assert not path.exists()
    kept.error = RuntimeError
    with pytest.warns(RuntimeWarning, match="'u' is stored as JSON text"):
        writer.close()
    assert open_arrow_trace(path).rows["u"].tolist() == [[[1., 2.]]]


@pytest.mark.filterwarnings("error")
def test_row_recorder_window_forgets_the_names_of_expired_rows(tmp_path):
    pytest.importorskip("pyarrow")
    from retriever.storage import RowRecorder, Storage

    path = tmp_path / "run"
    with RowRecorder(path, keep_last_s=1.) as writer:
        writer.append({"time_s": 0., "arm": {"q": 1}, 7: 1})
        for t in (10., 10.5, 11.):
            writer.append({"time_s": t, "arm.q": t})
    rows = Storage.open(path)
    assert rows.names == ("time_s", "arm.q")
    assert rows["arm.q"].tolist() == [10., 10.5, 11.]


class _DictLike:
    """Has the reads of a dict but is not a Mapping, like a pandas Series."""

    def __init__(self, items):
        self._items = items

    def __getitem__(self, key):
        return self._items[key]

    def __setitem__(self, key, value):
        self._items[key] = value

    def items(self):
        return self._items.items()


@pytest.mark.parametrize("row", [_DictLike({"time_s": 1.}), [("time_s", 1.)], None])
def test_row_recorder_rejects_a_row_that_is_not_a_mapping(tmp_path, row):
    pytest.importorskip("pyarrow")
    from retriever.storage import RowRecorder

    with RowRecorder(tmp_path / "run") as writer:
        writer.append({"time_s": 0., "u": 1})
        with pytest.raises(ValueError, match="expected a mapping"):
            writer.append(row)
    assert writer.close().rows == 1


def test_row_recorder_does_not_join_the_chunks_of_a_text_column(tmp_path, monkeypatch):
    # Arrow splits text above 2 GB into chunks, and one string array cannot hold them all.
    pa = pytest.importorskip("pyarrow")
    from retriever.storage import RowRecorder, open_arrow_trace

    path, array = tmp_path / "run", pa.array

    def chunked(values, type=None, **kwargs):
        if type != pa.string():
            return array(values, type=type, **kwargs)
        return pa.chunked_array([array([value], type=type) for value in values])

    writer = RowRecorder(path)
    for t, mixed in enumerate([1, "a"]):
        writer.append({"time_s": t, "text": f"row {t}", "mixed": mixed})
        writer.event({"n": t})
    monkeypatch.setattr(pa, "array", chunked)
    with pytest.warns(RuntimeWarning, match="'mixed' is stored as JSON text"):
        writer.close()
    monkeypatch.undo()
    for name in ("rows.arrow", "events.arrow"):
        with pa.ipc.open_file(str(path / name)) as file:
            assert file.num_record_batches == 2
    trace = open_arrow_trace(path, mmap=False)
    assert (trace.rows["text"].tolist(), trace.rows["mixed"].tolist()) == (["row 0", "row 1"], [1, "a"])
    assert trace.events["item"].tolist() == [{"n": 0}, {"n": 1}]


@pytest.mark.parametrize(("part", "saved"), [
    ({(0, 1): 2, 3: 4}, {"(0, 1)": 2, "3": 4}),
    ({(0, 1): np.arange(2000)}, {"(0, 1)": list(range(2000))}),
    ({10**5000: 1}, {"<int>": 1}),
    ((5, 10**5000), [5, "<int>"]),
    (np.longdouble(1), repr(np.longdouble(1))),
    (np.array([{(0, 1): 2}, 3], dtype=object), [{"(0, 1)": 2}, 3]),
    (_Raises(ValueError), "<_Raises>"),
], ids=["tuple-key", "array-under-tuple-key", "int-key", "int", "longdouble", "object-array", "no-text"])
def test_row_recorder_changes_only_the_parts_that_json_refuses(tmp_path, part, saved):
    pytest.importorskip("pyarrow")
    from retriever.storage import RowRecorder, open_arrow_trace

    path, image = tmp_path / "run", np.arange(48 * 64).reshape(48, 64)
    writer = RowRecorder(path)
    writer.append({"time_s": 0., "x": [{"image": image, "note": "grasp", "part": part}]})
    writer.event({"image": image, "note": "grasp", "part": part})
    with pytest.warns(RuntimeWarning, match="'x' is stored as JSON text with repr text; some event payloads"):
        writer.close()
    trace = open_arrow_trace(path)
    expected = {"image": image.tolist(), "note": "grasp", "part": saved}
    assert trace.events["item"].tolist() == [expected]
    assert trace.rows["x"].tolist() == [[expected]]


BIG = 2**53 + 1
STAMP = 1_797_000_000_123_456_789


def _saved(path, values):
    """Record one value of ``q`` per row; return the reopened rows and the warning texts."""
    from retriever.storage import RowRecorder, open_arrow_trace

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with RowRecorder(path) as writer:
            for i, value in enumerate(values):
                writer.append({"time_s": float(i), **value})
    assert all(w.category is RuntimeWarning for w in caught)
    return open_arrow_trace(path).rows, [str(w.message) for w in caught]


@pytest.mark.parametrize("values", [
    [[STAMP, 0.5]],
    [[BIG], [0.5, 0.75]],
    [[0.5, 0.75], [1], [BIG], [BIG + 2]],
    [[None, BIG], [0.5]],
    [np.array([BIG]), np.array([0.5])],
    [np.array([2**63 + 1], dtype=np.uint64), np.array([-1])],
], ids=["one list", "two rows", "later row", "masked item", "arrays", "uint64 beside int64"])
def test_close_warns_once_when_a_column_rounds_an_int(tmp_path, values):
    pytest.importorskip("pyarrow")
    _, texts = _saved(tmp_path / "run", [{"body": {"q": value}, "ok": 1} for value in values])
    assert texts == ["RowRecorder: column 'body.q' rounds an int, because it is stored as float64"]


@pytest.mark.parametrize("values", [
    [[STAMP], [STAMP + 1]],
    [[0.5], [1e300]],
    [[1, 0.5], [2**53, -(2**53)]],
    [[2**60, 0.5]],
    [np.array([STAMP]), np.array([BIG])],
    [np.array([3], dtype=np.int8), np.array([0.5], dtype=np.float16)],
    [STAMP, None, BIG],
    [["a"], ["b", "c"]],
    [[], [0.5]],
    [[True, False], [True]],
], ids=["ints", "floats", "small ints", "exact power", "int arrays", "float16", "scalars", "text", "empty list", "bools"])
def test_close_does_not_warn_when_every_value_is_kept(tmp_path, values):
    pytest.importorskip("pyarrow")
    rows, texts = _saved(tmp_path / "run", [{"q": value} for value in values])
    assert texts == []
    plain = [v.tolist() if isinstance(v, np.ndarray) else v for v in values]
    assert [v.tolist() if isinstance(v, np.ndarray) else v for v in rows["q"].tolist()] == plain


def test_close_names_each_empty_mapping_once(tmp_path):
    pytest.importorskip("pyarrow")
    rows, texts = _saved(tmp_path / "run", [
        {"contacts": {}, "arm": {"grip": {}}}, {"contacts": {"left": 5}}, {"contacts": {}}, {},
    ])
    lost = "is not stored and reads back as missing"
    assert texts == [f"RowRecorder: the empty mapping 'contacts' {lost}; the empty mapping 'arm.grip' {lost}"]
    assert rows["contacts.left"].tolist() == [None, 5, None, None]
    assert _saved(tmp_path / "absent", [{}, {"contacts": {"left": 5}}])[1] == []


def test_close_warns_only_about_retained_rows_and_after_saving(tmp_path):
    pytest.importorskip("pyarrow")
    from retriever.storage import RowRecorder, open_arrow_trace

    writer = RowRecorder(tmp_path / "window", keep_last_s=0.)
    writer.append({"time_s": 0., "q": [STAMP, 0.5], "contacts": {}})
    writer.append({"time_s": 1., "q": [1, 0.5]})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        writer.close()
    writer = RowRecorder(tmp_path / "strict")
    writer.append({"time_s": 0., "q": [STAMP, 0.5]})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(RuntimeWarning, match="'q'"):
            writer.close()
    assert writer.close().rows == 1
    assert open_arrow_trace(tmp_path / "strict").rows.num_rows == 1
