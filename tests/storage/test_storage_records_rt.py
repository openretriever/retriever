import pytest

from retriever.storage import Storage


@pytest.mark.parametrize("backend", ["python", "numpy", "arrow"])
def test_from_records_flattens_in_first_seen_order_and_preserves_masks(backend):
    if backend == "numpy":
        pytest.importorskip("numpy")
    elif backend == "arrow":
        pytest.importorskip("pyarrow")
    rows = iter([
        {"sensor": {"pose": {"x": 10}}, "stamp": 0, "tags": [1, 2]},
        {"stamp": 1.5, "quality": 1, "sensor": {"pose": {"x": None}}, "tags": [3]},
        {"stamp": 3, "quality": None, "tags": [], "sensor": {}, "empty": {}},
    ])
    store = Storage.from_records(rows, time="stamp", metadata={"source": "rows"}, backend=backend)
    assert store.backend == backend and store.metadata["source"] == "rows"
    assert store.names == ("stamp", "sensor.pose.x", "tags", "quality")
    assert list(store.times) == [0.0, 1.5, 3.0]
    assert store["sensor.pose.x"].tolist() == [10, None, None]
    assert store["quality"].tolist() == [None, 1, None]
    assert store["tags"].tolist() == [[1, 2], [3], []]
    if backend != "python":
        assert store["sensor.pose.x"].numpy().dtype.name == "int64"
        assert store["sensor.pose.x"].row_mask().tolist() == [False, True, True]
        assert store["quality"].row_mask().tolist() == [True, False, True]


def test_from_records_custom_separator_and_lists_of_dicts():
    rows = [{"time_s": 0, "sensor": {"level": 2}, "items": [{"name": "one"}]}]
    store = Storage.from_records(rows, sep="/", backend="python")
    assert store.names == ("time_s", "sensor/level", "items")
    assert store["items"].tolist() == [[{"name": "one"}]]


@pytest.mark.parametrize("rows", [
    [{"time_s": 0, "sensor": {"level": 2}, "sensor.level": 3}],
    [{"time_s": 0, "sensor.level": 3}, {"time_s": 1, "sensor": {"level": 2}}],
])
def test_from_records_rejects_colliding_paths(rows):
    with pytest.raises(ValueError, match=r"collision.*sensor\.level"):
        Storage.from_records(rows)


def test_from_records_rejects_empty_input():
    with pytest.raises(ValueError, match="at least one record"):
        Storage.from_records(iter([]))


def test_from_records_requires_a_time_in_every_row():
    with pytest.raises(ValueError, match="record 1.*stamp"):
        Storage.from_records([{"stamp": 0}, {"value": 1}], time="stamp")


@pytest.mark.parametrize("row,match", [
    (None, "record 1.*mapping"),
    (["stamp"], "record 1.*mapping"),
    ({"stamp": None}, "record 1.*stamp"),
    ({"stamp": 1, 3: "value"}, "record 1.*string keys"),
    ({"stamp": 1, "nested": {3: "value"}}, "record 1.*string keys"),
])
def test_from_records_rejects_invalid_rows(row, match):
    with pytest.raises(ValueError, match=match):
        Storage.from_records([{"stamp": 0}, row], time="stamp", backend="python")
