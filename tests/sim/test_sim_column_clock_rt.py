import pytest

np = pytest.importorskip("numpy")

from retriever.sim import Binding
from retriever.storage import Storage


def test_matching_column_clock_preserves_lazy_values_and_grouped_reads(monkeypatch):
    times = np.array([0.0, 1.0])
    values = np.array([{"a": 3}, {"a": 7}], dtype=object)
    store = Storage.from_numpy(times, {"items": values})
    column = store.column("items")
    opened = []
    original = column.numpy

    def read():
        opened.append("items")
        return original()

    monkeypatch.setattr(column, "numpy", read)
    binding = Binding.from_series(times.copy(), {"device/d/items": column}, on=[0.5, 1.0])
    assert not opened
    assert binding.device("d").items("items", ("a",)).at(0.5).tolist() == [3]
    assert binding.device("d")["items"].at(0.5) == {"a": 3}
    assert opened


def test_shared_column_times_are_compared_once(monkeypatch):
    store = Storage.from_numpy([0.0, 1.0], {"joint.j.x": [2, 3], "joint.j.y": [4, 5]})
    axis = store.times
    compared = []
    original = np.array_equal

    def compare(a, b):
        if a is axis:
            compared.append(True)
        return original(a, b)

    monkeypatch.setattr(np, "array_equal", compare)
    Binding.from_series([0.0, 1.0], {"joint/j/x": store.column("joint.j.x"),
                                      "joint/j/y": store.column("joint.j.y")})
    assert len(compared) == 1
    Binding.from_storage(store)
    assert len(compared) == 1  # the storage and binding share the same clock


@pytest.mark.parametrize("column_times", [[0.0, 2.0], [0.0, np.nextafter(1.0, 2.0)], None])
def test_incompatible_column_clock_is_refused_without_reading_payload(column_times, monkeypatch):
    if column_times is None:
        pa = pytest.importorskip("pyarrow")
        store = Storage.from_arrow(pa.table({"items": [3, 7]}))
    else:
        store = Storage.from_numpy(column_times, {"items": np.array([{"a": 3}, {"a": 7}], dtype=object)})
    column = store.column("items")
    monkeypatch.setattr(column, "numpy", lambda: pytest.fail("Payload read while validating row times"))
    with pytest.raises(ValueError, match=r"device/d/items:.*row times"):
        Binding.from_series([0.0, 1.0], {"device/d/items": column})
