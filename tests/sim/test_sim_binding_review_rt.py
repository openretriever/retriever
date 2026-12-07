"""Regression coverage for reading sparse, dense and event columns through Binding."""

from fractions import Fraction

import pytest

np = pytest.importorskip("numpy")

from retriever.sim.binding import Binding, Sparse
from retriever.storage import Storage


@pytest.mark.parametrize("kind", [float, bool])
def test_item_vectors_preserve_element_and_absent_item_masks(kind):
    vector = np.ma.array([1, 1], mask=[False, True], dtype=kind)
    sim = Binding([0], {"device/d/items": [{"a": vector}]})
    values = sim.device("d").items("items", ["a", "absent"]).at(0)
    assert values.dtype == np.dtype(kind)
    assert values.tolist() == [[kind(1), None], [None, None]]
    plain = Binding([0], {"device/d/items": [{"a": vector.data}]})
    assert not np.ma.isMaskedArray(plain.device("d").items("items", ["a"]).at(0))


def test_nan_rule_preserves_signed_infinity_and_existing_mask():
    values = np.ma.array([np.inf, -np.inf, np.nan, 3.], mask=[False, False, False, True])
    sim = Binding(range(4), {"field/x": values})
    store = Storage.from_numpy(range(4), {"field.x": values})
    other = Binding.from_storage(store)
    for binding in (sim, other):
        x = binding.value("field", "x")
        assert [x.at(t) for t in range(4)] == [np.inf, -np.inf, None, None]


class DLPackOnly:
    def __init__(self, values):
        self.values = np.asarray(values)

    def __len__(self):
        return len(self.values)

    def __dlpack__(self, **kwargs):
        return self.values.__dlpack__(**kwargs)

    def __dlpack_device__(self):
        return self.values.__dlpack_device__()


def test_cpu_dlpack_inputs_preserve_rows():
    sim = Binding([0, 1], {"field/x": DLPackOnly([3, 4])})
    assert sim.value("field", "x").at(1) == 4


@pytest.mark.parametrize("clock", [[0, float("inf")], [-float("inf"), 0]])
def test_reject_infinite_binding_row_clocks(clock):
    with pytest.raises(ValueError, match="finite"):
        Binding(clock, {"field/x": [1, 2]})


def test_unsorted_frame_rows_preserve_indices_with_sorted_clock():
    sim = Binding([0, 1, 1, 2], {}, on="frames", frame_rows=[3, 2, 0, 1])
    assert sim.frame_rows.tolist() == [3, 2, 0, 1]
    assert sim.ticks("frames").tolist() == [0, 1, 1, 2]


@pytest.mark.parametrize("ranks", [{}, {"events/m/k": [-2]}])
def test_partial_event_order_uses_series_order_across_devices(ranks):
    sim = Binding([0], {"events/z/k": [(0, "z0"), (0, "z1")],
                        "events/a/k": [(0, "a")], "events/m/k": [(0, "m")]}, event_order=ranks)
    expected = ["m", "z0", "z1", "a"] if ranks else ["z0", "z1", "a", "m"]
    assert [e.payload for _, e in sim.events(devices=["a", "m", "z"])] == expected


def test_sparse_readiness_requires_the_same_selected_row_for_all_leaves():
    sim = Binding([0, 1, 1, 2], {"field/a": Sparse([1], [2]), "field/b": Sparse([2], [3])})
    a, b = (sim.value("field", k) for k in ("a", "b"))
    for expr, expected in [(a, False), (b, True), (a + b, False)]:
        value, ready = sim.frozen_after_reset(expr, 1)
        assert ready.at(2) is expected
        assert (value.at(2) is not None) == expected


def test_fractional_row_index_does_not_round_into_the_valid_range():
    with pytest.raises(ValueError, match="fractional"):
        Binding([0, 1], {}, frame_rows=[Fraction(2**54 + 1, 2**54)])
    assert Binding([0, 1], {}, frame_rows=[Fraction(1, 1)]).frame_rows.tolist() == [1]


def test_sparse_cutoff_between_named_ticks_checks_the_row_actually_frozen():
    sim = Binding([0, 1, 2], {"field/x": Sparse([0, 2], [5, 6])})
    sim.add_clock("selected", lambda: [0., 2.])
    value, ready = sim.frozen_after_reset(sim.value("field", "x"), 1.5, clock="selected")
    assert value.at(2.) is None and ready.at(2.) is False

    sim.add_clock("empty", lambda: [])
    _, ready = sim.frozen_after_reset(sim.value("field", "x"), 2., clock="empty")
    assert ready.at(2.) is False


def test_unused_arrow_columns_do_not_decode_at_construction(tmp_path, monkeypatch):
    pa = pytest.importorskip("pyarrow")
    from retriever.storage import numpy_to_column

    path = tmp_path / "rows.arrow"
    items, meta = numpy_to_column(np.array([{"a": 1}, {"a": 2}], dtype=object), encoding="json")
    table = pa.table({"time_s": [0., 1.], "field.unused": items, "field.used": [5, 6], "device.d.items": items})
    fields = [field.with_metadata(meta) if field.type == items.type else field for field in table.schema]
    Storage.from_arrow(table.cast(pa.schema(fields))).save(path)
    store = Storage.open(path, backend="arrow")
    names = []
    original = store._numpy

    def record(name):
        names.append(name)
        return original(name)

    monkeypatch.setattr(store, "_numpy", record)
    sim = Binding.from_storage(store)
    assert not set(names).intersection(["field.unused", "field.used", "device.d.items"])
    assert sim.value("field", "used").at(1) == 6
    assert sim.device("d").items("items", ["a"]).at(1).tolist() == [2.]
    assert "field.unused" not in names
def test_reported_event_clock_only_counts_when_it_affects_the_value():
    from retriever.flow.types import Behavior
    from retriever.sim.binding import reads_sparse
    from retriever.storage import sources

    sim = Binding.from_series([0, 1, 2], {"body/b/x": Sparse([0, 2], [1, 3])})
    raw = sim.body("b").x
    clock = (raw > 0).rising()
    scheduled = Behavior.constant(7).on(clock)
    assert sources(scheduled) == ("body/b/x",)
    assert scheduled.at(1) == 7
    assert not reads_sparse(scheduled) and not sim.reads_frames(scheduled)
    sample = sim.frozen_after_reset(scheduled, 1)
    assert sample.value.at(2) == 7 and sample.ready.at(2) is True

    gate = Behavior.constant(True).on(clock)
    latched = gate.latch()
    for computed in (latched, latched.on([0, 1, 2]), gate.captured_at(0), gate.rising().hold()):
        assert reads_sparse(computed) and sim.reads_frames(computed)
        assert sim.frozen_after_reset(computed, 1).ready.at(2) is False
