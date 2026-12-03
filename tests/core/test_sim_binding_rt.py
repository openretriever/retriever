"""retriever.sim.Binding: every path kind on small hand-made arrays, from a series dict and from Storage."""

from __future__ import annotations

import pytest

np = pytest.importorskip("numpy")

from retriever import Behavior, EventStream, Stream  # noqa: E402
from retriever.sim import (  # noqa: E402
    Binding,
    Constant,
    Events,
    InputNotAvailable,
    Sparse,
    UnknownName,
    ang,
    lin,
    pos,
    quat,
    sources,
)
from retriever.storage import Storage  # noqa: E402

T = np.array([0.0, 0.1, 0.2, 0.3, 0.4])


def series():
    pose = np.tile([1.0, 2.0, 3.0, 0.0, 0.0, 0.0, 1.0], (5, 1))
    return {
        "device/chamber/door_open": np.array([False, True, True, False, False]),
        "device/chamber/temp_c": np.array([20.0, np.nan, 25.0, 30.0, 35.0]),
        "events/chamber/cycle_started": [(0.15, {"program": 1}), (0.35, {"program": 2})],
        "events/bell/ring": [(0.2, None)],
        "object/crate/pose": pose,
        "body/arm/link7/pose": pose + 1.0,
        "body/arm/link7/vel": np.tile([3.0, 4.0, 0.0, 0.0, 0.0, 2.0], (5, 1)),
        "lot/particles/pos": np.zeros((5, 4, 3)),
        "lot/particles/speed": np.array([[0.0] * 4, [1.0] * 4, [0.0] * 4, [0.0] * 4, [0.0] * 4]),
        "lot/particles/unit_kg": 0.001,
        "joint/lid/q": np.array([0.0, 0.5, 1.0, 1.0, 0.2]),
        "joint/lid/qd": np.array([0.0, 5.0, 5.0, 0.0, -8.0]),
        "contact/crate|table/force": np.array([0.0, 0.0, 2.5, 2.5, 0.0]),
        "observer/scale/grams": np.array([0.0, 0.0, 12.0, 12.0, 12.0]),
        "reduced/particles_in_crate": Sparse([1, 3], np.array([2, 4])),
    }


@pytest.fixture
def sim():
    return Binding.from_series(T, series())


def test_every_accessor_reads_its_path(sim):
    assert sim.device("chamber").door_open.at(0.1) is True
    assert sim.device("chamber")["temp_c"].at(0.1) is None                    # NaN is missing
    assert [t for t, _ in sim.device("chamber").events("cycle_started").events()] == [0.15, 0.35]
    assert sim.device("bell").events("ring").events()[0][0] == 0.2          # a device with events only
    assert list(pos(sim.object("crate").pose).at(0.0)) == [1.0, 2.0, 3.0]
    assert list(quat(sim.body("arm/link7").pose).at(0.0)) == [1.0, 1.0, 1.0, 2.0]
    assert lin(sim.body("arm/link7").vel).norm().at(0.0) == 5.0
    assert ang(sim.body("arm/link7").vel).norm().at(0.0) == 2.0
    assert sim.lot("particles").pos.at(0.2).shape == (4, 3) and sim.lot("particles").speed.max().at(0.1) == 1.0
    assert sim.lot("particles").unit_kg.at(123.0) == 0.001 and sim.lot("particles").unit_kg.schedule is None
    assert sim.joint("lid").q.at(0.25) == 1.0 and sim.joint("lid").qd.at(0.4) == -8.0
    assert sim.contact("crate", "table").force.at(0.2) == 2.5
    assert sim.observer("scale").grams.at(0.3) == 12.0
    assert sim.reduced("particles_in_crate").at(0.1) == 2 and sim.reduced("particles_in_crate").at(0.2) is None


def test_unknown_names_raise_at_once_with_the_valid_names(sim):
    cases = [(lambda: sim.device("pump"), r"\['bell', 'chamber'\]"),
             (lambda: sim.device("chamber").door, r"\['door_open', 'temp_c'\]"),
             (lambda: sim.device("chamber").events("cycle_done"), "cycle_started"),
             (lambda: sim.object("panel"), "crate"),
             (lambda: sim.body("arm"), "arm/link7"),
             (lambda: sim.lot("dust"), "particles"),
             (lambda: sim.joint("lid").qdd, r"\['q', 'qd'\]"),
             (lambda: sim.contact("table", "crate"), r"crate\|table"),
             (lambda: sim.observer("camera"), "scale"),
             (lambda: sim.reduced("dust_in_crate"), "particles_in_crate")]
    for make, valid in cases:
        with pytest.raises(UnknownName, match=valid):
            make()


def test_bad_series_raise():
    with pytest.raises(ValueError, match="one per time"):
        Binding.from_series(T, {"joint/lid/q": np.zeros(4)})
    with pytest.raises(ValueError, match="kind"):
        Binding.from_series(T, {"widget/lid/q": np.zeros(5)})
    with pytest.raises(ValueError, match="sorted"):
        Binding.from_series(T[::-1], {})
    with pytest.raises(InputNotAvailable):
        Binding.from_series(T, {"joint/lid/q": np.zeros(5)}, on="frames")


def test_one_schedule_for_every_value_and_memory_on_it(sim):
    door, lid = sim.device("chamber").door_open, sim.joint("lid").q
    both = door & (lid > 0.4) & (sim.reduced("particles_in_crate") >= 0).default(True)
    assert both.schedule is door.schedule and list(both.schedule()) == list(T)
    assert door.held_time().at(0.2) == pytest.approx(0.1)
    assert (lid > 0.9).accumulated_when().at(0.4) == pytest.approx(0.2)        # credited at 0.2 and 0.3
    on_sparse = Binding.from_series(T, series(), on="frames")
    assert list(on_sparse.device("chamber").door_open.schedule()) == [0.1, 0.3]
    assert on_sparse.reads_frames(on_sparse.reduced("particles_in_crate") > 1)
    assert not on_sparse.reads_frames(on_sparse.joint("lid").q > 1)


def test_a_program_can_be_sampled_without_a_recording(sim):
    def checks(sim):
        chamber, lid = sim.device("chamber"), sim.joint("lid")
        return dict(door_was_open=chamber.door_open.latch(), lid_opened=(lid.q >= 1.0 - 1e-9).held_for(0.1, eps=1e-9),
                    warm=chamber.temp_c.between(22.0, 40.0).default(False), weighed=sim.observer("scale").grams > 10)
    values = {name: [c.at(t) for t in T] for name, c in checks(sim).items()}
    assert values == dict(door_was_open=[False, True, True, True, True],
                          lid_opened=[False, False, False, True, False],
                          warm=[False, False, True, True, True],
                          weighed=[False, False, True, True, True])
    assert isinstance(checks(sim)["warm"], Behavior) and isinstance(checks(sim)["warm"], Stream)
    assert isinstance(sim.device("chamber").events("cycle_started"), EventStream)


# --- device state keyed by item, optional events, the merged log, scheduled() ---------------------

PARTS = [
    {"p1": {"peak_c": 150.0, "state": "raw"}, "p2": {"peak_c": 140.0, "state": "raw"}},
    {"p1": {"peak_c": 180.0, "state": "done"}, "p2": {"peak_c": None, "state": "raw"}},
    None,                                                            # the device did not report it
    {"p1": {"peak_c": 190.0, "state": "done"}},                      # p2 absent
    {"p1": {"state": "done"}, "p2": {"peak_c": 185.0, "state": "done"}},   # p1 has no peak_c
]


def item_sim(**extra):
    s = series()
    s["device/chamber/parts"] = PARTS
    s["device/chamber/zone_c"] = [{"top": 200.0, "bottom": 190.0}] * 5
    s.update(extra)
    return Binding.from_series(T, s)


def test_items_reads_one_field_per_item_with_a_leading_item_axis():
    peak = item_sim().device("chamber").items("parts", ["p1", "p2"], field="peak_c")
    values = [peak.at(t) for t in T]
    assert values[0].tolist() == [150.0, 140.0]
    assert values[1].tolist() == [180.0, None]                              # a None value is missing
    assert values[2].mask.tolist() == [True, True]                          # no dict at this time
    assert values[3].tolist() == [190.0, None]                              # p2 absent: default None
    assert values[4].tolist() == [None, 185.0]                              # field absent: default None
    assert list(peak.schedule()) == list(T)
    assert peak.expr.params["source"] == "device/chamber/parts" and peak.expr.params["field"] == "peak_c"


def test_items_default_order_strings_and_whole_values():
    chamber = item_sim().device("chamber")
    peak0 = chamber.items("parts", ["p2", "p1", "p9"], field="peak_c", default=0.0)
    assert peak0.at(0.3).tolist() == [0.0, 190.0, 0.0]                      # order of names; absent -> default
    assert peak0.at(0.1).tolist() == [None, 180.0, 0.0]                     # a None value stays missing
    state = chamber.items("parts", ["p1", "p2"], field="state")
    assert list(state.at(0.4)) == ["done", "done"] and state.at(0.3)[1] is None
    zones = chamber.items("zone_c", ["bottom", "top"])                       # no field: the item value itself
    assert zones.at(0.2).tolist() == [190.0, 200.0]
    assert (zones >= 195.0).at(0.0).tolist() == [False, True]


def test_items_constant_dict_bools_and_unknown_key():
    sim = item_sim(**{"device/chamber/flags": {"a": True, "b": False}})
    assert sim.device("chamber").items("flags", ["b", "a"]).at(9.0).tolist() == [False, True]
    assert sim.device("chamber").items("flags", ["a"]).schedule is None      # a constant has no schedule
    with pytest.raises(UnknownName, match="parts"):
        sim.device("chamber").items("partz", ["p1"])


def test_items_memory_runs_on_the_binding_schedule():
    top = item_sim().device("chamber").items("parts", ["p1"], field="peak_c").running_max()
    assert [top.at(t).tolist() for t in T] == [[150.0], [180.0], [180.0], [190.0], [190.0]]


def test_events_optional_gives_an_empty_stream_for_a_kind_that_never_fired(sim):
    assert list(sim.device("chamber").events("cycle_done", optional=True)) == []
    assert sim.device("chamber").events("cycle_done", optional=True).fold_timed(0, lambda n, t, e: n + 1).at(1.0) == 0
    assert len(sim.device("chamber").events("cycle_started", optional=True)) == 2
    with pytest.raises(UnknownName, match="cycle_started"):
        sim.device("chamber").events("cycle_done")                            # the default stays strict
    with pytest.raises(UnknownName):
        sim.device("pump").events("cycle_done", optional=True)             # the device must exist


def test_merged_event_log_is_in_emit_order():
    s = series()
    s["events/bell/ring"] = [(0.15, "first"), (0.3, "second")]               # ties with the chamber at 0.15
    sim = Binding.from_series(T, s)
    log = sim.events()
    assert [(t, e.device, e.kind) for t, e in log] == [
        (0.15, "chamber", "cycle_started"), (0.15, "bell", "ring"), (0.3, "bell", "ring"),
        (0.35, "chamber", "cycle_started")]                                   # equal times: series dict order
    assert log[1][1].payload == "first" and log[0][1].payload == {"program": 1}
    assert log.source == ("events/bell/ring", "events/chamber/cycle_started")    # device name order
    assert [e.device for _, e in sim.events(devices=["bell"])] == ["bell", "bell"]
    assert [e.kind for _, e in sim.events(kinds=["cycle_started"])] == ["cycle_started"] * 2
    assert list(sim.events(devices=["bell"], kinds=["cycle_done"], optional=True)) == []
    with pytest.raises(UnknownName):
        sim.events(devices=["bell"], kinds=["cycle_started"])                # never fired on the chosen devices
    with pytest.raises(UnknownName):
        sim.events(devices=["pump"])
    count = sim.events().fold_timed(0, lambda n, t, e: n + 1)
    assert [count.at(t) for t in (0.1, 0.15, 0.3, 0.4)] == [0, 2, 3, 4]
    reordered = Binding.from_series(T, s, event_order={"events/bell/ring": [0, 9], "events/chamber/cycle_started": [1, 5]})
    assert [e.device for _, e in reordered.events()][:2] == ["bell", "chamber"]   # recorded order wins at a tie


def test_scheduled_puts_a_check_on_the_binding_schedule(sim):
    door = sim.device("chamber").door_open
    assert sim.scheduled(door) is door                                       # already on it
    fold = sim.device("chamber").events("cycle_started").fold_timed(0, lambda n, t, e: n + 1)
    assert list(fold.schedule()) == [0.15, 0.35]                             # its own event times
    on = sim.scheduled(fold)
    assert list(on.schedule()) == list(T) and [on.at(t) for t in T] == [fold.at(t) for t in T]
    mixed = door & (fold >= 1)                                               # different schedules: none
    assert mixed.schedule is None and list(sim.scheduled(mixed).schedule()) == list(T)
    const = sim.scheduled(sim.lot("particles").unit_kg > 0)
    assert list(const.schedule()) == list(T)


# --- sources, storage-backed leaves, unavailable kinds, reset, clock --------------------------------


def test_leaves_record_their_path_and_read_a_storage_column(sim):
    temp = sim.device("chamber").temp_c
    assert temp.expr.op == "on" and temp.expr.params["source"] == "device/chamber/temp_c"
    inner = temp.expr.operands[0]
    assert inner.expr.op == "sampled" and inner.expr.params["source"] == "device/chamber/temp_c"
    assert sim.reduced("particles_in_crate").expr.params["sparse"] is True
    check = (sim.device("chamber").temp_c > 21.0) & (sim.joint("lid").q > 0.4) | (temp < 0.0)
    assert sources(check) == ("device/chamber/temp_c", "joint/lid/q")
    assert sim.device("chamber").temp_c is temp                               # one leaf per path
    assert isinstance(sim.device("chamber").events("cycle_started"), Events)


def test_sparse_values_are_missing_on_rows_without_an_entry():
    sim = Binding.from_series(T, {"body/box/pose": Sparse([0, 2], np.array([[0.0] * 6 + [1.0], [1.0] * 7]))})
    pose = sim.body("box").pose
    assert pose.at(0.0).tolist()[0] == 0.0 and pose.at(0.05).tolist()[0] == 0.0   # last row 0 has one
    assert pose.at(0.1) is None and pose.at(0.35) is None                     # rows 1 and 3 have none
    assert pose.at(-1.0) is None and pose.at(0.2).tolist() == [1.0] * 7
    assert list(sim.frames) == [0.0, 0.2] and list(sim.frame_rows) == [0, 2]


def test_unavailable_kind_raises_when_sampled_only():
    sim = Binding(T, {"joint/lid/q": np.zeros(5)}, unavailable=("body",))
    pose = sim.body("anything").pose                                         # reading is allowed
    assert sim.reads_frames(pos(pose) > 0)
    with pytest.raises(InputNotAvailable):
        pose.at(0.0)


def test_reset_and_capture_at_reset():
    sim = Binding.from_series(T, series())
    assert sim.reset_reference() == (0.0, "first row")
    lid0 = sim.at_reset(sim.joint("lid").q + 0.0)
    assert [lid0.at(t) for t in T] == [0.0] * 5
    later = Binding.from_series(T, series(), reset_time=0.05)
    assert later.reset_time == 0.05 and later.at_reset(later.joint("lid").q).at(0.4) is None   # no row at 0.05


def test_clock_keeps_a_row_once_rate_seconds_passed():
    times = np.array([0.0, 0.019, 0.02, 0.03, 0.04, 0.0599999999995, 0.07])
    sim = Binding(times, {})
    assert list(sim.clock(0.02)) == [0.0, 0.02, 0.04, 0.0599999999995]      # tol absorbs float error
    assert list(sim.clock(0.02, tol=0.0)) == [0.0, 0.02, 0.04, 0.07]
    assert list(sim.clock(0.02, after=0.0)) == [0.019, 0.04, 0.0599999999995]
    assert list(sim.clock(0.02, on=[0.02, 0.07])) == [0.02]


def test_from_storage_reads_dotted_columns_and_matches_from_series():
    pose = np.tile([1.0, 2.0, 3.0, 0.0, 0.0, 0.0, 1.0], (5, 1))
    q = np.array([0.0, 0.5, 1.0, 1.0, 0.2])
    temp = np.array([20.0, np.nan, 25.0, 30.0, 35.0])
    store = Storage.from_numpy(T, {"joint.lid.q": q, "device.chamber.temp_c": temp, "body.box.pose": pose})
    sim = Binding.from_storage(store, frame_rows=[1, 3], sparse=["body.box.pose"],
                               events={"events.bell.ring": [(0.2, None)]}, constants={"lot.particles.unit_kg": 0.001})
    ref = Binding.from_series(T, {"joint/lid/q": q, "device/chamber/temp_c": temp,
                                  "body/box/pose": Sparse([1, 3], pose[[1, 3]]),
                                  "events/bell/ring": [(0.2, None)], "lot/particles/unit_kg": Constant(0.001)})
    a = (sim.joint("lid").q > 0.4).held_time() + sim.device("chamber").temp_c.default(0.0)
    b = (ref.joint("lid").q > 0.4).held_time() + ref.device("chamber").temp_c.default(0.0)
    assert [a.at(t) for t in T] == [b.at(t) for t in T]
    assert [sim.body("box").pose.at(t) is None for t in T] == [True, False, True, False, True]
    assert sim.reads_frames(pos(sim.body("box").pose)[2] > 0) and not sim.reads_frames(a > 0)
    assert sources(a) == ("joint.lid.q", "device.chamber.temp_c")              # the storage column names
    assert sim.joint("lid").q.expr.operands[0].expr.params["values"] is not None
    assert sim.lot("particles").unit_kg.at(5.0) == 0.001
    assert [t for t, _ in sim.device("bell").events("ring")] == [0.2]
    with pytest.raises(ValueError, match="frame_rows"):
        Binding.from_storage(store, sparse=["body.box.pose"])


def test_sparse_rows_in_any_order_are_sorted_with_their_values():
    sim = Binding.from_series(T, {"body/box/x": Sparse([3, 1], np.array([30.0, 10.0])),
                                  "body/lid/x": Sparse(np.array([4, 0]), [{"k": 4}, {"k": 0}])})
    assert [sim.body("box").x.at(t) for t in T] == [None, 10.0, None, 30.0, None]
    assert sim.body("lid").x.at(0.0) == {"k": 0} and sim.body("lid").x.at(0.4) == {"k": 4}
    assert list(sim.frame_rows) == [0, 1, 3, 4]
    with pytest.raises(ValueError, match="distinct"):
        Binding.from_series(T, {"body/box/x": Sparse([2, 1, 2], np.zeros(3))})
    with pytest.raises(ValueError, match="indices of the 5 times"):
        Binding.from_series(T, {"body/box/x": Sparse([0, 5], np.zeros(2))})
    with pytest.raises(ValueError, match="row indices"):
        Binding.from_series(T, {"body/box/x": Sparse([0.5], np.zeros(1))})


def test_value_rules_of_storage_leaves():
    # A Storage column is the leaf of every value, so these follow Storage.behavior:
    sim = Binding.from_series(T, {
        "body/box/x": Sparse([0, 2], np.array([np.nan, 2.0])),
        "device/d/level": [1.0, None, 2.0, 3.0, 4.0],
        "device/d/kept": Constant({"a": 1.0, "b": 2.0}),
        "device/d/tags": [{"a": "u", "b": "w"}] * 5,
    })
    assert sim.body("box").x.at(0.0) is None          # a missing sparse value reads None, not a masked scalar
    assert (sim.body("box").x > 1.0).at(0.0) is None
    level = sim.device("d").level
    assert level.at(0.1) is None and level.at(0.2) == 2.0
    assert level.dtype is None                         # a list holding None declares no dtype
    assert sim.device("d").items("kept", ["a", "b"]).at(0.3).tolist() == [1.0, 2.0]   # a Constant dict is read
    tags = sim.device("d").items("tags", ["a", "b"])
    assert tags.at(0.0).tolist() == ["u", "w"] and tags.shape is None   # an object item leaf declares no shape


def test_reads_frames_counts_sparse_leaves_of_this_binding_only():
    a = Binding.from_series(T, {"body/box/x": Sparse([1], np.array([1.0])), "joint/lid/q": np.zeros(5)})
    b = Binding.from_series(T, {"body/box/x": Sparse([1], np.array([1.0]))})
    assert a.reads_frames(a.body("box").x + a.joint("lid").q)
    assert not a.reads_frames(a.joint("lid").q > 0)
    assert not a.reads_frames(b.body("box").x > 0)     # another binding's sparse leaf
    assert b.reads_frames(b.body("box").x > 0)
