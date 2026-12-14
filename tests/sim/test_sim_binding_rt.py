"""retriever.sim.Binding: every path kind on small hand-made arrays, from a series dict and from Storage."""

from __future__ import annotations

import re
from collections import abc

import pytest

np = pytest.importorskip("numpy")

from retriever import Behavior, EventStream, Events as AdapterEvents, Stream  # noqa: E402
from retriever.rt.step import step_program  # noqa: E402
import retriever.sim as sim_pkg  # noqa: E402
from retriever.sim import (  # noqa: E402
    Binding,
    Constant,
    EventLog,
    InputNotAvailable,
    Sparse,
    UnknownName,
    ang,
    lin,
    pos,
    quat,
    sources,
)
from retriever.sim.binding import reads_sparse  # noqa: E402
from retriever.storage import Storage  # noqa: E402

T = np.array([0.0, 0.1, 0.2, 0.3, 0.4])


def series():
    pose = np.tile([1.0, 2.0, 3.0, 0.0, 0.0, 0.0, 1.0], (5, 1))
    return {
        "device/d/a_on": np.array([False, True, True, False, False]),
        "device/d/x": np.array([2.0, np.nan, 2.5, 3.0, 3.5]),
        "events/d/k": [(0.15, {"n": 1}), (0.35, {"n": 2})],
        "events/c/m": [(0.2, None)],
        "object/o1/pose": pose,
        "body/bc/pose": pose + 1.0,
        "body/bc/vel": np.tile([3.0, 4.0, 0.0, 0.0, 0.0, 2.0], (5, 1)),
        "lot/p/pos": np.zeros((5, 4, 3)),
        "lot/p/speed": np.array([[0.0] * 4, [1.0] * 4, [0.0] * 4, [0.0] * 4, [0.0] * 4]),
        "lot/p/m_u": 0.001,
        "joint/j1/q": np.array([0.0, 0.5, 1.0, 1.0, 0.2]),
        "joint/j1/qd": np.array([0.0, 5.0, 5.0, 0.0, -8.0]),
        "contact/o1|o2/force": np.array([0.0, 0.0, 2.5, 2.5, 0.0]),
        "observer/s/y": np.array([0.0, 0.0, 12.0, 12.0, 12.0]),
        "reduced/r": Sparse([1, 3], np.array([2, 4])),
    }


@pytest.fixture
def sim():
    return Binding.from_series(T, series())


def test_every_accessor_reads_its_path(sim):
    assert sim.device("d").a_on.at(0.1) is True
    assert sim.device("d")["x"].at(0.1) is None                    # NaN is missing
    assert [t for t, _ in sim.device("d").events("k").events()] == [0.15, 0.35]
    assert sim.device("c").events("m").events()[0][0] == 0.2          # a device with events only
    assert list(pos(sim.object("o1").pose).at(0.0)) == [1.0, 2.0, 3.0]
    assert list(quat(sim.body("bc").pose).at(0.0)) == [1.0, 1.0, 1.0, 2.0]
    assert lin(sim.body("bc").vel).norm().at(0.0) == 5.0
    assert ang(sim.body("bc").vel).norm().at(0.0) == 2.0
    assert sim.group("lot", "p").pos.at(0.2).shape == (4, 3) and sim.group("lot", "p").speed.max().at(0.1) == 1.0
    assert sim.group("lot", "p").m_u.at(123.0) == 0.001 and sim.group("lot", "p").m_u.schedule is None
    assert sim.joint("j1").q.at(0.25) == 1.0 and sim.joint("j1").qd.at(0.4) == -8.0
    assert sim.contact("o1", "o2").force.at(0.2) == 2.5
    assert sim.observer("s").y.at(0.3) == 12.0
    assert sim.value("reduced", "r").at(0.1) == 2 and sim.value("reduced", "r").at(0.2) is None


def test_unknown_names_raise_at_once_with_the_valid_names(sim):
    cases = [(lambda: sim.device("z"), r"\['c', 'd'\]"),
             (lambda: sim.device("d").a, r"\['a_on', 'x'\]"),
             (lambda: sim.device("d").events("j"), r"\['k'\]"),
             (lambda: sim.object("o2"), r"\['o1'\]"),
             (lambda: sim.body("b"), r"\['bc'\]"),
             (lambda: sim.group("lot", "q"), r"\['p'\]"),
             (lambda: sim.joint("j1").qdd, r"\['q', 'qd'\]"),
             (lambda: sim.contact("o2", "o1"), r"\['o1\|o2'\]"),
             (lambda: sim.observer("s2"), r"\['s'\]"),
             (lambda: sim.value("reduced", "r2"), r"\['r'\]")]
    for make, valid in cases:
        with pytest.raises(UnknownName, match=valid):
            make()


def test_bad_series_raise():
    with pytest.raises(ValueError, match="one per time"):
        Binding.from_series(T, {"joint/j1/q": np.zeros(4)})
    with pytest.raises(ValueError, match="path"):
        Binding.from_series(T, {"/j1/q": np.zeros(5)})
    with pytest.raises(ValueError, match="sorted"):
        Binding.from_series(T[::-1], {})
    with pytest.raises(InputNotAvailable):
        Binding.from_series(T, {"joint/j1/q": np.zeros(5)}, on="frames")


def test_one_schedule_for_every_value_and_memory_on_it(sim):
    a, j = sim.device("d").a_on, sim.joint("j1").q
    both = a & (j > 0.4) & (sim.value("reduced", "r") >= 0).default(True)
    assert both.schedule is a.schedule and list(both.schedule()) == list(T)
    assert a.held_time().at(0.2) == pytest.approx(0.1)
    assert (j > 0.9).accumulated_when().at(0.4) == pytest.approx(0.2)        # credited at 0.2 and 0.3
    on_sparse = Binding.from_series(T, series(), on="frames")
    assert list(on_sparse.device("d").a_on.schedule()) == [0.1, 0.3]
    assert on_sparse.reads_frames(on_sparse.value("reduced", "r") > 1)
    assert not on_sparse.reads_frames(on_sparse.joint("j1").q > 1)


def test_a_program_can_be_sampled_without_a_recording(sim):
    def checks(sim):
        d, j = sim.device("d"), sim.joint("j1")
        return dict(a_seen=d.a_on.latch(), j_full=(j.q >= 1.0 - 1e-9).held_for(0.1, eps=1e-9),
                    x_in_range=d.x.between(2.2, 4.0).default(False), y_high=sim.observer("s").y > 10)
    values = {name: [c.at(t) for t in T] for name, c in checks(sim).items()}
    assert values == dict(a_seen=[False, True, True, True, True],
                          j_full=[False, False, False, True, False],
                          x_in_range=[False, False, True, True, True],
                          y_high=[False, False, True, True, True])
    assert isinstance(checks(sim)["x_in_range"], Behavior) and isinstance(checks(sim)["x_in_range"], Stream)
    assert isinstance(sim.device("d").events("k"), EventStream)


# --- device state keyed by item, optional events, the merged log, scheduled() ---------------------

ITEMS = [
    {"i1": {"y": 5.0, "s": "u"}, "i2": {"y": 4.0, "s": "u"}},
    {"i1": {"y": 8.0, "s": "w"}, "i2": {"y": None, "s": "u"}},
    None,                                                            # the device did not report it
    {"i1": {"y": 9.0, "s": "w"}},                                    # i2 absent
    {"i1": {"s": "w"}, "i2": {"y": 8.5, "s": "w"}},                  # i1 has no y
]


def item_sim(**extra):
    s = series()
    s["device/d/items"] = ITEMS
    s["device/d/z"] = [{"hi": 2.0, "lo": 1.0}] * 5
    s.update(extra)
    return Binding.from_series(T, s)


def test_items_reads_one_field_per_item_with_a_leading_item_axis():
    y = item_sim().device("d").items("items", ["i1", "i2"], field="y")
    values = [y.at(t) for t in T]
    assert values[0].tolist() == [5.0, 4.0]
    assert values[1].tolist() == [8.0, None]                              # a None value is missing
    assert values[2].mask.tolist() == [True, True]                          # no dict at this time
    assert values[3].tolist() == [9.0, None]                                # i2 absent: default None
    assert values[4].tolist() == [None, 8.5]                                # field absent: default None
    assert list(y.schedule()) == list(T)
    assert y.expr.params["source"] == "device/d/items" and y.expr.params["field"] == "y"


def test_items_default_order_strings_and_whole_values():
    d = item_sim().device("d")
    y0 = d.items("items", ["i2", "i1", "i9"], field="y", default=0.0)
    assert y0.at(0.3).tolist() == [0.0, 9.0, 0.0]                      # order of names; absent -> default
    assert y0.at(0.1).tolist() == [None, 8.0, 0.0]                     # a None value stays missing
    state = d.items("items", ["i1", "i2"], field="s")
    assert list(state.at(0.4)) == ["w", "w"] and state.at(0.3)[1] is None
    zs = d.items("z", ["lo", "hi"])                       # no field: the item value itself
    assert zs.at(0.2).tolist() == [1.0, 2.0]
    assert (zs >= 1.5).at(0.0).tolist() == [False, True]


def test_items_constant_dict_bools_and_unknown_key():
    sim = item_sim(**{"device/d/flags": {"a": True, "b": False}})
    assert sim.device("d").items("flags", ["b", "a"]).at(9.0).tolist() == [False, True]
    assert sim.device("d").items("flags", ["a"]).schedule is None      # a constant has no schedule
    with pytest.raises(UnknownName, match="items"):
        sim.device("d").items("itemz", ["i1"])


def test_items_memory_runs_on_the_binding_schedule():
    hi = item_sim().device("d").items("items", ["i1"], field="y").running_max()
    assert [hi.at(t).tolist() for t in T] == [[5.0], [8.0], [8.0], [9.0], [9.0]]


def test_events_optional_gives_an_empty_stream_for_a_kind_that_never_fired(sim):
    assert list(sim.device("d").events("j", optional=True)) == []
    assert sim.device("d").events("j", optional=True).fold_timed(0, lambda n, t, e: n + 1).at(1.0) == 0
    assert len(sim.device("d").events("k", optional=True)) == 2
    with pytest.raises(UnknownName, match=r"\['k'\]"):
        sim.device("d").events("j")                            # the default stays strict
    with pytest.raises(UnknownName):
        sim.device("z").events("j", optional=True)             # the device must exist


def test_merged_event_log_is_in_emit_order():
    s = series()
    s["events/c/m"] = [(0.15, "first"), (0.3, "second")]               # ties with device d at 0.15
    sim = Binding.from_series(T, s)
    log = sim.events()
    assert [(t, e.device, e.kind) for t, e in log] == [
        (0.15, "d", "k"), (0.15, "c", "m"), (0.3, "c", "m"),
        (0.35, "d", "k")]                                   # equal times: series dict order
    assert log[1][1].payload == "first" and log[0][1].payload == {"n": 1}
    assert log.source == ("events/c/m", "events/d/k")    # device name order
    assert [e.device for _, e in sim.events(devices=["c"])] == ["c", "c"]
    assert [e.kind for _, e in sim.events(kinds=["k"])] == ["k"] * 2
    assert list(sim.events(devices=["c"], kinds=["j"], optional=True)) == []
    with pytest.raises(UnknownName):
        sim.events(devices=["c"], kinds=["k"])                # never fired on the chosen devices
    with pytest.raises(UnknownName):
        sim.events(devices=["z"])
    count = sim.events().fold_timed(0, lambda n, t, e: n + 1)
    assert [count.at(t) for t in (0.1, 0.15, 0.3, 0.4)] == [0, 2, 3, 4]
    reordered = Binding.from_series(T, s, event_order={"events/c/m": [0, 9], "events/d/k": [1, 5]})
    assert [e.device for _, e in reordered.events()][:2] == ["c", "d"]   # recorded order wins at a tie


def test_event_order_is_one_integer_per_event_of_an_event_path():
    s = series()
    s["events/c/m"] = [(0.15, "first"), (0.3, "second")]
    ok = {"events/c/m": (np.int64(0), 9), "events/d/k": np.array([1, 5])}    # numpy integers and integer arrays
    assert [e.device for _, e in Binding(T, s, event_order=ok).events()][:2] == ["c", "d"]
    assert len(Binding(T, s, event_order={"events/c/m": [0, 9]}).events()) == 4    # a path left out: list order
    for c, d, first in ((2**64 - 2, 2**64 - 1, ["c", "d"]), (2**64 - 1, 2**64 - 2, ["d", "c"])):  # one float apart
        big = {"events/c/m": [c, 2**70], "events/d/k": np.array([d, 1], dtype=np.uint64)}
        assert [e.device for _, e in Binding(T, s, event_order=big).events()][:2] == first   # compared exactly
    objects = {"events/c/m": np.array([0, 9], dtype=object), "events/d/k": (np.int8(1), 5)}
    assert [e.device for _, e in Binding(T, s, event_order=objects).events()][:2] == ["c", "d"]
    bad = [({"events/c/m": [True, 9]}, ValueError, r"event_order\['events/c/m'\] must hold integers \(not bools\), got True"),
           ({"events/c/m": [np.bool_(False), 9]}, ValueError, "must hold integers"),
           ({"events/c/m": np.array([False, True])}, ValueError, "must hold integers"),
           ({"events/c/m": [0.0, 9]}, ValueError, r"must hold integers, got 0\.0$"),
           ({"events/c/m": np.array([1.0, 9.0])}, ValueError, r"must hold integers, got 1\.0$"),
           ({"events/c/m": np.array([0, 9.5], dtype=object)}, ValueError, r"must hold integers, got 9\.5$"),
           ({"events/c/m": [0, 2**70, 9]}, ValueError, "has 3 indices for 2 events"),
           ({"events/c/m": np.array([0, 9, 1])}, ValueError, "has 3 indices for 2 events"),
           ({"events/c/m": np.array([[0, 9]])}, TypeError, "must be a sequence of integers, got ndarray"),
           ({"events/c/m": np.array(["0", "9"])}, ValueError, "must hold integers, got '0'"),
           ({"events/c/m": [0, np.timedelta64(1, "s")]}, ValueError, "must hold integers"),
           ({"events/c/m": [0, "1"]}, ValueError, "must hold integers"),
           ({"events/c/m": [0]}, ValueError, r"event_order\['events/c/m'\] has 1 indices for 2 events"),
           ({"events/c/m": [0, 1, 2]}, ValueError, "has 3 indices for 2 events"),
           ({"events/c/x": [0, 1]}, ValueError, r"'events/c/x' is not an event path of the series"),
           ({"device/d/a_on": [0]}, ValueError, "is not an event path"),
           ({"events/c/m": "01"}, TypeError, "must be a sequence of integers, got str"),
           ({"events/c/m": 0}, TypeError, "must be a sequence of integers, got int"),
           ({"events/c/m": np.array(0)}, TypeError, "must be a sequence of integers, got ndarray"),
           ([("events/c/m", [0, 1])], TypeError, "event_order must be a mapping from event paths to indices, got list")]
    for order, error, message in bad:
        with pytest.raises(error, match=message):
            Binding(T, s, event_order=order)


def test_event_order_refuses_masked_and_time_arrays_and_names_the_first_key_that_fails():
    s = series()
    s["events/c/m"] = [(0.15, "first"), (0.3, "second")]
    for dtype in (np.int64, np.uint64):
        masked = np.ma.MaskedArray(np.array([0, 9], dtype=dtype), mask=[False, True])
        message = r"event_order\['events/c/m'\] must be a sequence of integers, got MaskedArray"
        with pytest.raises(TypeError, match=message):
            Binding(T, s, event_order={"events/c/m": masked, "events/d/k": np.array([1, 5])})
        with pytest.raises(TypeError, match="got MaskedArray"):    # no masked item: refused all the same
            Binding(T, s, event_order={"events/c/m": np.ma.MaskedArray(np.array([0, 9], dtype=dtype))})
    for unit in ("m8[ns]", "M8[ns]", "m8[s]", "M8[D]", "m8"):
        times = np.array([0, 9]).astype(unit)
        with pytest.raises(ValueError, match=r"event_order\['events/c/m'\] must hold integers, got an array of"):
            Binding(T, s, event_order={"events/c/m": times})
    with pytest.raises(ValueError, match="must hold integers"):
        Binding(T, s, event_order={"events/c/m": [0, np.datetime64(1, "s")]})
    generic = list(np.array([0, 2]).view("M8"))        # datetimes without a unit: numpy cannot repr them
    for order in ({"events/c/m": generic}, {"events/d/k": np.array([1, 5]), "events/c/m": generic}):
        with pytest.raises(ValueError, match=r"event_order\['events/c/m'\] must hold integers, got a datetime64 scalar$"):
            Binding(T, s, event_order=order)
    for unit in ("M8[1000ms]", "M8[2s]", "M8[7D]", "m8[2s]", "M8[s]", "m8[s]"):   # numpy's repr can raise for these
        for count in (2**62, 10**18, 1):
            v = np.array([count]).view(unit)[0]
            message = re.escape(f"event_order['events/c/m'] must hold integers, got a {np.dtype(unit)} scalar") + "$"
            for order in ([0, v], np.array([0, v], dtype=object), (v, 1)):
                with pytest.raises(ValueError, match=message):
                    Binding(T, s, event_order={"events/c/m": order})
                with pytest.raises(ValueError, match=message):
                    Binding(T, s, event_order={"events/d/k": [1, 5], "events/c/m": order})
            with pytest.raises(ValueError, match=r"event_order\['events/c/m'\] must hold integers, got "):
                Binding(T, s, event_order={"events/c/m": [[v], 1]})          # a list holding one: no repr error
    with pytest.raises(ValueError, match=r"event_order\['events/d/k'\] has 1 indices for 2 events"):
        Binding(T, s, event_order={"events/d/k": np.array([1]), "events/c/m": [0, 1.5]})   # an array, then a list
    with pytest.raises(ValueError, match=r"event_order\['events/c/m'\] must hold integers, got 1\.5"):
        Binding(T, s, event_order={"events/c/m": [0, 1.5], "events/d/k": [0]})       # the first key decides
    with pytest.raises(ValueError, match=r"event_order\['events/d/k'\] has 1 indices for 2 events"):
        Binding(T, s, event_order={"events/d/k": [0], "events/c/m": [0, 1.5]})
    with pytest.raises(ValueError, match=r"event_order\['events/c/m'\] must hold integers \(not bools\)"):
        Binding(T, s, event_order={"events/d/k": [1, 5], "events/c/m": [0, True]})


def test_event_order_is_copied_when_the_binding_is_made():
    s = series()
    s["events/c/m"] = [(0.15, "first"), (0.3, "second")]
    for order in (np.array([1, 6]), np.array([1, 6], dtype=np.uint8), [1, 6], [np.int64(1), 6]):
        sim = Binding(T, s, event_order={"events/c/m": [5, 9], "events/d/k": order})
        assert [e.device for _, e in sim.events()][:2] == ["d", "c"]
        order[0] = 7                                           # c first if the order were read now
        assert [e.device for _, e in sim.events()][:2] == ["d", "c"]
    arrays = {"events/c/m": np.array([5, 9]), "events/d/k": np.array([1, 6])}
    sim = Binding(T, s, event_order=arrays)
    arrays["events/d/k"][0] = 7
    assert [e.device for _, e in sim.events()][:2] == ["d", "c"]


class _Flip(abc.Sequence):
    """``first`` on the first pass over it, ``later`` on every pass after; ``size`` is what ``len`` says."""

    def __init__(self, first, later, size=None):
        self.first, self.later, self.size, self.passes = first, later, size, 0

    def __len__(self):
        return len(self.first) if self.size is None else self.size

    def __getitem__(self, i):
        return (self.first if self.passes == 0 else self.later)[i]

    def __iter__(self):
        self.passes += 1
        return iter(self.first if self.passes == 1 else self.later)


class _FlipList(list):
    def __iter__(self):
        self.passes = getattr(self, "passes", 0) + 1
        return iter([5, 9] if self.passes == 1 else [2.5, 0.5])


class _FlipTuple(tuple):
    def __iter__(self):
        self.passes = getattr(self, "passes", 0) + 1
        return iter((5, 9) if self.passes == 1 else (None, None))


def test_event_order_keeps_exactly_the_items_it_checked():
    s = series()
    s["events/c/m"] = [(0.15, "first"), (0.3, "second")]
    laters = ([2.5, 0.5], ["b", "a"], [None, None], [True, False], [np.int64(2), np.int64(0)])
    for later in laters:
        for others in ({}, {"events/d/k": np.array([1, 6])}, {"events/d/k": [1, 6]}):
            flip = _Flip([5, 9], later)
            sim = Binding(T, s, event_order={**others, "events/c/m": flip})
            kept = sim._event_order["events/c/m"]
            assert kept == [5, 9] and set(map(type, kept)) == {int} and flip.passes == 1
            if others:
                assert [e.device for _, e in sim.events()][:2] == ["d", "c"]
    for first, size in (([5, 9, 7], 2), ([5], 2), ([5, 9], 3), ([5, 9], 1)):
        flip = _Flip(first, first, size)                     # its length and its items disagree: items count
        if len(first) == 2:
            assert Binding(T, s, event_order={"events/c/m": flip})._event_order["events/c/m"] == [5, 9]
        else:
            with pytest.raises(ValueError, match=rf"event_order\['events/c/m'\] has {len(first)} indices for 2 events"):
                Binding(T, s, event_order={"events/c/m": flip})
        assert flip.passes == 1
    for order in (_FlipList([5, 9]), _FlipTuple((5, 9))):  # subclasses read through their own __iter__
        sim = Binding(T, s, event_order={"events/d/k": [1, 6], "events/c/m": order})
        assert sim._event_order["events/c/m"] == [5, 9] and order.passes == 1


class _Meta(type):
    caller = None

    def __hash__(cls):                                       # runs while the types of the items are read
        if _Meta.caller is not None:
            _Meta.caller[0] = True
        return id(cls) // 16


class _Int(int, metaclass=_Meta):
    pass


def test_event_order_of_lists_checked_together_keeps_python_ints_for_short_and_long_values():
    from retriever.sim.binding import _event_order

    for n, k in ((1000, 3), (3, 1000), (1, 300), (2, 0)):    # many short values, a few long ones, empty ones
        paths = [f"events/d{j}/k" for j in range(n)]
        counts = dict.fromkeys(paths, k)
        for mixed in (False, True):
            orders = {p: (tuple if j % 2 else list)(range(j, j + k)) for j, p in enumerate(paths)}
            if mixed and k:
                orders[paths[0]] = [np.int64(9)] + list(orders[paths[0]])[1:]   # one numpy integer
            kept = _event_order(orders, counts)
            assert {p: list(map(int, o)) for p, o in orders.items()} == kept
            assert all(type(o) is list and set(map(type, o)) <= {int} for o in kept.values())
            assert all(kept[p] is not orders[p] for p in paths)
    with pytest.raises(ValueError, match=r"event_order\['events/d1/k'\] must hold integers, got 1\.5"):
        _event_order({"events/d0/k": [0] * 300, "events/d1/k": [0] * 299 + [1.5]},
                     {"events/d0/k": 300, "events/d1/k": 300})


def test_event_order_checks_a_copy_when_a_type_runs_code_as_it_is_read():
    s = series()
    s["events/c/m"] = [(0.15, "first"), (0.3, "second")]
    for others in ({}, {"events/d/k": [1, 6]}, {"events/d/k": np.array([1, 6])}):
        _Meta.caller = order = [9, _Int(5)]                 # its first item becomes a bool once it is read
        try:
            with pytest.raises(ValueError, match=r"event_order\['events/c/m'\] must hold integers \(not bools\)"):
                Binding(T, s, event_order={"events/c/m": order, **others})
        finally:
            _Meta.caller = None
    sim = Binding(T, s, event_order={"events/c/m": [9, _Int(5)], "events/d/k": [1, 6]})
    assert sim._event_order["events/c/m"] == [9, 5] and set(map(type, sim._event_order["events/c/m"])) == {int}
    for others in ({}, {"events/d/k": [1, 6]}, {"events/d/k": np.array([1, 6])}):
        _Index.caller = order = [_Index(9), 5]               # its last item becomes a bool once the first is read
        try:
            kept = Binding(T, s, event_order={"events/c/m": order, **others})._event_order["events/c/m"]
        finally:
            _Index.caller = None
        assert kept == [9, 5] and set(map(type, kept)) == {int} and order[-1] is True


class _Index(np.int64):
    caller = None

    def __index__(self):                                    # runs while the item is read as an index
        if _Index.caller is not None:
            _Index.caller[-1] = True
        return int(self)


def test_scheduled_puts_a_check_on_the_binding_schedule(sim):
    a = sim.device("d").a_on
    assert sim.scheduled(a) is a                                       # already on it
    fold = sim.device("d").events("k").fold_timed(0, lambda n, t, e: n + 1)
    assert list(fold.schedule()) == [0.15, 0.35]                             # its own event times
    on = sim.scheduled(fold)
    assert list(on.schedule()) == list(T) and [on.at(t) for t in T] == [fold.at(t) for t in T]
    mixed = a & (fold >= 1)                                               # different schedules: none
    assert mixed.schedule is None and list(sim.scheduled(mixed).schedule()) == list(T)
    const = sim.scheduled(sim.group("lot", "p").m_u > 0)
    assert list(const.schedule()) == list(T)


# --- sources, storage-backed leaves, unavailable kinds, reset, clock --------------------------------


def test_leaves_record_their_path_and_read_a_storage_column(sim):
    x = sim.device("d").x
    assert x.expr.op == "on" and x.expr.params["source"] == "device/d/x"
    inner = x.expr.operands[0]
    assert inner.expr.op == "sampled" and inner.expr.params["source"] == "device/d/x"
    assert sim.value("reduced", "r").expr.params["sparse"] is True
    check = (sim.device("d").x > 2.1) & (sim.joint("j1").q > 0.4) | (x < 0.0)
    assert sources(check) == ("device/d/x", "joint/j1/q")
    assert sim.device("d").x is x                               # one leaf per path
    assert isinstance(sim.device("d").events("k"), EventLog)


def test_sparse_values_are_missing_on_rows_without_an_entry():
    sim = Binding.from_series(T, {"body/b1/pose": Sparse([0, 2], np.array([[0.0] * 6 + [1.0], [1.0] * 7]))})
    pose = sim.body("b1").pose
    assert pose.at(0.0).tolist()[0] == 0.0 and pose.at(0.05).tolist()[0] == 0.0   # last row 0 has one
    assert pose.at(0.1) is None and pose.at(0.35) is None                     # rows 1 and 3 have none
    assert pose.at(-1.0) is None and pose.at(0.2).tolist() == [1.0] * 7
    assert list(sim.frames) == [0.0, 0.2] and list(sim.frame_rows) == [0, 2]


def test_unavailable_kind_raises_when_sampled_only():
    sim = Binding(T, {"joint/j1/q": np.zeros(5)}, unavailable=("body",))
    pose = sim.body("anything").pose                                         # reading is allowed
    assert sim.reads_frames(pos(pose) > 0)
    with pytest.raises(InputNotAvailable):
        pose.at(0.0)


def test_reset_and_capture_at_reset():
    sim = Binding.from_series(T, series())
    assert sim.reset_reference() == (0.0, "first row")
    j0 = sim.at_reset(sim.joint("j1").q + 0.0)
    assert [j0.at(t) for t in T] == [0.0] * 5
    later = Binding.from_series(T, series(), reset_time=0.05)
    assert later.reset_time == 0.05 and later.at_reset(later.joint("j1").q).at(0.4) is None   # no row at 0.05


def test_clock_keeps_a_row_once_period_seconds_passed():
    times = np.array([0.0, 0.019, 0.02, 0.03, 0.04, 0.0599999999995, 0.07])
    sim = Binding(times, {})
    assert list(sim.clock(period=0.02)) == [0.0, 0.02, 0.04, 0.0599999999995]   # tol absorbs float error
    assert list(sim.clock(period=0.02, tol=0.0)) == [0.0, 0.02, 0.04, 0.07]
    assert list(sim.clock(period=0.02, after=0.0)) == [0.019, 0.04, 0.0599999999995]
    assert list(sim.clock(period=0.02, on=[0.02, 0.07])) == [0.02]


def test_from_storage_reads_dotted_columns_and_matches_from_series():
    pose = np.tile([1.0, 2.0, 3.0, 0.0, 0.0, 0.0, 1.0], (5, 1))
    q = np.array([0.0, 0.5, 1.0, 1.0, 0.2])
    x = np.array([2.0, np.nan, 2.5, 3.0, 3.5])
    store = Storage.from_numpy(T, {"joint.j1.q": q, "device.d.x": x, "body.b1.pose": pose})
    sim = Binding.from_storage(store, frame_rows=[1, 3], sparse=["body.b1.pose"],
                               events={"events.c.m": [(0.2, None)]}, constants={"lot.p.m_u": 0.001})
    ref = Binding.from_series(T, {"joint/j1/q": q, "device/d/x": x,
                                  "body/b1/pose": Sparse([1, 3], pose[[1, 3]]),
                                  "events/c/m": [(0.2, None)], "lot/p/m_u": Constant(0.001)})
    a = (sim.joint("j1").q > 0.4).held_time() + sim.device("d").x.default(0.0)
    b = (ref.joint("j1").q > 0.4).held_time() + ref.device("d").x.default(0.0)
    assert [a.at(t) for t in T] == [b.at(t) for t in T]
    assert [sim.body("b1").pose.at(t) is None for t in T] == [True, False, True, False, True]
    assert sim.reads_frames(pos(sim.body("b1").pose)[2] > 0) and not sim.reads_frames(a > 0)
    assert sources(a) == ("joint.j1.q", "device.d.x")              # the storage column names
    assert sim.joint("j1").q.expr.operands[0].expr.params["values"] is not None
    assert sim.group("lot", "p").m_u.at(5.0) == 0.001
    assert [t for t, _ in sim.device("c").events("m")] == [0.2]
    with pytest.raises(ValueError, match="frame_rows"):
        Binding.from_storage(store, sparse=["body.b1.pose"])


def test_sparse_rows_in_any_order_are_sorted_with_their_values():
    sim = Binding.from_series(T, {"body/b1/x": Sparse([3, 1], np.array([30.0, 10.0])),
                                  "body/b2/x": Sparse(np.array([4, 0]), [{"k": 4}, {"k": 0}])})
    assert [sim.body("b1").x.at(t) for t in T] == [None, 10.0, None, 30.0, None]
    assert sim.body("b2").x.at(0.0) == {"k": 0} and sim.body("b2").x.at(0.4) == {"k": 4}
    assert list(sim.frame_rows) == [0, 1, 3, 4]
    with pytest.raises(ValueError, match="distinct"):
        Binding.from_series(T, {"body/b1/x": Sparse([2, 1, 2], np.zeros(3))})
    with pytest.raises(ValueError, match="indices of the 5 times"):
        Binding.from_series(T, {"body/b1/x": Sparse([0, 5], np.zeros(2))})
    with pytest.raises(ValueError, match="row indices"):
        Binding.from_series(T, {"body/b1/x": Sparse([0.5], np.zeros(1))})


def test_value_rules_of_storage_leaves():
    # A Storage column is the leaf of every value, so these follow Storage.behavior:
    sim = Binding.from_series(T, {
        "body/b1/x": Sparse([0, 2], np.array([np.nan, 2.0])),
        "device/d/level": [1.0, None, 2.0, 3.0, 4.0],
        "device/d/kept": Constant({"a": 1.0, "b": 2.0}),
        "device/d/tags": [{"a": "u", "b": "w"}] * 5,
    })
    assert sim.body("b1").x.at(0.0) is None          # a missing sparse value reads None, not a masked scalar
    assert (sim.body("b1").x > 1.0).at(0.0) is None
    level = sim.device("d").level
    assert level.at(0.1) is None and level.at(0.2) == 2.0
    assert level.dtype is None                         # a list holding None declares no dtype
    assert sim.device("d").items("kept", ["a", "b"]).at(0.3).tolist() == [1.0, 2.0]   # a Constant dict is read
    tags = sim.device("d").items("tags", ["a", "b"])
    assert tags.at(0.0).tolist() == ["u", "w"] and tags.shape is None   # an object item leaf declares no shape


def test_reads_frames_counts_sparse_leaves_of_this_binding_only():
    a = Binding.from_series(T, {"body/b1/x": Sparse([1], np.array([1.0])), "joint/j1/q": np.zeros(5)})
    b = Binding.from_series(T, {"body/b1/x": Sparse([1], np.array([1.0]))})
    assert a.reads_frames(a.body("b1").x + a.joint("j1").q)
    assert not a.reads_frames(a.joint("j1").q > 0)
    assert not a.reads_frames(b.body("b1").x > 0)     # another binding's sparse leaf
    assert b.reads_frames(b.body("b1").x > 0)


def test_frame_rows_are_checked_before_any_integer_conversion():
    times = np.array([0.0, 1.0])
    assert list(Binding(times, {}, frame_rows=[1]).frames) == [1.0]
    ok = Binding(times, {}, frame_rows=np.array([0.0, 1.0]))            # exactly integral floats are indices
    assert ok.frame_rows.dtype == np.int64 and list(ok.frames) == [0.0, 1.0]
    for bad, match in (([-1], "indices of the 2 times"),               # never counts from the end
                       ([0.5], "fractional"),
                       ([2], "indices of the 2 times"),                # len(rows) is out of range
                       ([np.nan], "non-finite"),
                       ([np.inf], "non-finite"),
                       ([True], "row indices"),
                       ([[0]], "1-D")):
        with pytest.raises(ValueError, match=match):
            Binding(times, {}, frame_rows=bad)
    store = Storage.from_numpy(times, {"body.b1.x": np.array([1.0, 2.0])})
    with pytest.raises(ValueError, match="fractional"):
        Binding.from_storage(store, frame_rows=[0.5], sparse=["body.b1.x"])
    with pytest.raises(ValueError, match="indices of the 2 times"):
        Binding.from_storage(store, frame_rows=[-1])
    with pytest.raises(ValueError, match="non-finite"):
        Binding.from_series(times, {"body/b1/x": Sparse([np.nan], np.zeros(1))})
    assert list(Binding.from_series(times, {"body/b1/x": Sparse([1.0], np.zeros(1))}).frame_rows) == [1]


def test_a_bool_among_row_indices_raises_before_numpy_turns_it_into_an_integer():
    times = np.array([0.0, 1.0, 2.0])
    for bad in ([True, 0], [np.True_, 0], [0, False], [True, 2.0], (False, 1), [np.array(True), 1],
                np.array([1, True], dtype=object), [True, False], np.array([True, False])):
        with pytest.raises(ValueError, match="row indices"):
            Binding(times, {}, frame_rows=bad)
        with pytest.raises(ValueError, match="row indices"):
            Binding(times, {"body/b1/x": Sparse(bad, np.zeros(len(bad)))})
    store = Storage.from_numpy(times, {"body.b1.x": np.array([1.0, 2.0, 3.0])})
    with pytest.raises(ValueError, match="row indices"):
        Binding.from_storage(store, frame_rows=[True, 2], sparse=["body.b1.x"])
    assert list(Binding(times, {}, frame_rows=[2, 0]).frame_rows) == [2, 0]    # integers keep working
    assert list(Binding(times, {}, frame_rows=(np.int32(1), 2)).frames) == [1.0, 2.0]
    assert list(Binding(times, {"body/b1/x": Sparse([2, 0], np.array([5.0, 4.0]))}).frame_rows) == [0, 2]


def test_a_bool_is_never_a_time_or_a_tick_rate():
    with pytest.raises(ValueError, match="times"):
        Binding([True, 2.0], {})
    with pytest.raises(ValueError, match="times"):
        Binding(np.array([False, True]), {})
    with pytest.raises(ValueError, match="tick_rate"):
        Binding(T, {}, tick_rate=True)
    with pytest.raises(ValueError, match="on"):
        Binding(T, {}, on=[True, 0.2])
    sim = Binding(T, {})
    sim.add_clock("flags", lambda: [False, True])
    with pytest.raises(ValueError, match="flags"):
        sim.ticks("flags")


def test_item_lists_with_bools_are_not_turned_into_numbers():
    times = np.array([0.0, 1.0])
    sim = Binding.from_series(times, {"device/d/v": [{"a": [True, False]}, {"a": [1, 2]}]})
    first = sim.device("d").items("v", ["a"]).at(0.0)
    assert first.dtype == object and first[0] == [True, False] and isinstance(first[0][0], bool)
    sim = Binding.from_series(times, {"device/d/v": [{"a": [True, 2]}, {"a": [1, 2]}]})
    assert sim.device("d").items("v", ["a"]).at(0.0)[0] == [True, 2]
    sim = Binding.from_series(times, {"device/d/v": [{"a": [0.5, 2]}, {"a": [1, 2]}]})
    assert sim.device("d").items("v", ["a"]).at(0.0).tolist() == [[0.5, 2.0]]   # numeric lists: floats
    sim = Binding.from_series(times, {"device/d/v": [{"a": np.array(1.5)}, {"a": 2.0}]})
    values = sim.device("d").items("v", ["a"])
    assert values.at(0.0).dtype == float and values.at(0.0).tolist() == [1.5]  # a 0-d array is its scalar
    sim = Binding.from_series(times, {"device/d/v": [{"a": np.array(True)}, {"a": False}]})
    assert sim.device("d").items("v", ["a"]).at(0.0).tolist() == [True]


def test_times_schedule_times_reset_time_and_tick_rate_are_checked_real_numbers():
    import datetime as dt
    from collections import deque
    for bad in ([0.0, np.nan], [0.0, 1j], ["0.1"], [0.0, dt.datetime(2020, 1, 1)], [[0.0, 0.1]], [0.2, 0.1],
                np.array(["2020-01-01"], dtype="M8[D]"), np.array([0.0, True], dtype=object), deque([0.0, True])):
        with pytest.raises(ValueError, match="times"):
            Binding(bad, {})
        with pytest.raises(ValueError, match="on"):
            Binding(T, {}, on=bad)
    for bad in (True, np.bool_(True), np.nan, np.inf, "0", 1j, np.timedelta64(1, "s"), 10**400, np.array([0.0])):
        with pytest.raises(ValueError, match="reset_time"):
            Binding(T, {}, reset_time=bad)
        with pytest.raises(ValueError, match="tick_rate"):
            Binding(T, {}, tick_rate=bad)
    for bad in (0, -1.0):
        with pytest.raises(ValueError, match="tick_rate"):
            Binding(T, {}, tick_rate=bad)
    for bad in ([0, np.nan], [0, "1"], [0, 1j], [0, dt.date(2020, 1, 1)], deque([0, True])):
        with pytest.raises(ValueError, match="row indices|non-finite"):
            Binding(T, {}, frame_rows=bad)
    sim = Binding(deque([0.0, 0.5]), {}, reset_time=np.float32(0.25), tick_rate=np.int64(4))
    assert list(sim.rows) == [0.0, 0.5] and sim.reset_reference() == (0.25, "given reset_time")
    assert type(sim.reset_reference()[0]) is float and sim.tick_rate == 4.0
    assert list(Binding(np.array([0, 1], dtype=np.int32), {}).rows) == [0.0, 1.0]


def test_item_vectors_of_bools_give_one_bool_array_and_mixed_vectors_stay_as_given():
    times = np.array([0.0, 1.0])
    sim = Binding.from_series(times, {"device/d/v": [{"a": [True, False], "b": [False, False]},
                                                     {"a": [False, True], "b": [True, True]}]})
    flags = sim.device("d").items("v", ["a", "b"])
    assert flags.at(0.0).dtype == bool and flags.at(0.0).tolist() == [[True, False], [False, False]]
    assert flags.at(1.0).tolist() == [[False, True], [True, True]]
    sim = Binding.from_series(times, {"device/d/v": [{"a": np.array([True, False])},       # b absent: masked
                                                     {"a": (False, True), "b": np.array([True, True])}]})
    flags = sim.device("d").items("v", ["a", "b"])
    first = flags.at(0.0)
    assert first.dtype == bool and first.mask.tolist() == [[False, False], [True, True]]
    assert first.tolist() == [[True, False], [None, None]] and flags.at(1.0).tolist() == [[False, True], [True, True]]
    sim = Binding.from_series(times, {"device/d/v": [{"a": [[True], [False]]}, {"a": [[False], [False]]}]})
    assert sim.device("d").items("v", ["a"]).at(0.0).shape == (1, 2, 1)                   # any vector shape
    for mixed in ([{"a": [True, False], "b": [1, 2]}, {"a": [True, True], "b": [3, 4]}],     # bools and numbers
                  [{"a": [True, False]}, {"a": [True, False, True]}],                        # two shapes
                  [{"a": [True, 1]}, {"a": [False, 0]}]):                                    # mixed in one list
        values = Binding.from_series(times, {"device/d/v": mixed}).device("d").items("v", sorted(mixed[0]))
        assert values.at(0.0).dtype == object and values.at(0.0)[0] == mixed[0]["a"]


def test_times_and_on_arrays_are_checked_on_their_exact_values():
    from fractions import Fraction
    for bad in ([[True, 0.1]], [np.array([True]), [0.1]]):
        with pytest.raises(ValueError, match="on must be real numbers, got a bool"):
            Binding(T, {}, on=bad)
        with pytest.raises(ValueError, match="times must be real numbers, got a bool"):
            Binding(bad, {})
    with pytest.raises(ValueError, match="times must be a sorted 1-D array, got 9007199254740993 before"):
        Binding([2**53 + 1, 2**53], {})
    with pytest.raises(ValueError, match="on must be a sorted 1-D array, got 1/3 before"):
        Binding(T, {}, on=[Fraction(1, 3), 1 / 3])
    with pytest.raises(ValueError, match="times must be real numbers within the float range"):
        Binding([0, 10**400], {})
    with pytest.raises(ValueError, match="tick_rate must be .* within the float range"):
        Binding(T, {}, tick_rate=Fraction(1, 10**400))
    sim = Binding(T, {})
    sim.add_clock("flags", lambda: [[False], [True]])
    with pytest.raises(ValueError, match="clock 'flags' must be real numbers, got a bool"):
        sim.ticks("flags")
    assert list(Binding([2**53, 2**53 + 1], {}).rows) == [2.0**53, 2.0**53]
    assert list(Binding(np.array([0.0, 0.5], dtype=">f8"), {}).rows) == [0.0, 0.5]


@pytest.mark.skipif(np.finfo(np.longdouble).nmant <= 52, reason="long double is a float64 here")
def test_long_double_times_beyond_the_float_range_or_decreasing_raise():
    one = np.longdouble(1)
    with pytest.raises(ValueError, match="times must be real numbers within the float range"):
        Binding(np.array([0, 1], dtype=np.longdouble) * np.ldexp(one, 2000), {})
    with pytest.raises(ValueError, match="times must be a sorted 1-D array"):
        Binding(np.array([one + np.ldexp(one, -60), one]), {})
    with pytest.raises(ValueError, match="tick_rate must be .* within the float range"):
        Binding(T, {}, tick_rate=np.ldexp(one, -16000))


def test_item_vectors_held_in_object_arrays_follow_the_same_rules():
    times = np.array([0.0, 1.0])

    def obj(*values):
        return np.array(values, dtype=object)

    sim = Binding.from_series(times, {"device/d/v": [{"a": obj(True, False)}, {"a": obj(False, True)}]})
    flags = sim.device("d").items("v", ["a"])
    assert flags.at(0.0).dtype == bool and flags.at(0.0).tolist() == [[True, False]]
    sim = Binding.from_series(times, {"device/d/v": [{"a": obj(1, 2.5)}, {"a": obj(3, 4)}]})
    values = sim.device("d").items("v", ["a"])
    assert values.at(0.0).dtype == float and values.at(1.0).tolist() == [[3.0, 4.0]]
    sim = Binding.from_series(times, {"device/d/v": [{"a": obj(True, 2)}, {"a": obj(False, 1)}]})
    mixed = sim.device("d").items("v", ["a"]).at(0.0)
    assert mixed.dtype == object and mixed[0].tolist() == [True, 2]               # bools and numbers: as given


def test_items_of_a_sparse_entry_read_each_recorded_value():
    T3 = np.array([0.0, 0.1, 0.2])
    for rows, values, want in (([0, 2], [{"a": 1}, {"a": 9}], [1, None, 9]),
                               ([0, 1, 2], [{"a": 1}, {"a": 5}, {"a": 9}], [1, 5, 9])):
        sim = Binding.from_series(T3, {"device/d/items": Sparse(rows, values)})
        got = sim.device("d").items("items", ["a"])
        assert [None if v is None else int(np.asarray(v)[0]) for v in (got.at(t) for t in T3)] == want


def test_step_infers_sparse_inputs_and_keeps_constant_fills():
    sim = Binding.from_series(T, {
        "joint/arm/q": [1., 2., 3., 4., 5.],
        "body/box/z": Sparse([1, 3], [0.5, 0.7]),
        "body/box/fill": Constant(2.0),
    })
    dense, sparse = sim.joint("arm").q, sim.body("box").z
    fill = sim.body("box").fill
    outputs = {"sparse": sparse, "mixed": dense + sparse.default(fill)}
    program = step_program(outputs)
    assert set(program.inputs) == {"joint/arm/q", "body/box/z"}
    assert program.replay(T)[1] == [{name: s.at(t) for name, s in outputs.items()} for t in T]


def test_step_infers_unavailable_leaf_but_refuses_to_read_it():
    sim = Binding.from_series(T, {}, unavailable=["contact"])
    program = step_program(sim.group("contact", "pad")["f"])
    assert set(program.inputs) == {"contact/pad/f"}
    with pytest.raises(InputNotAvailable, match="contact/pad/f"):
        program.read_inputs(0.0)


@pytest.mark.parametrize("path", ["joint/arm/q", "body/box/z"])
def test_step_freeze_guard_keeps_row_schedule_under_a_coarse_binding(path):
    sim = Binding(T, {"joint/arm/q": [1., 2., 3., 4., 5.],
                      "body/box/z": Sparse([1, 3], [0.5, 0.7])}, on=T[::2])
    kind, name, field = path.split("/")
    value = sim.group(kind, name)[field]
    program = step_program(value.default(0.0).frozen_after(0.1))
    with pytest.raises(ValueError, match="frozen_after"):
        program.replay(T[::2])


def test_step_infers_distinct_inputs_for_sparse_items_on_one_path():
    sim = Binding.from_series(T, {"device/d/items": Sparse([0, 2], [{"a": 1, "b": 2}, {"a": 9, "b": 8}])})
    group = sim.device("d")
    a, b = group.items("items", ["a"]).single(), group.items("items", ["b"]).single()
    program = step_program({"a": a, "b": b})
    assert len(program.inputs) == 2
    assert program.replay(T)[1] == [{"a": a.at(t), "b": b.at(t)} for t in T]


def test_events_reads_an_iterator_of_kinds_once():
    sim = Binding.from_series(np.array([0.0, 1.0]), {"events/d/k": [(0.5, None)]})
    assert len(list(sim.events(kinds=["k"]))) == len(list(sim.events(kinds=iter(["k"])))) == 1


def test_has_device_agrees_with_names_for_a_device_with_events_only():
    sim = Binding.from_series(np.array([0.0, 1.0]), {"events/d/k": [(0.5, None)]})
    assert "d" in sim.names("device") and sim.has_device("d") and not sim.has_device("d", "x")


def test_items_of_an_unavailable_kind_raise_when_sampled_like_a_direct_read():
    T1 = np.array([0.0])
    for series in ({"lot/p/x": [{"a": 7.0}]}, {}):
        sim = Binding.from_series(T1, series, unavailable=["lot"])
        with pytest.raises(InputNotAvailable):
            sim.group("lot", "p")["x"].at(0.0)
        with pytest.raises(InputNotAvailable):
            sim.group("lot", "p").items("x", ["a"]).at(0.0)


def test_event_log_does_not_shadow_top_level_events():
    assert not hasattr(sim_pkg, "Events")
    assert "Events" not in sim_pkg.__all__
    assert "EventLog" in sim_pkg.__all__
    assert sim_pkg.EventLog is EventLog
    ns = {"Events": AdapterEvents}
    exec("from retriever.sim import *", ns)
    assert ns["Events"] is AdapterEvents
    assert ns["EventLog"] is EventLog


def test_binding_constructor_options_and_clock_requires_keyword_period():
    from inspect import signature
    assert tuple(signature(Binding).parameters) == (
        "times", "series", "on", "frame_rows", "unavailable", "event_order",
        "reset_time", "sep", "default_clock", "tick_rate", "keyless",
    )
    with pytest.raises(TypeError):
        Binding(T, {}).clock(0.02)


def test_unavailable_rejects_bare_strings_and_invalid_kind_names():
    with pytest.raises(TypeError, match="unavailable"):
        Binding(T, {}, unavailable="body")
    with pytest.raises(TypeError, match="unavailable"):
        Binding(T, {}, unavailable=b"body")
    with pytest.raises(TypeError, match="unavailable"):
        Binding(T, {}, unavailable=[123])
    with pytest.raises(ValueError, match="bad/kind"):
        Binding(T, {}, unavailable=["bad/kind"])
    sim = Binding(T, {}, unavailable=("body", "body"))
    assert sim._unavailable == ("body",)


def test_has_device_aligns_with_unavailable():
    sim = Binding(T, {"joint/j1/q": np.zeros(5)}, unavailable=("device",))
    assert sim.has_device("d") and sim.has_device("d", "x")
    leaf = sim.device("d").x
    with pytest.raises(InputNotAvailable):
        leaf.at(0.0)
    body_unavail = Binding(T, {"joint/j1/q": np.zeros(5)}, unavailable=("body",))
    assert not body_unavail.has_device("d")


def test_events_rejects_bare_strings_and_requires_keyword_arguments():
    sim = Binding.from_series(T, {"events/d/k": [(0.1, None)]})
    with pytest.raises(TypeError):
        sim.events(["d"])
    with pytest.raises(TypeError, match="devices"):
        sim.events(devices="d")
    with pytest.raises(TypeError, match="kinds"):
        sim.events(kinds="k")
    with pytest.raises(TypeError, match="kinds"):
        sim.events(kinds="grasp", optional=True)
    with pytest.raises(TypeError, match="devices"):
        sim.events(devices=b"d")


def test_group_events_are_sorted_and_validated():
    sim = Binding.from_series(T, {"events/d/k": [(0.3, "c"), (0.1, "a"), (0.2, "b")]})
    log = sim.device("d").events("k")
    assert log == [(0.1, "a"), (0.2, "b"), (0.3, "c")]
    folded = log.fold_timed("", lambda acc, ts, v: acc + v)
    assert [folded.at(t) for t in T] == ["", "a", "ab", "abc", "abc"]
    held = log.hold("init")
    assert [held.at(t) for t in T] == ["init", "a", "b", "c", "c"]

    tied = Binding.from_series(
        T,
        {"events/d/k": [(0.15, "late"), (0.15, "early")], "events/c/m": [(0.15, "mid")]},
        event_order={"events/d/k": [9, 1], "events/c/m": [5]},
    )
    assert tied.device("d").events("k") == [(0.15, "early"), (0.15, "late")]
    assert [e.payload for _, e in tied.events()] == ["early", "mid", "late"]

    for bad, err in (
        ("not_pairs", TypeError),
        (["bad_item"], TypeError),
        ([(np.nan, None)], ValueError),
        ([(True, None)], ValueError),
    ):
        with pytest.raises(err):
            Binding.from_series(T, {"events/d/k": bad})


def test_reads_frames_and_reads_sparse_walk_params_operands():
    a = Binding.from_series(T, {"body/b1/x": Sparse([0, 2], np.array([0.0, 2.0])), "joint/j1/q": np.zeros(5)})
    b = Binding.from_series(T, {"body/b1/x": Sparse([0, 2], np.array([0.0, 2.0]))})
    held_sparse = (a.body("b1").x > 1.0).rising().hold(False)
    folded_sparse = (a.body("b1").x > 1.0).rising().fold_timed(0, lambda n, t, v: n + 1)
    held_dense = (a.joint("j1").q > 1.0).rising().hold(False)
    held_other = (b.body("b1").x > 1.0).rising().hold(False)
    assert reads_sparse(held_sparse) and a.reads_frames(held_sparse)
    assert reads_sparse(folded_sparse) and a.reads_frames(folded_sparse)
    assert not reads_sparse(held_dense) and not a.reads_frames(held_dense)
    assert reads_sparse(held_other) and not a.reads_frames(held_other)


def test_frozen_after_reset_checks_leaf_specific_sparse_frames():
    sim = Binding.from_series(T, {
        "body/b1/x": Sparse([0, 2], np.array([1.0, 2.0])),
        "body/b2/x": Sparse([1, 3], np.array([10.0, 20.0])),
    })
    # Union of sparse frames includes 0.1, yet b1 has no entry at row 1 (0.1 s).
    f1, r1 = sim.frozen_after_reset(sim.body("b1").x, 0.1)
    assert f1.at(0.4) is None and r1.at(0.4) is False
    # b2 DOES have a frame at row 1 (0.1 s).
    f2, r2 = sim.frozen_after_reset(sim.body("b2").x, 0.1)
    assert f2.at(0.4) == 10.0 and r2.at(0.4) is True
    # Combined sparse leaves require both leaves to have a frame at the cutoff tick.
    f_both, r_both = sim.frozen_after_reset(sim.body("b1").x + sim.body("b2").x, 0.1)
    assert f_both.at(0.4) is None and r_both.at(0.4) is False
    # Held sparse stream still resolves to its underlying sparse leaf frames.
    held = (sim.body("b1").x > 0.5).rising().hold(False)
    _, r_held = sim.frozen_after_reset(held, 0.1)
    assert r_held.at(0.4) is False
    # Unavailable leaf is never ready even when other sparse leaves exist.
    unavail = Binding.from_series(T, {"body/b2/x": Sparse([1], np.array([10.0]))}, unavailable=("lot",))
    _, r_unavail = unavail.frozen_after_reset(unavail.group("lot", "p").x, 0.1)
    assert r_unavail.at(0.4) is False


def test_array_like_entries_are_not_silently_bound_as_constants():
    import array
    from collections import deque

    class SeriesLike:
        def __init__(self, values):
            self._v = values

        def __len__(self):
            return len(self._v)

        def __array__(self, dtype=None, copy=None):
            return np.asarray(self._v, dtype=dtype)

    class DlpackLike:
        def __init__(self, values):
            self._v = np.asarray(values)

        def __len__(self):
            return len(self._v)

        def __dlpack__(self):
            return self._v.__dlpack__()

    class ScalarArrayLike:
        def __array__(self, dtype=None, copy=None):
            return np.array(1.0, dtype=dtype)

    for bad in (
        array.array("d", [1.0, 2.0]),
        memoryview(np.array([1.0, 2.0])),
        range(2),
        deque([1.0, 2.0]),
        SeriesLike([1.0, 2.0]),
        DlpackLike([1.0, 2.0]),
    ):
        with pytest.raises(ValueError, match="one per time"):
            Binding.from_series(T, {"device/d/x": bad})

    for scalar_arr in (np.array(1.0), ScalarArrayLike()):
        with pytest.raises(ValueError, match="Constant"):
            Binding.from_series(T, {"device/d/x": scalar_arr})

    ok_arr = array.array("d", [1.0, 2.0, 3.0, 4.0, 5.0])
    ok_mv = memoryview(np.array([10.0, 20.0, 30.0, 40.0, 50.0]))
    ok_range = range(5)
    ok_series = SeriesLike([2.0, 4.0, 6.0, 8.0, 10.0])
    sim = Binding.from_series(T, {
        "device/d/arr": ok_arr,
        "device/d/mv": ok_mv,
        "device/d/rng": ok_range,
        "device/d/ser": ok_series,
        "device/d/const_rng": Constant(range(3)),
        "device/d/scalar_np": np.float64(7.5),
    })
    assert sim.device("d").arr.at(0.2) == 3.0
    assert sim.device("d").mv.at(0.2) == 30.0
    assert sim.device("d").rng.at(0.2) == 2
    assert sim.device("d").ser.at(0.2) == 6.0
    assert list(sim.device("d").const_rng.at(9.0)) == [0, 1, 2]
    assert sim.device("d").scalar_np.at(9.0) == 7.5 and sim.device("d").scalar_np.schedule is None


def test_custom_groups_and_values_share_a_kind():
    sim = Binding(T, {"field/a/x": Constant(2), "field/b": Constant(3)})
    assert sim.names("field") == ["a", "b"]
    assert sim.group("field", "a").x.at(0) == 2
    assert sim.value("field", "b").at(0) == 3
    with pytest.raises(UnknownName, match="field"):
        sim.names("unknown")
    with pytest.raises(UnknownName, match="a.*b"):
        sim.value("field", "unknown")
    with pytest.raises(ValueError, match="is a group"):
        sim.value("field", "a")
    with pytest.raises(ValueError, match="is a value"):
        sim.group("field", "b")


@pytest.mark.parametrize("paths", [("g/n", "g/n/k"), ("g/n/k", "g/n")])
def test_same_name_cannot_mix_path_shapes(paths):
    with pytest.raises(ValueError, match="mixed keyed and keyless"):
        Binding(T, dict.fromkeys(paths, Constant(0)))


def test_custom_unavailable_shape_and_invalid_components():
    sim = Binding(T, {}, unavailable=["field"])
    for signal in (sim.group("field", "a").x, sim.value("field", "b")):
        with pytest.raises(InputNotAvailable):
            signal.at(0)
    for name in ("", "bad//name"):
        with pytest.raises(ValueError):
            sim.group("field", name)
    for path in ("field/a/", "field//x", "field/ /b"):
        with pytest.raises(ValueError):
            Binding(T, {path: Constant(0)})


def test_storage_custom_groups_and_values():
    store = Storage.from_numpy(T, {"field.a.x": np.arange(len(T)), "field.b": np.arange(len(T)) + 5})
    sim = Binding.from_storage(store)
    assert sim.group("field", "a").x.at(T[1]) == 1
    assert sim.value("field", "b").at(T[1]) == 6


def test_paths_preserve_names_and_declared_scalar_kinds():
    sim = Binding(T, {"state/a/b/x": Constant(3), "raw/a/b": Constant(4),
                      "other/a/b": Constant(5)}, keyless=["raw"])
    assert sim.group("state", "a/b").x.at(0) == 3
    assert sim.value("raw", "a/b").at(0) == 4
    assert sim.group("other", "a").b.at(0) == 5
    store = Storage.from_numpy(T, {"body.link.1.pose": np.arange(len(T))})
    assert Binding.from_storage(store).body("link.1").pose.at(T[1]) == 1


def test_event_paths_and_unavailable_coverage():
    sim = Binding(T, {}, unavailable=["device", "events"])
    for read in (sim.group, sim.value):
        with pytest.raises(ValueError, match=r"device\(name\).events\(kind\).*sim.events"):
            read("events", "d")
    for optional in (True, False):
        with pytest.raises(InputNotAvailable, match="events/d/start"):
            sim.device("d").events("start", optional=optional)
        with pytest.raises(InputNotAvailable, match="events/"):
            sim.events(optional=optional)
    with pytest.raises(InputNotAvailable, match="device/d"):
        _ = sim.device("d").keys
    sim = Binding(T, {"events/a/start": [(0, 1)]}, unavailable=["device"])
    assert sim.device("a").events("start") == [(0, 1)]
    assert sim.has_device("unknown")
    with pytest.raises(InputNotAvailable, match="events/unknown"):
        sim.device("unknown").events("start")
    with pytest.raises(InputNotAvailable, match="events/unknown"):
        sim.events(devices=["unknown"], optional=True)


def test_invalid_keys_and_event_log_values_name_the_input():
    for value in (None, 4):
        with pytest.raises(TypeError, match="events/d/k"):
            Binding(T, {"events/d/k": value})
    with pytest.raises(TypeError, match="123"):
        Binding(T, {123: 0})
    with pytest.raises(ValueError, match="path"):
        Binding(T, {"state/ /key": 0})


@pytest.mark.parametrize("optional", [False, True])
def test_fired_event_with_unavailable_log(optional):
    sim = Binding(T, {"device/d/x": Constant(1), "device/e/x": Constant(2), "events/d/go": [(0, 1)]}, unavailable=("events",))
    with pytest.raises(InputNotAvailable, match="events/d/go"):
        sim.device("d").events("go", optional=optional)
    for filters, path in (({"devices": ["d", "e"], "kinds": ["go", "stop"]}, "events/d/go"),
                          ({"kinds": ["go"]}, "events/*/go"), ({"devices": ["d"]}, "events/d/*")):
        with pytest.raises(InputNotAvailable) as error:
            sim.events(**filters, optional=optional)
        assert path in str(error.value)


def test_group_validates_field_and_event_components():
    d = Binding(T, {"device/d/x": Constant(1)}).device("d")
    with pytest.raises(ValueError, match="key must be"):
        d["x/y"]
    with pytest.raises(ValueError, match="key must be"):
        d.items("x/y", [])
    for kind in ("bad/name", " "):
        with pytest.raises(ValueError, match="event kind must be"):
            d.events(kind, optional=True)


@pytest.mark.parametrize("kinds,error", [("raw", TypeError), (["raw/x"], ValueError), (["events"], ValueError)])
def test_invalid_keyless_kinds(kinds, error):
    with pytest.raises(error):
        Binding(T, {}, keyless=kinds)


@pytest.mark.parametrize("unavailable", [(), ("events",)])
def test_device_filter_entries_must_be_strings(unavailable):
    sim = Binding(T, {}, unavailable=unavailable)
    with pytest.raises(TypeError, match=r"device must be a string, got \[42\]"):
        sim.events(devices=[[42]])


@pytest.mark.parametrize("unavailable", [(), ("events",)])
@pytest.mark.parametrize("kind", [42, " ", "a/b"])
def test_event_kind_validation_matches_group(kind, unavailable):
    sim = Binding(T, {"device/d/x": Constant(1)}, unavailable=unavailable)
    with pytest.raises(ValueError, match="event kind must be") as group_error:
        sim.device("d").events(kind, optional=True)
    with pytest.raises(ValueError) as merged_error:
        sim.events(devices=["d"], kinds=[kind], optional=True)
    assert str(merged_error.value) == str(group_error.value)


def test_whitespace_name_segment_rejected_before_lookup():
    sim = Binding(T, {}, unavailable=("body",))
    with pytest.raises(ValueError, match="invalid name"):
        sim.body("link/ ")


@pytest.mark.parametrize("optional", [False, True])
def test_unknown_device_on_unavailable_events(optional):
    for unavailable, error in [(("events",), UnknownName), (("device", "events"), InputNotAvailable)]:
        sim = Binding(T, {}, unavailable=unavailable)
        with pytest.raises(error, match="absent"):
            sim.events(devices=["absent"], kinds=["press"], optional=optional)
        with pytest.raises(error, match="absent"):
            sim.device("absent").events("press", optional=optional)
