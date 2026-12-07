"""Tests for Stream unification, retriever.stream(...), EventStream operators,
Behavior.stack(shape=..., missing=...), and Behavior.captured_at(skip_missing=True)."""

from __future__ import annotations

import pytest

np = pytest.importorskip("numpy")

import retriever  # noqa: E402
import retriever.flow.types as flow_types  # noqa: E402
import retriever.rt as rt  # noqa: E402
from retriever import Behavior, EventStream, Stream, stream  # noqa: E402
from retriever.flow.types import StreamExpr, TimedBuffer  # noqa: E402

MA = np.ma


def test_stream_type_hierarchy_and_exports():
    assert issubclass(Behavior, Stream)
    assert issubclass(EventStream, Stream)
    assert issubclass(TimedBuffer, Stream)
    assert issubclass(TimedBuffer, list)

    assert retriever.Stream is Stream
    assert retriever.stream is stream
    assert rt.Stream is Stream
    assert flow_types.Stream is Stream
    assert flow_types.stream is stream
    assert flow_types.StreamExpr is StreamExpr
    assert {"Stream", "stream"} <= set(retriever.__all__)
    assert "Stream" in rt.__all__

    b = Behavior.constant(1.0)
    e = EventStream.single(1.0, "a")
    buf = TimedBuffer([(1.0, "a")])
    assert isinstance(b, Stream)
    assert isinstance(e, Stream)
    assert isinstance(buf, Stream)


def test_timed_buffer_mro_truthiness_iteration_and_list_equality():
    buf = TimedBuffer([(1.0, "a"), (2.0, "b")])
    empty = TimedBuffer([])

    assert TimedBuffer.__mro__[:4] == (TimedBuffer, list, EventStream, Stream)
    assert bool(buf) is True
    assert bool(empty) is False
    assert list(iter(buf)) == [(1.0, "a"), (2.0, "b")]
    assert buf == [(1.0, "a"), (2.0, "b")]
    assert buf != [(1.0, "a")]
    assert buf == TimedBuffer([(1.0, "a"), (2.0, "b")])
    with pytest.raises(TypeError):
        hash(buf)


def test_timed_buffer_keeps_plain_list_operators():
    a = TimedBuffer([(1.0, 1)])
    b = TimedBuffer([(2.0, 2)])

    # Concatenation both ways, sum with a [] start, repetition
    assert [] + a == [(1.0, 1)] and type([] + a) is list
    assert [(0.0, 0)] + a == [(0.0, 0), (1.0, 1)]
    assert a + [] == [(1.0, 1)] and type(a + []) is list
    assert a + b == [(1.0, 1), (2.0, 2)] and type(a + b) is list
    assert sum([a, b], []) == [(1.0, 1), (2.0, 2)]
    assert a * 2 == [(1.0, 1), (1.0, 1)]
    assert 2 * a == [(1.0, 1), (1.0, 1)]
    assert a * np.int64(2) == [(1.0, 1), (1.0, 1)]

    # List ordering, so sorting buffers works
    assert (a < b) is True and (b <= a) is False
    assert (b > a) is True and (a >= b) is False
    assert sorted([b, a]) == [a, b]
    assert (a < [(5.0, 0)]) is True

    # Operators with no list meaning still raise, as for a plain list
    for fn in (lambda: a + 1, lambda: 1 + a, lambda: a - 1, lambda: 1 - a, lambda: a / 2, lambda: a & True):
        with pytest.raises(TypeError):
            fn()

    # In-place concatenation keeps the buffer
    c = TimedBuffer([(1.0, 1)])
    c += [(3.0, 3)]
    assert type(c) is TimedBuffer and c == [(1.0, 1), (3.0, 3)]

    # numpy sees a plain sequence again: conversion and ufuncs
    assert not hasattr(TimedBuffer, "__array_ufunc__")
    np.testing.assert_array_equal(np.asarray(a), [[1.0, 1.0]])
    np.testing.assert_array_equal(np.add(a, 1), [[2.0, 2.0]])
    np.testing.assert_array_equal(np.array([[0.0, 1.0]]) + a, [[1.0, 2.0]])
    np.testing.assert_array_equal(a + np.array([[0.0, 1.0]]), [[1.0, 2.0]])
    assert np.sum(a) == 2.0
    np.testing.assert_array_equal(np.add.reduce(a), [1.0, 1.0])

    # Lazy streams keep the Stream operators and numpy deferral
    e = EventStream.single(1.0, 1)
    assert Stream.__array_ufunc__ is None and EventStream.__array_ufunc__ is None
    assert (np.float64(2.0) * e).events() == [(1.0, 2.0)]
    assert (e + 1).events() == [(1.0, 2)]
    assert (1 + e).events() == [(1.0, 2)]
    assert (a + Behavior.constant(1)).events() == [(1.0, 2)]
    assert (Behavior.constant(1) + a).events() == [(1.0, 2)]


def test_timed_buffer_unary_operators_raise_like_a_list():
    buf = TimedBuffer([(0.0, 1.0), (1.0, -2.0)])
    for fn in (lambda: -buf, lambda: abs(buf), lambda: ~buf):
        with pytest.raises(TypeError, match=r"\.map\("):
            fn()
    for fn in (lambda: -[(0.0, 1.0)], lambda: abs([(0.0, 1.0)]), lambda: ~[(0.0, 1.0)]):
        with pytest.raises(TypeError):
            fn()
    # The suggested per-event spelling works and returns a buffer.
    assert buf.map(lambda v: -v) == [(0.0, -1.0), (1.0, 2.0)]
    assert buf.map(abs) == [(0.0, 1.0), (1.0, 2.0)]
    assert type(buf.map(abs)) is TimedBuffer

    # A TimedBuffer subclass raises too.
    class Tagged(TimedBuffer):
        pass

    with pytest.raises(TypeError, match="Tagged"):
        -Tagged([(0.0, 1.0)])

    # Lazy EventStreams and Behaviors keep their per-event / pointwise unary operators.
    e = EventStream(lambda: TimedBuffer([(0.0, 1.0), (1.0, -2.0)]))
    assert (-e).events() == [(0.0, -1.0), (1.0, 2.0)]
    assert abs(e).events() == [(0.0, 1.0), (1.0, 2.0)]
    flags = EventStream(lambda: TimedBuffer([(0.0, True), (1.0, None)]))
    assert (~flags).events() == [(0.0, False), (1.0, None)]
    b = Behavior.constant(-3.0)
    assert (-b).at(0.0) == 3.0
    assert abs(b).at(0.0) == 3.0
    assert (~Behavior.constant(True)).at(0.0) is False


def test_event_stream_refuses_truth_value_but_timed_buffer_keeps_list_truthiness():
    b = Behavior.constant(1.0)
    buf = TimedBuffer([(0.0, 2.0), (1.0, 3.0)])
    lazy = EventStream(lambda: TimedBuffer([(0.0, 2.0)]))

    # Behavior compared with a buffer or a lazy stream gives a lazy EventStream
    # with one result per event; it has no single truth value.
    results = [
        b == buf, buf == b, b != buf, b < buf, b <= buf, b > buf, b >= buf,
        buf < b, buf > b, b == lazy, lazy == b, b != lazy, lazy.eq(b), lazy < b,
    ]
    for r in results:
        assert isinstance(r, EventStream) and not isinstance(r, list)
        with pytest.raises(TypeError, match="no single truth value"):
            bool(r)
    with pytest.raises(TypeError, match="no single truth value"):
        if b == buf:
            pass
    with pytest.raises(TypeError):
        not (b == lazy)
    assert (b == buf).events() == [(0.0, False), (1.0, False)]

    # Plain lazy streams too, including empty ones.
    for s in (lazy, EventStream.empty(), EventStream.single(0.0, True), buf.hold(0.0).rising()):
        with pytest.raises(TypeError):
            bool(s)
    # Their events are a TimedBuffer, which can be tested.
    assert bool(lazy.events()) is True
    assert bool(EventStream.empty().events()) is False

    # A TimedBuffer (and a subclass) keeps list truthiness.
    class Tagged(TimedBuffer):
        pass

    assert bool(buf) is True
    assert bool(TimedBuffer()) is False
    assert bool(Tagged([(0.0, 1)])) is True and bool(Tagged()) is False
    assert (buf.map(lambda v: v) or "empty") == buf
    assert (TimedBuffer() or "empty") == "empty"
    assert not TimedBuffer([])
    # Equality between buffers stays a plain list comparison (a bool).
    assert (buf == TimedBuffer(buf)) is True
    assert (buf == [(0.0, 2.0)]) is False


def test_stream_factory_routing_and_disambiguation():
    b = Behavior.time()
    assert stream(b) is b

    ev = EventStream.single(1.0, 10)
    assert stream(ev) is ev

    buf = TimedBuffer([(1.0, 10), (2.0, 20)])
    assert stream(buf) is buf
    held = stream(buf, kind="behavior", initial=0)
    assert isinstance(held, Behavior)
    assert held.at(0.5) == 0
    assert held.at(1.5) == 10

    fn_b = stream(lambda t: t + 1.0)
    assert isinstance(fn_b, Behavior)
    assert fn_b.at(2.0) == 3.0

    const_s = stream(42)
    assert isinstance(const_s, Behavior)
    assert const_s.at(99.0) == 42

    arr_2d = np.array([[0.0, 1.0], [2.0, 3.0]])
    arr_b = stream(arr_2d)
    assert isinstance(arr_b, Behavior)
    assert arr_b.at(0.0) is arr_2d

    sampled_b = stream([10, 20], times=[0.0, 1.0], initial=-1)
    assert isinstance(sampled_b, Behavior)
    assert sampled_b.at(-0.5) == -1
    assert sampled_b.at(0.5) == 10

    sampled_ev = stream([10, 20], times=[0.0, 1.0], kind="events")
    assert isinstance(sampled_ev, EventStream)
    assert not isinstance(sampled_ev, Behavior)
    assert sampled_ev.events() == [(0.0, 10), (1.0, 20)]

    pairs_ev = stream([(0.0, "x"), (1.5, "y")], kind="events")
    assert isinstance(pairs_ev, EventStream)
    assert pairs_ev.events() == [(0.0, "x"), (1.5, "y")]

    # Auto mode never guesses events: a list of 2-tuples is a constant
    waypoints = [(0.0, 1.0), (2.0, 3.0)]
    for const_pairs in (stream(waypoints), stream(waypoints, kind="behavior")):
        assert isinstance(const_pairs, Behavior)
        assert const_pairs.at(0.0) == waypoints
    unsorted_pairs = [(2.0, "b"), (1.0, "a")]
    assert stream(unsorted_pairs).at(0.0) == unsorted_pairs

    empty_default = stream([])
    assert isinstance(empty_default, Behavior)
    assert empty_default.at(0.0) == []

    empty_ev = stream([], kind="events")
    assert isinstance(empty_ev, EventStream)
    assert empty_ev.events() == []

    # Unsorted pairs are rejected when events are requested explicitly
    with pytest.raises(ValueError, match="sorted"):
        stream([(2.0, "b"), (1.0, "a")], kind="events")

    with pytest.raises(ValueError, match="kind"):
        stream(1, kind="invalid")  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="kind='behavior'"):
        stream(buf, initial=0)

    with pytest.raises(TypeError, match="initial="):
        stream([1, 2], times=[0.0, 1.0], kind="events", initial=0)

    # kind="behavior" always returns a Behavior
    assert isinstance(stream(buf, kind="behavior"), Behavior)
    assert isinstance(stream([(0.0, 1.0), (2.0, 3.0)], kind="behavior"), Behavior)


def test_event_stream_plus_behavior_snapshot_on_dom():
    e = stream([(1.0, 10), (2.0, 20), (4.0, 40)], kind="events")
    b = stream([1, 2, 3], times=[0.5, 2.0, 3.5], initial=0)

    add_eb = e + b
    sub_be = b - e
    mul_eb = e * 2
    div_be = 100 / e
    lt_eb = e < (b * 10)
    neg_e = -e
    abs_neg = abs(neg_e)

    for res in (add_eb, sub_be, mul_eb, div_be, lt_eb, neg_e, abs_neg):
        assert isinstance(res, EventStream)
        assert isinstance(res, Stream)

    assert add_eb.events() == [(1.0, 11), (2.0, 22), (4.0, 43)]
    assert sub_be.events() == [(1.0, -9), (2.0, -18), (4.0, -37)]
    assert mul_eb.events() == [(1.0, 20), (2.0, 40), (4.0, 80)]
    assert div_be.events() == [(1.0, 10.0), (2.0, 5.0), (4.0, 2.5)]
    assert lt_eb.events() == [(1.0, False), (2.0, False), (4.0, False)]
    assert neg_e.events() == [(1.0, -10), (2.0, -20), (4.0, -40)]
    assert abs_neg.events() == [(1.0, 10), (2.0, 20), (4.0, 40)]

    # Reflected Behavior (+) TimedBuffer routes cleanly through snapshot too
    buf = TimedBuffer([(1.0, 10), (3.0, 30)])
    assert (b + buf).events() == [(1.0, 11), (3.0, 32)]
    assert (buf + b).events() == [(1.0, 11), (3.0, 32)]

    # Three-valued boolean logic on EventStream & Behavior
    e_bool = stream([(0.0, False), (1.0, True), (2.0, True)], kind="events")
    b_bool = stream([True, False], times=[1.0, 2.0], initial=None)
    assert (e_bool & b_bool).events() == [(0.0, False), (1.0, True), (2.0, False)]
    assert (b_bool | e_bool).events() == [(0.0, None), (1.0, True), (2.0, True)]
    assert (~e_bool).events() == [(0.0, True), (1.0, False), (2.0, False)]

    # .eq() / .ne() preserve TimedBuffer list equality while supporting pointwise comparison
    assert e.eq(b * 10).events() == [(1.0, True), (2.0, True), (4.0, False)]
    assert buf.ne(20).events() == [(1.0, True), (3.0, True)]


def test_event_stream_plus_event_stream_raises_type_error():
    e1 = stream([(1.0, 10), (2.0, 20), (4.0, 40)], kind="events")
    e2 = stream([(1.0, 1), (3.0, 3), (4.0, 4)], kind="events")
    buf2 = TimedBuffer([(1.0, 1), (3.0, 3)])

    for fn in (
        lambda: e1 + e2,
        lambda: e1 - e2,
        lambda: e1 * e2,
        lambda: e1 / e2,
        lambda: e1 < e2,
        lambda: e1 & e2,
        lambda: e1 | e2,
        lambda: e1 + buf2,
        lambda: buf2 + e1,
    ):
        with pytest.raises(TypeError, match=r"\.hold\(.*\.combine_latest\("):
            fn()

    # Explicit extension works as instructed
    assert (e1.hold(0) + e2).events() == [(1.0, 11), (3.0, 23), (4.0, 44)]
    assert (e1.hold(0) + e2.hold(0)).at(3.0) == 23
    assert e1.combine_latest(e2).map(lambda p: p[0] + p[1]).events() == [
        (1.0, 11),
        (2.0, 21),
        (3.0, 23),
        (4.0, 43),
        (4.0, 44),
    ]

    # combine_latest keeps its original rule: a None value means "no value",
    # so no pair is emitted while either side's latest value is None.
    en1 = stream([(1.0, None), (2.0, 5)], kind="events")
    en2 = stream([(1.0, 1)], kind="events")
    assert en1.combine_latest(en2).events() == [(2.0, (5, 1))]
    en3 = stream([(1.0, 1), (2.0, None), (3.0, 3)], kind="events")
    en4 = stream([(0.5, "a")], kind="events")
    assert en3.combine_latest(en4).events() == [(1.0, (1, "a")), (3.0, (3, "a"))]


def test_behavior_stack_shape_and_missing_any():
    # All missing without shape collapses to 1-D (existing default)
    collapsed = Behavior.stack([Behavior.constant(None), Behavior.constant(None)]).at(0.0)
    assert isinstance(collapsed, MA.MaskedArray)
    assert collapsed.shape == (2,)
    assert MA.getmaskarray(collapsed).tolist() == [True, True]

    # All missing WITH shape keeps (len(items),) + tuple(shape)
    shaped = Behavior.stack(
        [Behavior.constant(None), Behavior.constant(None), Behavior.constant(None)],
        shape=(7,),
    ).at(0.0)
    assert isinstance(shaped, MA.MaskedArray)
    assert shaped.shape == (3, 7)
    assert MA.getmaskarray(shaped).all()
    # Downstream 2-D slicing no longer crashes
    sub = Behavior.stack([Behavior.constant(None), Behavior.constant(None)], shape=(7,))[:, 0:3]
    assert sub.at(0.0).shape == (2, 3)

    # Dict input with shape=(2, 3) and int shape=4
    d_shaped = Behavior.stack({"a": Behavior.constant(None), "b": Behavior.constant(None)}, shape=(2, 3))
    assert d_shaped.at(0.0).shape == (2, 2, 3)
    i_shaped = Behavior.stack([Behavior.constant(None)], shape=4)
    assert i_shaped.at(0.0).shape == (1, 4)

    # numpy integer shapes are accepted (scalar, tuple elements, array)
    none2 = [Behavior.constant(None), Behavior.constant(None)]
    assert Behavior.stack(none2, shape=np.int64(3)).at(0.0).shape == (2, 3)
    assert Behavior.stack(none2, shape=(np.int32(2), np.int64(3))).at(0.0).shape == (2, 2, 3)
    assert Behavior.stack(none2, shape=np.array([4])).at(0.0).shape == (2, 4)
    assert Behavior.stack(none2, shape=np.array([3, 1])[0]).at(0.0).shape == (2, 3)
    assert Behavior.stack(none2, shape=np.int64(3)).expr.params["shape"] == (3,)
    for bad in (True, np.bool_(True), (2, True), 2.0, "ab"):
        with pytest.raises(TypeError, match="shape"):
            Behavior.stack(none2, shape=bad)

    # Empty items with shape
    assert Behavior.stack([], shape=(7,)).at(0.0).shape == (0, 7)

    # Present items with wrong shape raise ValueError
    with pytest.raises(ValueError, match="shape"):
        Behavior.stack([Behavior.constant(np.zeros(3))], shape=(7,)).at(0.0)

    # missing="any" returns None if any item is None, masked, or contains NaN
    good1 = Behavior.constant(np.array([1.0, 2.0]))
    good2 = Behavior.constant(np.array([3.0, 4.0]))
    masked = Behavior.constant(MA.array([1.0, 2.0], mask=[False, True]))
    with_nan = Behavior.constant(np.array([1.0, float("nan")]))

    ok = Behavior.stack([good1, good2], missing="any").at(0.0)
    assert type(ok) is np.ndarray
    np.testing.assert_array_equal(ok, [[1.0, 2.0], [3.0, 4.0]])

    assert Behavior.stack([good1, Behavior.constant(None)], missing="any").at(0.0) is None
    assert Behavior.stack([good1, masked], missing="any").at(0.0) is None
    assert Behavior.stack([good1, with_nan], missing="any").at(0.0) is None
    assert Behavior.stack([Behavior.constant(None), Behavior.constant(None)], shape=(2,), missing="any").at(0.0) is None

    with pytest.raises(ValueError, match="none"):
        Behavior.stack([good1], missing="some")


def test_behavior_captured_at_skip_missing():
    times = [0.0, 1.0, 2.0, 3.0, 4.0]
    vals = [10.0, None, None, 30.0, 40.0]
    b = Behavior.sampled(times, vals)

    # Default skip_missing=False locks onto None at t=1.0
    c_default = b.captured_at(1.0)
    assert [c_default.at(t) for t in times] == [None, None, None, None, None]
    assert dict(c_default.expr.params) == {"T": 1.0, "origin": 0.0, "eps": 0.0}

    # skip_missing=True waits causally until the first non-missing scheduled sample >= cutoff
    c_skip = b.captured_at(1.0, skip_missing=True)
    assert c_skip.expr.params["skip_missing"] is True
    assert [c_skip.at(t) for t in (-1.0, 0.0, 1.0, 2.0, 2.5, 3.0, 4.0, 10.0)] == [
        None,
        None,
        None,
        None,
        None,
        30.0,
        30.0,
        30.0,
    ]

    # Wholly masked stack row is also skipped when skip_missing=True
    t_stack = [0.0, 1.0, 2.0]
    stacked = Behavior.stack(
        [
            Behavior.sampled(t_stack, [None, None, np.array([5.0, 6.0])]),
            Behavior.sampled(t_stack, [None, None, np.array([7.0, 8.0])]),
        ],
        shape=(2,),
    )
    cap_stack = stacked.captured_at(0.0, skip_missing=True)
    assert cap_stack.at(0.0) is None
    assert cap_stack.at(1.0) is None
    np.testing.assert_array_equal(cap_stack.at(2.0), [[5.0, 6.0], [7.0, 8.0]])
    np.testing.assert_array_equal(cap_stack.at(5.0), [[5.0, 6.0], [7.0, 8.0]])

    # Partially masked array is NOT wholly missing, so it is captured
    part_masked = Behavior.sampled(
        [0.0, 1.0],
        [MA.array([1.0, 2.0], mask=[True, True]), MA.array([3.0, 4.0], mask=[True, False])],
    )
    cap_part = part_masked.captured_at(0.0, skip_missing=True)
    assert cap_part.at(0.5) is None
    res = cap_part.at(1.0)
    assert isinstance(res, MA.MaskedArray)
    assert MA.getmaskarray(res).tolist() == [True, False]
    assert res[1] == 4.0

    # NaN counts as missing, as in is_missing(): a NaN scalar or an all-NaN
    # (or NaN-and-masked) array is skipped; a partly NaN array is captured.
    nan = float("nan")
    b_nan = Behavior.sampled([0.0, 1.0, 2.0, 3.0], [nan, np.float64(nan), 5.0, 6.0])
    assert b_nan.captured_at(0.0, skip_missing=True).at(1.5) is None
    assert b_nan.captured_at(0.0, skip_missing=True).at(2.0) == 5.0
    assert b_nan.captured_at(0.0, skip_missing=True).at(9.0) == 5.0
    assert np.isnan(b_nan.captured_at(0.0).at(0.0))  # default still locks on
    arr_nan = Behavior.sampled(
        [0.0, 1.0, 2.0, 3.0],
        [
            np.array([nan, nan]),
            MA.array([nan, 1.0], mask=[False, True]),
            np.array([nan, 2.0]),
            np.array([3.0, 4.0]),
        ],
    )
    got = arr_nan.captured_at(0.0, skip_missing=True)
    assert got.at(1.0) is None
    part = got.at(2.0)
    assert np.isnan(part[0]) and part[1] == 2.0
    # An empty array is a present value, not missing
    empty = Behavior.sampled([0.0], [np.zeros(0)]).captured_at(0.0, skip_missing=True)
    assert empty.at(0.0).shape == (0,)

    # Growing buffer consistency with skip_missing=True
    buf = TimedBuffer([])
    live = Behavior.hold(None, buf).captured_at(1.0, skip_missing=True)
    assert live.at(1.0) is None
    buf.append((0.0, 10.0))
    buf.append((1.0, None))
    assert live.at(1.0) is None
    buf.append((2.0, 25.0))
    assert live.at(2.0) == 25.0
    buf.append((3.0, 99.0))
    assert live.at(3.0) == 25.0
