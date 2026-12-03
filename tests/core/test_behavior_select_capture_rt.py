"""Tuple indexing, stacking arrays, single(), clip/maximum/minimum,
apply(missing=...), captured_at and last_when, on hand-worked values."""

from __future__ import annotations

import pytest

np = pytest.importorskip("numpy")

from retriever.flow.types import Behavior, TimedBuffer  # noqa: E402

MA = np.ma
T, F, M = True, False, None

# Irregular gaps: 1.0, 1.0, 1.5, 0.5, 3.0
S = [0.0, 1.0, 2.0, 3.5, 4.0, 7.0]


def series(values, times=S, initial=None):
    """A behavior holding `values` at `times` (schedule = times)."""
    return Behavior.hold(initial, TimedBuffer(list(zip(times, values))))


def const(v):
    return Behavior.constant(v)


def trace(b, times=S):
    return [b.at(t) for t in times]


# ---------------------------------------------------------------------------
# Tuple keys
# ---------------------------------------------------------------------------

POINTS = np.array([[1.0, 2.0, 3.0, 9.0], [4.0, 5.0, 6.0, 9.0]])


def test_tuple_key_of_slices_ints_and_ellipsis_is_numpy_indexing():
    b = const(POINTS)
    np.testing.assert_array_equal(b[:, 0:3].at(0.0), [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    np.testing.assert_array_equal(b[..., 2].at(0.0), [3.0, 6.0])
    assert b[1, 2].at(0.0) == 6.0 and type(b[1, 2].at(0.0)) is float
    np.testing.assert_array_equal(b[np.int64(0), :2].at(0.0), [1.0, 2.0])
    np.testing.assert_array_equal(b[..., ::2].at(0.0), [[1.0, 3.0], [4.0, 6.0]])


def test_tuple_key_keeps_masks_and_missing():
    m = MA.array(POINTS, mask=[[F, T, F, F], [F, F, F, F]])
    col1 = const(m)[:, 1].at(0.0)
    assert isinstance(col1, MA.MaskedArray)
    assert list(MA.getmaskarray(col1)) == [True, False]
    assert const(m)[0, 1].at(0.0) is None  # a masked element is missing
    assert const(None)[:, 0].at(0.0) is None
    # a list value becomes an array first
    assert const([[1, 2], [3, 4]])[:, 1].at(0.0).tolist() == [2, 4]


def test_mask_and_list_keys_are_unchanged():
    b = const(np.array([10.0, 20.0, 30.0]))
    np.testing.assert_array_equal(b[np.array([T, F, T])].at(0.0), [10.0, 30.0])
    np.testing.assert_array_equal(b[[0, 2]].at(0.0), [10.0, 30.0])
    assert b[MA.array([T, F, T], mask=[F, T, F])].at(0.0) is None
    assert b[1:].at(0.0).tolist() == [20.0, 30.0]


def test_tuple_key_keeps_the_schedule_and_records_the_key():
    x = series([POINTS] * 6)
    sel = x[:, 0]
    assert sel.schedule is x.schedule
    assert sel.expr.op == "getitem" and sel.expr.params["key"] == (slice(None), 0)


# ---------------------------------------------------------------------------
# stack with array items
# ---------------------------------------------------------------------------


def test_stack_equal_shape_arrays_on_a_new_first_axis():
    a = const(np.array([1.0, 2.0, 3.0]))
    b = const(np.array([4.0, 5.0, 6.0]))
    s = Behavior.stack([a, b]).at(0.0)
    assert type(s) is np.ndarray and s.shape == (2, 3)
    np.testing.assert_array_equal(s, [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    # reductions over the new item axis
    np.testing.assert_array_equal(Behavior.stack([a, b]).sum().at(0.0), [5.0, 7.0, 9.0])
    d = Behavior.stack({"p": a, "q": b})
    assert d.expr.params["names"] == ("p", "q")


def test_stack_missing_array_item_is_a_masked_row():
    a = const(np.array([1.0, 2.0]))
    s = Behavior.stack([a, const(None), a]).at(0.0)
    assert isinstance(s, MA.MaskedArray) and s.shape == (3, 2)
    assert MA.getmaskarray(s).tolist() == [[F, F], [T, T], [F, F]]
    assert s[0].tolist() == [1.0, 2.0]
    # a masked row makes a reduction over items missing in every column
    assert Behavior.stack([a, const(None)]).sum().at(0.0).mask.tolist() == [T, T]


def test_stack_keeps_masked_elements_inside_items():
    a = const(MA.array([1.0, 2.0], mask=[F, T]))
    b = const(np.array([3.0, 4.0]))
    s = Behavior.stack([a, b]).at(0.0)
    assert MA.getmaskarray(s).tolist() == [[F, T], [F, F]]
    s2 = Behavior.stack([a, const(None)]).at(0.0)
    assert MA.getmaskarray(s2).tolist() == [[F, T], [T, T]]
    # an all-unmasked masked array stacks to a plain array
    c = const(MA.array([5.0, 6.0], mask=[F, F]))
    assert type(Behavior.stack([c, b]).at(0.0)) is np.ndarray


def test_stack_unequal_shapes_raise_a_clear_error():
    s = Behavior.stack([const(np.zeros(2)), const(np.zeros(3))])
    with pytest.raises(ValueError, match="one shape"):
        s.at(0.0)
    with pytest.raises(ValueError, match="one shape"):
        Behavior.stack([const(1.0), const(np.zeros(2))]).at(0.0)


def test_stack_of_scalars_is_unchanged():
    s = Behavior.stack([const(True), const(None), const(False)]).at(0.0)
    assert MA.getmaskarray(s).tolist() == [F, T, F]
    assert Behavior.stack([const(1.0), const(2.0)]).at(0.0).tolist() == [1.0, 2.0]
    assert Behavior.stack([]).at(0.0).tolist() == []


# ---------------------------------------------------------------------------
# single()
# ---------------------------------------------------------------------------


def test_single_one_selected_item_or_missing():
    xs = const(np.array([10.0, 20.0, 30.0]))
    assert xs[xs > 25.0].single().at(0.0) == 30.0
    assert xs[xs > 15.0].single().at(0.0) is None  # two selected
    assert xs[xs > 99.0].single().at(0.0) is None  # none selected
    assert xs.single().at(0.0) is None
    assert const(5.0).single().at(0.0) is None  # a scalar has no item axis
    assert const(None).single().at(0.0) is None


def test_single_row_and_masked_element():
    rows = const(np.array([[1.0, 2.0]]))
    assert rows.single().at(0.0).tolist() == [1.0, 2.0]
    assert const(MA.array([7.0], mask=[T])).single().at(0.0) is None
    assert const([4]).single().at(0.0) == 4


def test_single_over_time():
    names = np.array([0, 1, 2])
    picked = series([np.array([F, F, F]), np.array([F, T, F]), np.array([T, T, F]), M,
                     np.array([F, F, T]), np.array([F, F, T])])
    one = const(names)[picked].single()
    assert trace(one) == [None, 1, None, None, 2, 2]
    assert one.schedule is picked.schedule


# ---------------------------------------------------------------------------
# clip, maximum, minimum
# ---------------------------------------------------------------------------


def test_clip_scalars_and_open_bounds():
    x = series([-2.0, 0.5, 3.0, M, 1.0, 9.0])
    assert trace(x.clip(0.0, 1.0)) == [0.0, 0.5, 1.0, None, 1.0, 1.0]
    assert trace(x.clip(lo=0.0)) == [0.0, 0.5, 3.0, None, 1.0, 9.0]
    assert trace(x.clip(hi=1.0)) == [-2.0, 0.5, 1.0, None, 1.0, 1.0]
    assert trace(x.clip()) == [-2.0, 0.5, 3.0, None, 1.0, 9.0]
    assert x.clip(0.0, 1.0).schedule is x.schedule
    assert type(const(5).clip(hi=3).at(0.0)) is int and const(5).clip(hi=3).at(0.0) == 3


def test_clip_arrays_masks_and_missing_bound():
    v = const(MA.array([-1.0, 0.5, 2.0], mask=[F, T, F]))
    r = v.clip(0.0, 1.0).at(0.0)
    assert MA.getmaskarray(r).tolist() == [F, T, F]
    assert r[0] == 0.0 and r[2] == 1.0
    assert const(np.array([1.0, 5.0])).clip(hi=const(None)).at(0.0) is None
    per = const(np.array([1.0, 5.0])).clip(hi=np.array([0.5, 9.0])).at(0.0)
    assert per.tolist() == [0.5, 5.0]


def test_maximum_minimum_follow_the_arithmetic_missing_rule():
    a = series([1.0, 4.0, M, 2.0, 0.0, 5.0])
    b = series([3.0, 2.0, 1.0, M, 0.0, -1.0]).on(a)
    assert trace(a.maximum(b)) == [3.0, 4.0, None, None, 0.0, 5.0]
    assert trace(a.minimum(b)) == [1.0, 2.0, None, None, 0.0, -1.0]
    assert trace(a.maximum(2.5)) == [2.5, 4.0, None, 2.5, 2.5, 5.0]
    assert a.maximum(b).expr.op == "maximum" and a.maximum(b).schedule is a.schedule
    m = const(MA.array([1.0, 5.0], mask=[F, T])).maximum(np.array([3.0, 3.0])).at(0.0)
    assert MA.getmaskarray(m).tolist() == [F, T] and m[0] == 3.0
    assert const(np.array([1.0, 5.0])).minimum(np.array([3.0, 3.0])).at(0.0).tolist() == [1.0, 3.0]


# ---------------------------------------------------------------------------
# apply(missing=...)
# ---------------------------------------------------------------------------


def test_apply_missing_none_is_the_default_rule():
    v = const(MA.array([1.0, 2.0, 3.0], mask=[F, T, F]))
    assert v.apply(lambda a: int(MA.count(a))).at(0.0) == 2
    # NaN is missing: fn gets the NaN element as a masked element.
    nan = const(np.array([1.0, np.nan]))
    assert nan.apply(lambda a: a.sum()).at(0.0) == 1.0
    assert nan.apply(lambda a: MA.count(a)).at(0.0) == 1
    s = v.apply(len)
    assert s.expr.params["missing"] == "none" and s.expr.params["pass_missing"] is False


def test_apply_missing_any_skips_partly_missing_operands():
    calls = []

    def total(a, b):
        calls.append(1)
        return float(np.sum(a)) + b

    good = const(np.array([1.0, 2.0]))
    masked = const(MA.array([1.0, 2.0], mask=[F, T]))
    nan = const(np.array([1.0, np.nan]))
    assert good.apply(total, 1.0, missing="any").at(0.0) == 4.0
    assert masked.apply(total, 1.0, missing="any").at(0.0) is None
    assert nan.apply(total, 1.0, missing="any").at(0.0) is None
    assert good.apply(total, float("nan"), missing="any").at(0.0) is None
    assert good.apply(total, None, missing="any").at(0.0) is None
    assert len(calls) == 1
    assert good.apply(total, 1.0, missing="any").expr.params["missing"] == "any"


def test_apply_missing_argument_is_checked():
    with pytest.raises(ValueError, match="none"):
        const(1.0).apply(abs, missing="some")
    with pytest.raises(ValueError, match="pass_missing"):
        const(1.0).apply(abs, pass_missing=True, missing="any")


# ---------------------------------------------------------------------------
# captured_at
# ---------------------------------------------------------------------------


def test_captured_at_first_scheduled_time_at_or_after_T():
    x = series([10.0, 11.0, 12.0, 13.0, 14.0, 15.0])
    c = x.captured_at(1.5)  # first scheduled time >= 1.5 is 2.0
    assert [c.at(t) for t in (-1.0, 0.0, 1.0, 1.9, 2.0, 3.0, 7.0, 9.0)] == [
        None, None, None, None, 12.0, 12.0, 12.0, 12.0]
    on_time = x.captured_at(2.0)  # 2.0 is on the schedule: taken at 2.0
    assert trace(on_time) == [None, None, 12.0, 12.0, 12.0, 12.0]
    # origin shifts the cutoff; eps lets an earlier sample count
    assert trace(x.captured_at(1.5, origin=2.0)) == [None, None, None, 13.0, 13.0, 13.0]
    assert trace(x.captured_at(2.1, eps=0.2)) == [None, None, 12.0, 12.0, 12.0, 12.0]
    assert trace(x.captured_at(2.1)) == [None, None, None, 13.0, 13.0, 13.0]
    # no scheduled time at or after the cutoff: missing throughout
    assert trace(x.captured_at(8.0)) == [None] * 6


def test_captured_at_differs_from_frozen_after():
    x = series([10.0, 11.0, 12.0, 13.0, 14.0, 15.0])
    assert x.frozen_after(1.5).at(5.0) == 11.0  # value at 1.5 itself
    assert x.captured_at(1.5).at(5.0) == 12.0  # first sample at or after 1.5


def test_captured_at_keeps_a_missing_value_and_needs_a_schedule():
    x = series([10.0, 11.0, M, 13.0, 14.0, 15.0])
    assert trace(x.captured_at(2.0)) == [None] * 6
    with pytest.raises(ValueError, match=r"\.on\("):
        (Behavior.time() * 2.0).captured_at(1.0)
    t_on = Behavior.time().on(S)
    assert t_on.captured_at(3.0).at(9.0) == 3.5
    c = x.captured_at(2.0, origin=1.0, eps=0.5)
    assert c.expr.op == "captured_at" and dict(c.expr.params) == {"T": 2.0, "origin": 1.0, "eps": 0.5}
    assert c.schedule is x.schedule


def test_captured_at_on_a_sampled_series():
    times = np.array([0.0, 0.5, 1.0, 1.5])
    x = Behavior.sampled(times, np.array([[0, 0], [1, 2], [3, 4], [5, 6]]))
    c = x.captured_at(0.7)
    assert c.at(0.9) is None
    assert c.at(1.0).tolist() == [3, 4] and c.at(1.5).tolist() == [3, 4]


# ---------------------------------------------------------------------------
# last_when
# ---------------------------------------------------------------------------


def test_last_when_samples_and_holds():
    x = series([10.0, 11.0, 12.0, 13.0, 14.0, 15.0])
    g = series([F, T, M, F, T, F]).on(x)
    h = x.last_when(g)
    # True at 1.0 (11.0) and 4.0 (14.0); missing at 2.0 does not sample
    assert trace(h) == [None, 11.0, 11.0, 11.0, 14.0, 14.0]
    assert h.at(-1.0) is None and h.at(1.5) == 11.0
    assert trace(x.last_when(g, initial=-1.0)) == [-1.0, 11.0, 11.0, 11.0, 14.0, 14.0]
    assert x.last_when(g, initial=-1.0).at(-5.0) == -1.0


def test_last_when_stores_a_missing_value_and_arrays():
    x = series([10.0, M, 12.0, 13.0, 14.0, 15.0])
    g = series([T, T, F, F, F, T]).on(x)
    assert trace(x.last_when(g)) == [10.0, None, None, None, None, 15.0]
    pos = series([np.array([0.0, 0.0]), np.array([1.0, 2.0]), np.array([3.0, 4.0])], times=[0.0, 1.0, 2.0])
    rel = series([F, T, F], times=[0.0, 1.0, 2.0]).on(pos)
    assert pos.last_when(rel).at(2.0).tolist() == [1.0, 2.0]


def test_last_when_schedule_rules():
    x = series([10.0, 11.0, 12.0, 13.0, 14.0, 15.0])
    other = series([T, F], times=[0.5, 2.5])
    with pytest.raises(ValueError, match="different sampling schedules"):
        x.last_when(other)
    with pytest.raises(ValueError, match=r"\.on\("):
        Behavior.time().last_when(Behavior.constant(True))
    # a gate with no schedule of its own uses this behavior's schedule
    assert trace(x.last_when(Behavior.time() > 3.0)) == [None, None, None, 13.0, 14.0, 15.0]
    with pytest.raises(TypeError, match="scalar"):
        x.last_when(Behavior.constant(np.array([T, F]))).at(1.0)
    g = series([T] * 6).on(x)
    h = x.last_when(g, initial=0.0)
    assert h.expr.op == "last_when" and h.expr.operands == (x, g)
    assert dict(h.expr.params) == {"initial": 0.0} and h.schedule is x.schedule


# ---------------------------------------------------------------------------
# Sample in order == sample late; growing buffers
# ---------------------------------------------------------------------------

GATE = [T, T, M, F, T, T]
VALS = [3.0, 1.0, M, 4.0, 2.0, 5.0]

MEMORY = {
    "captured_at": lambda g, x: x.captured_at(3.0),
    "captured_at_eps": lambda g, x: x.captured_at(4.2, eps=0.25),
    "last_when": lambda g, x: x.last_when(g, initial=-1.0),
}


def _sources(n=None):
    rows = list(zip(S, zip(GATE, VALS)))
    buf = TimedBuffer(rows if n is None else rows[:n])
    base = Behavior.hold((None, None), buf)
    return buf, rows, base[0], base[1]


QUERIES = sorted(S + [0.5, 1.5, 3.0, 3.75, 5.0, 8.0, -1.0])


@pytest.mark.parametrize("name", sorted(MEMORY))
def test_sample_in_order_equals_sample_late(name):
    _, _, g, x = _sources()
    in_order = MEMORY[name](g, x)
    seen = [in_order.at(q) for q in QUERIES]
    for q, expected in zip(QUERIES, seen):
        _, _, g2, x2 = _sources()
        assert MEMORY[name](g2, x2).at(q) == expected, (name, q)


@pytest.mark.parametrize("name", sorted(MEMORY))
def test_sampling_while_buffer_grows_equals_full_buffer(name):
    buf, rows, g, x = _sources(n=0)
    live = MEMORY[name](g, x)
    seen = []
    for row in rows:
        buf.append(row)
        seen.append(live.at(row[0]))
    _, _, g2, x2 = _sources()
    full = MEMORY[name](g2, x2)
    assert seen == [full.at(t) for t in S], name


def test_hand_worked_traces_of_the_shared_sources():
    _, _, g, x = _sources()
    assert trace(x.captured_at(1.5)) == [None] * 6  # 2.0 is missing
    assert trace(x.captured_at(3.0)) == [None, None, None, 4.0, 4.0, 4.0]
    assert trace(x.captured_at(4.2, eps=0.25)) == [None, None, None, None, 2.0, 2.0]
    assert trace(x.last_when(g, initial=-1.0)) == [3.0, 1.0, 1.0, 1.0, 2.0, 5.0]
