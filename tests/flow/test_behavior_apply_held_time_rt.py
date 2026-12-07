"""Behavior.apply (a pointwise function that records its operands) and
Behavior.held_time (seconds in the current True run), on hand-worked values."""

from __future__ import annotations

import math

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


def trace(b, times=S):
    return [b.at(t) for t in times]


# ---------------------------------------------------------------------------
# apply
# ---------------------------------------------------------------------------


def test_apply_one_operand_values_and_missing():
    x = series([0.0, 90.0, M, 180.0, 45.0, 30.0])
    r = x.apply(math.radians)
    assert trace(r) == [0.0, math.pi / 2, None, math.pi, math.pi / 4, math.radians(30.0)]
    assert r.at(-1.0) is None  # before the first event: missing in, missing out


def test_apply_several_operands_and_plain_values():
    a = series([3.0, 6.0, 1.0, 0.0, 5.0, 8.0])
    b = series([4.0, 8.0, M, 2.0, 12.0, 15.0]).on(a)
    hyp = a.apply(math.hypot, b)
    assert trace(hyp) == [5.0, 10.0, None, 2.0, 13.0, 17.0]
    scaled = a.apply(lambda v, k, off: v * k + off, 2.0, 1.0)
    assert trace(scaled) == [7.0, 13.0, 3.0, 1.0, 11.0, 17.0]


def test_apply_pass_missing_lets_fn_decide():
    x = series([1.0, M, 3.0, M, 5.0, 6.0])
    filled = x.apply(lambda v: -1.0 if v is None else v, pass_missing=True)
    assert trace(filled) == [1.0, -1.0, 3.0, -1.0, 5.0, 6.0]
    assert filled.at(-1.0) == -1.0
    assert filled.expr.params["pass_missing"] is True


def test_apply_arrays_partly_masked_are_passed_and_numpy_scalars_become_python():
    x = Behavior.constant(MA.array([1.0, 2.0, 3.0], mask=[False, True, False]))
    seen = []

    def count(v):
        seen.append(v)
        return np.int64(MA.count(v))

    n = x.apply(count).at(0.0)
    assert n == 2 and type(n) is int
    assert isinstance(seen[0], MA.MaskedArray)
    rounded = Behavior.constant(np.float64(4.9500000001)).apply(lambda g: np.round(g, 3))
    assert rounded.at(0.0) == 4.95 and type(rounded.at(0.0)) is float


def test_apply_expr_records_fn_and_operands():
    a = series([1.0] * 6)
    b = series([2.0] * 6).on(a)

    def add(p, q, r):
        return p + q + r

    s = a.apply(add, b, 3.0)
    assert s.expr.op == "apply"
    assert s.expr.operands[0] is a and s.expr.operands[1] is b
    assert s.expr.operands[2].expr.op == "constant" and s.expr.operands[2].at(0.0) == 3.0
    assert s.expr.params["fn"] is add and s.expr.params["pass_missing"] is False
    assert s.at(0.0) == 6.0


def test_apply_schedule_rule_is_the_pointwise_rule():
    a = series([1.0] * 6)
    same = series([2.0] * 6).on(a)
    other = series([2.0, 3.0], times=[0.5, 2.5])
    assert a.apply(abs).schedule is a.schedule
    assert a.apply(max, same).schedule is a.schedule
    assert a.apply(max, 9.0).schedule is a.schedule  # constants are ignored
    assert a.apply(max, other).schedule is None  # different schedules: none
    assert Behavior.constant(1.0).apply(abs).schedule is None
    # memory works on an applied value
    assert trace((a.apply(max, same) > 1.5).held_for(1.0)) == [F, T, T, T, T, T]


def test_map_and_lift2_are_unchanged():
    a = series([1.0] * 6)
    assert a.map(abs).expr is None
    assert Behavior.lift2(max, a, a).expr is None


# ---------------------------------------------------------------------------
# held_time
# ---------------------------------------------------------------------------


def test_held_time_trace_missing_and_false_end_the_run():
    g = series([T, T, M, T, T, F])
    h = g.held_time()
    assert h.at(-1.0) is None
    # 0.0: first True tick gives 0; 2.0 missing ends the run; run restarts at 3.5
    assert trace(h) == [0.0, 1.0, 0.0, 0.0, 0.5, 0.0]
    assert h.at(1.5) == 1.0  # between scheduled times: the last scheduled value
    assert h.at(5.0) == 0.5


def test_held_time_on_a_constant_gate_over_a_schedule():
    c = Behavior.constant(True).on([0.0, 0.5, 1.0, 1.5, 3.0])
    assert [c.held_time().at(t) for t in (-1.0, 0.0, 0.5, 1.0, 1.5, 3.0)] == [None, 0.0, 0.5, 1.0, 1.5, 3.0]


def test_held_time_elementwise():
    g = series([np.array([T, T]), np.array([T, F]), MA.array([T, T], mask=[False, True]), np.array([T, T])],
               times=[0.0, 1.0, 2.0, 3.0])
    h = g.held_time()
    assert [list(x) for x in trace(h, [0.0, 1.0, 2.0, 3.0])] == [[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0]]


def test_held_for_is_held_time_at_least_d_minus_eps_where_true():
    g = series([T, T, M, T, T, T])
    h = trace(g.held_time())
    for d, eps in ((1.0, 0.0), (1.0, 0.5), (0.5, 0.0), (3.5, 0.0), (0.0, 0.0), (0.2, 0.5)):
        expected = [v is True and held >= d - eps for v, held in zip(trace(g), h)]
        assert trace(g.held_for(d, eps=eps)) == expected, (d, eps)


def test_held_time_requires_a_schedule_and_records_its_operand():
    b = Behavior.time() > 1.0
    with pytest.raises(ValueError, match=r"\.on\("):
        b.held_time()
    g = series([T] * 6)
    h = g.held_time()
    assert h.expr.op == "held_time" and h.expr.operands == (g,) and dict(h.expr.params) == {}
    assert h.schedule is g.schedule


def _gate(n=None):
    rows = list(zip(S, [T, T, M, F, T, T]))
    buf = TimedBuffer(rows if n is None else rows[:n])
    return buf, rows, Behavior.hold(None, buf)


QUERIES = sorted(S + [0.5, 1.5, 3.0, 3.75, 5.0, 8.0, -1.0])


@pytest.mark.parametrize("make", [lambda g: g.held_time(), lambda g: g.apply(lambda v: not v)],
                         ids=["held_time", "apply"])
def test_in_order_equals_late_and_growing_buffer(make):
    _, _, g = _gate()
    in_order = make(g)
    seen = [in_order.at(q) for q in QUERIES]
    for q, expected in zip(QUERIES, seen):
        _, _, g2 = _gate()
        assert make(g2).at(q) == expected, q
    buf, rows, g3 = _gate(n=0)
    live = make(g3)
    grown = []
    for row in rows:
        buf.append(row)
        grown.append(live.at(row[0]))
    assert grown == [in_order.at(t) for t in S]
