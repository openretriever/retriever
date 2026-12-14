"""Behavior memory: the time-aware folds (EventStream.fold_timed, Behavior.scan)
and the memory methods built on them, on hand-written schedules."""

from __future__ import annotations

import pytest

np = pytest.importorskip("numpy")

from retriever.flow.types import Behavior, EventStream, TimedBuffer  # noqa: E402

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
# fold_timed and scan
# ---------------------------------------------------------------------------


def test_fold_timed_keeps_logged_order_for_equal_timestamps():
    s = TimedBuffer([(1.0, "a"), (1.0, "b"), (2.0, "c")])
    b = s.fold_timed((), lambda acc, ts, v: acc + ((ts, v),))
    assert b.at(0.5) == ()
    assert b.at(1.0) == ((1.0, "a"), (1.0, "b"))
    assert b.at(1.5) == ((1.0, "a"), (1.0, "b"))
    assert b.at(9.0) == ((1.0, "a"), (1.0, "b"), (2.0, "c"))
    assert list(b.schedule()) == [1.0, 1.0, 2.0]
    assert b.expr.op == "fold_timed"


def test_folds_on_lazy_stream():
    s = EventStream(lambda: TimedBuffer([(1.0, 2.0), (3.0, 5.0)]))
    total_time_weighted = s.fold_timed(0.0, lambda acc, ts, v: acc + ts * v)
    assert total_time_weighted.at(0.0) == 0.0
    assert total_time_weighted.at(1.0) == 2.0
    assert total_time_weighted.at(3.0) == 17.0
    count = s.fold(0, lambda acc, _: acc + 1)
    assert [count.at(t) for t in (0.0, 1.0, 3.0)] == [0, 1, 2]
    assert list(count.schedule()) == [1.0, 3.0]


def test_fold_timed_passes_timestamp_to_variadic_max():
    s = TimedBuffer([(2.0, -1), (4.0, 3), (5.0, 6), (8.0, 1)])
    assert trace(s.fold_timed(0, max), [0.0, 2.0, 4.0, 5.0, 8.0]) == [0, 2.0, 4.0, 6, 8.0]


@pytest.mark.parametrize("timed", [False, True], ids=["fold", "fold_timed"])
def test_event_folds_reject_decreasing_timestamps(timed):
    s = TimedBuffer([(2.0, "a"), (1.0, "b")])
    b = s.fold_timed(0, lambda acc, ts, v: acc + 1) if timed else s.fold(0, lambda acc, v: acc + 1)
    with pytest.raises(ValueError, match="non-decreasing"):
        b.at(5.0)


def test_fold_calls_reducer_once_per_event_when_sampling_forward():
    calls = []
    log = TimedBuffer([(1.0, "a"), (1.0, "b")])

    def append(acc, value):
        calls.append(value)
        return acc + value

    folded = log.fold("", append)
    assert trace(folded, [0.0, 1.0, 2.0]) == ["", "ab", "ab"]
    log.append((3.0, "c"))
    assert trace(folded, [3.0, 4.0]) == ["abc", "abc"]
    assert calls == ["a", "b", "c"]
    assert folded.expr.op == "fold"


def test_scan_passes_time_dt_and_value():
    x = series([10, 20, 30, 40, 50, 60])
    s = x.scan((), lambda acc, t, dt, v: acc + ((t, dt, v),))
    assert s.at(-1.0) == ()
    assert s.at(7.0) == (
        (0.0, 0.0, 10),
        (1.0, 1.0, 20),
        (2.0, 1.0, 30),
        (3.5, 1.5, 40),
        (4.0, 0.5, 50),
        (7.0, 3.0, 60),
    )
    assert len(s.at(3.9)) == 4
    assert s.schedule is x.schedule


def test_scan_samples_equal_scheduled_times_once():
    x = Behavior.hold(0, TimedBuffer([(1.0, 1), (1.0, 2), (2.0, 3)]))
    s = x.scan((), lambda acc, t, dt, v: acc + ((t, dt, v),))
    assert s.at(5.0) == ((1.0, 0.0, 2), (2.0, 1.0, 3))


def test_memory_without_schedule_raises_and_names_on():
    b = Behavior.time() > 1.0
    for make in (
        lambda: b.scan(0, lambda a, t, dt, v: a),
        lambda: b.prev(),
        lambda: b.running_max(),
        lambda: b.running_min(),
        lambda: b.latch(),
        lambda: b.accumulated_when(),
        lambda: b.held_for(1.0),
        lambda: b.rising(),
    ):
        with pytest.raises(ValueError, match=r"\.on\("):
            make()
    # frozen_after needs no schedule
    assert b.frozen_after(2.0).at(5.0) is True


def test_mixed_schedules_raise_then_work_after_on():
    s1 = TimedBuffer([(0.0, T), (1.0, T), (2.0, T), (3.0, T)])
    s2 = TimedBuffer([(0.5, T), (2.5, T)])
    x = Behavior.hold(None, s1)
    y = Behavior.hold(None, s2)
    g = x & y
    assert g.schedule is None
    with pytest.raises(ValueError, match=r"\.on\("):
        g.held_for(1.0)
    # at 0.0, y is still missing (before its first event): missing breaks the dwell
    assert trace(g.on(s1).held_for(1.0), [0.0, 1.0, 2.0, 3.0]) == [F, F, T, T]
    assert trace(g.on(x).held_for(1.0), [0.0, 1.0, 2.0, 3.0]) == [F, F, T, T]
    assert trace(g.on(s2).held_for(1.0), [0.5, 2.5]) == [F, T]


def test_reset_on_a_different_schedule_raises():
    g = series([T] * 6)
    r = Behavior.hold(F, TimedBuffer([(0.5, F)]))
    with pytest.raises(ValueError, match="different sampling schedules"):
        g.latch(reset=r)
    assert trace(g.latch(reset=r.on(g))) == [T] * 6


# ---------------------------------------------------------------------------
# Memory methods: hand-worked traces on S = [0, 1, 2, 3.5, 4, 7]
# ---------------------------------------------------------------------------


def test_prev_trace():
    x = series([10, 20, M, 40, 50, 60])
    p = x.prev(initial="init")
    assert p.at(-1.0) == "init"
    assert trace(p) == ["init", 10, 20, None, 40, 50]
    assert p.at(1.5) == 10
    assert trace(x.prev()) == [None, 10, 20, None, 40, 50]


def test_frozen_after_takes_exact_value_off_schedule():
    t_on = Behavior.time().on([0.0, 1.0, 2.0, 3.0])
    f = t_on.frozen_after(1.5)
    assert [f.at(t) for t in (0.0, 1.0, 2.0, 3.0, 100.0)] == [0.0, 1.0, 1.5, 1.5, 1.5]
    assert f.schedule is t_on.schedule
    g = t_on.frozen_after(1.0, origin=2.0)
    assert [g.at(t) for t in (2.5, 3.0, 5.0)] == [2.5, 3.0, 3.0]
    x = series([0.0, 10.0, 20.0, 30.0], times=[0.0, 1.0, 2.0, 3.0])
    fx = x.frozen_after(1.5)
    assert [fx.at(t) for t in (0.5, 1.0, 2.0, 3.0)] == [0.0, 10.0, 10.0, 10.0]
    assert fx.expr.params["T"] == 1.5 and fx.expr.params["origin"] == 0.0


def test_running_max_and_min_ignore_missing():
    x = series([30, 10, M, 20, 5, 40])
    assert x.running_max().at(-1.0) is None
    assert trace(x.running_max()) == [30, 30, 30, 30, 30, 40]
    assert trace(x.running_min()) == [30, 10, 10, 10, 5, 5]
    y = series([M, 3, 1, M, 4, 2])
    assert trace(y.running_max()) == [None, 3, 3, 3, 4, 4]
    assert trace(y.running_min()) == [None, 3, 1, 1, 1, 1]


def test_running_max_elementwise_with_masked_elements():
    x = series(
        [
            MA.array([1.0, 0.0], mask=[False, True]),
            np.array([3.0, 2.0]),
            np.array([2.0, 5.0]),
        ],
        times=[0.0, 1.0, 2.0],
    )
    r = x.running_max()
    first = r.at(0.0)
    assert list(MA.getmaskarray(first)) == [False, True] and first[0] == 1.0
    np.testing.assert_array_equal(r.at(1.0), [3.0, 2.0])
    np.testing.assert_array_equal(r.at(2.0), [3.0, 5.0])


def test_latch_trace_without_and_with_reset_set_wins():
    v = series([F, M, T, F, T, F])
    # a separate stream is a separate schedule; borrow the gate's schedule
    r = series([F, F, F, T, T, M]).on(v)
    assert v.latch().at(-1.0) is None
    assert trace(v.latch()) == [F, F, T, T, T, T]
    # 3.5: reset clears; 4.0: set and reset both True, set wins; 7.0: missing reset keeps it
    assert trace(v.latch(reset=r)) == [F, F, T, F, T, T]


def test_latch_elementwise():
    v = series([np.array([F, T]), np.array([T, F]), np.array([F, F])], times=[0.0, 1.0, 2.0])
    out = [list(x) for x in trace(v.latch(), [0.0, 1.0, 2.0])]
    assert out == [[F, T], [T, T], [T, T]]


def test_accumulated_when_trace_irregular_gaps_and_missing_gate():
    g = series([T, T, M, T, T, F])
    a = g.accumulated_when()
    assert a.at(-1.0) is None
    # first tick adds 0; missing gate at 2.0 adds nothing; gaps 1.5, 0.5 credited
    assert trace(a) == [0.0, 1.0, 1.0, 2.5, 3.0, 3.0]
    assert a.at(5.0) == 3.0


def test_accumulated_when_with_reset():
    g = series([T, T, M, T, T, F])
    r = series([F, M, F, T, F, F]).on(g)
    # 1.0: missing reset does not reset; 3.5: reset to 0, then add dt=1.5
    assert trace(g.accumulated_when(reset=r)) == [0.0, 1.0, 1.0, 1.5, 2.0, 2.0]


def test_accumulated_when_elementwise():
    g = series(
        [np.array([T, F]), np.array([T, T]), MA.array([T, T], mask=[True, False])],
        times=[0.0, 2.0, 3.0],
    )
    np.testing.assert_array_equal(g.accumulated_when().at(3.0), [2.0, 3.0])


def test_held_for_trace_missing_breaks_dwell():
    g = series([T, T, M, T, T, T])
    assert g.held_for(1.0).at(-1.0) is None
    assert trace(g.held_for(1.0)) == [F, T, F, F, F, T]
    assert trace(g.held_for(1.0, eps=0.5)) == [F, T, F, F, T, T]
    assert trace(g.held_for(0.0)) == [T, T, F, T, T, T]


def test_held_for_constant_gate_over_schedule():
    c = Behavior.constant(True).on([0.0, 0.5, 1.0, 1.5, 3.0])
    h = c.held_for(1.0)
    assert [h.at(t) for t in (-1.0, 0.0, 0.5, 1.0, 1.5, 3.0)] == [None, F, F, T, T, T]


def test_held_for_elementwise():
    g = series(
        [np.array([T, T]), np.array([T, F]), np.array([T, T])], times=[0.0, 1.0, 2.0]
    )
    h = g.held_for(1.0)
    assert [list(x) for x in trace(h, [0.0, 1.0, 2.0])] == [[F, F], [T, F], [T, F]]


def test_rising_trace():
    v = series([T, T, F, T, M, T])
    edges = v.rising()
    assert isinstance(edges, EventStream)
    # 0.0: first sample; 3.5: after False; 7.0: after missing
    assert list(edges.events()) == [(0.0, True), (3.5, True), (7.0, True)]


def test_rising_rejects_array_values():
    v = series([np.array([T, F])], times=[0.0])
    with pytest.raises(TypeError, match="scalar"):
        v.rising().events()


# ---------------------------------------------------------------------------
# Sample in order == sample late; growing buffers; the cache
# ---------------------------------------------------------------------------

GATE = [T, T, M, F, T, T]
VALS = [3.0, 1.0, M, 4.0, 2.0, 5.0]
RESET = [F, F, T, F, F, F]

MEMORY = {
    "scan": lambda g, x, r: x.scan(0.0, lambda a, t, dt, v: a + (0.0 if v is None else v) * dt),
    "prev": lambda g, x, r: x.prev(initial=-1.0),
    "running_max": lambda g, x, r: x.running_max(),
    "running_min": lambda g, x, r: x.running_min(),
    "latch": lambda g, x, r: g.latch(),
    "latch_reset": lambda g, x, r: g.latch(reset=r),
    "accumulated_when": lambda g, x, r: g.accumulated_when(),
    "accumulated_when_reset": lambda g, x, r: g.accumulated_when(reset=r),
    "held_for": lambda g, x, r: g.held_for(1.0),
    "held_time": lambda g, x, r: g.held_time(),
    "frozen_after": lambda g, x, r: x.frozen_after(2.5),
}


def _sources(n=None):
    """Gate, value and reset behaviors on one shared buffer of rows."""
    rows = list(zip(S, zip(GATE, VALS, RESET)))
    buf = TimedBuffer(rows if n is None else rows[:n])
    base = Behavior.hold((None, None, None), buf)
    return buf, rows, base[0], base[1], base[2]


QUERIES = sorted(S + [0.5, 1.5, 3.0, 3.75, 5.0, 8.0, -1.0])


@pytest.mark.parametrize("name", sorted(MEMORY))
def test_sample_in_order_equals_sample_late(name):
    _, _, g, x, r = _sources()
    in_order = MEMORY[name](g, x, r)
    seen = [in_order.at(q) for q in QUERIES]
    for q, expected in zip(QUERIES, seen):
        _, _, g2, x2, r2 = _sources()
        assert MEMORY[name](g2, x2, r2).at(q) == expected, (name, q)


@pytest.mark.parametrize("name", sorted(MEMORY))
def test_sampling_while_buffer_grows_equals_full_buffer(name):
    buf, rows, g, x, r = _sources(n=0)
    live = MEMORY[name](g, x, r)
    seen = []
    for row in rows:
        buf.append(row)
        seen.append(live.at(row[0]))
    _, _, g2, x2, r2 = _sources()
    full = MEMORY[name](g2, x2, r2)
    assert seen == [full.at(t) for t in S], name


def test_rising_in_order_and_growing_equals_late():
    buf, rows, g, _, _ = _sources(n=0)
    live = g.rising()
    for row in rows:
        buf.append(row)
        live.events()
    _, _, g2, _, _ = _sources()
    assert list(live.events()) == list(g2.rising().events())
    assert list(live.events()) == [(0.0, True), (4.0, True)]


def test_scan_cache_is_incremental_restarts_on_earlier_query_and_handles_growth():
    calls = []
    buf = TimedBuffer([(0.0, 1.0)])
    x = Behavior.hold(0.0, buf)

    def add(acc, t, dt, v):
        calls.append(t)
        return acc + v

    s = x.scan(0.0, add)
    assert s.at(0.0) == 1.0 and calls == [0.0]
    buf.append((1.0, 2.0))
    assert s.at(1.0) == 3.0 and calls == [0.0, 1.0]
    assert s.at(1.0) == 3.0 and calls == [0.0, 1.0]  # cached
    buf.append((2.0, 3.0))
    assert s.at(5.0) == 6.0 and calls == [0.0, 1.0, 2.0]
    # an earlier query restarts the fold from the first scheduled time
    assert s.at(0.5) == 1.0 and calls == [0.0, 1.0, 2.0, 0.0]
    # and later queries continue from there
    assert s.at(5.0) == 6.0 and calls == [0.0, 1.0, 2.0, 0.0, 1.0, 2.0]
    # a changed prefix (buffer replaced) is detected and refolded
    buf[:] = [(0.0, 10.0), (1.0, 20.0)]
    assert s.at(5.0) == 30.0


def test_fold_timed_cache_with_growing_buffer():
    calls = []
    buf = TimedBuffer([])

    def count(acc, ts, v):
        calls.append(ts)
        return acc + 1

    b = buf.fold_timed(0, count)
    assert b.at(10.0) == 0
    for ts in (1.0, 2.0, 3.0):
        buf.append((ts, None))
        assert b.at(ts) == len(calls)
    assert calls == [1.0, 2.0, 3.0]
    assert b.at(2.5) == 2  # earlier query: restart
    assert b.at(3.0) == 3


def test_memory_expr_records_operation_and_params():
    g = series([T] * 6)
    r = series([F] * 6).on(g)
    h = g.held_for(1.0, eps=0.1)
    assert h.expr.op == "held_for"
    assert len(h.expr.operands) == 1 and h.expr.operands[0] is g
    assert dict(h.expr.params) == {"d": 1.0, "eps": 0.1}
    a = g.accumulated_when(reset=r)
    assert a.expr.op == "accumulated_when"
    assert a.expr.operands[0] is g and a.expr.operands[1] is r
    assert g.latch().expr.op == "latch"
    assert g.prev(initial=0).expr.params["initial"] == 0
    assert g.scan(0, lambda *a: 0).expr.op == "scan"
