"""retriever.sim.clock: rate clocks, references, previous samples and frozen references on given ticks."""

from __future__ import annotations

import math
import random

import pytest

np = pytest.importorskip("numpy")

from retriever import Behavior  # noqa: E402
from retriever.rt.step import step_program  # noqa: E402
from retriever.sim import Binding, InputNotAvailable, Sparse, UnknownName  # noqa: E402
from retriever.sim.clock import elapsed, frozen_after_reset, previous_sample, rate_ticks, reference  # noqa: E402

ROWS = np.round(np.arange(0.0, 0.2001, 0.01), 10)          # 21 rows, 0.01 s apart


@pytest.mark.parametrize("row_count", [0, 1])
@pytest.mark.parametrize("hz", [None, 20.0])
def test_clock_helpers_follow_live_steps_with_a_schema_binding(row_count, hz):
    rows = [0.0][:row_count]
    sim = Binding.from_series(rows, {"joint/arm/q": np.zeros(row_count)}, tick_rate=hz)
    q = sim.joint("arm").q
    ref = sim.reference(q, after=0.1)
    prev = sim.previous_sample(q)
    frozen = sim.frozen_after_reset(q, 0.1)
    outputs = {"ref": ref.value, "ready": ref.ready, "prev": prev.value,
               "prev_ready": prev.ready, "frozen": frozen.value}
    program = step_program(outputs, inputs={"q": q}, schedule="tick")
    state = program.init()
    actual = []
    for i, t in enumerate([0.0, 0.05, 0.1, 0.15, 0.2]):
        state, out = program.step(state, t, {"q": float(i)})
        actual.append(out)

    assert [out["ref"] for out in actual] == [None, None, 2.0, 2.0, 2.0]
    assert [out["ready"] for out in actual] == [False, False, True, True, True]
    assert [out["prev"] for out in actual] == [None, 0.0, 1.0, 2.0, 3.0]
    assert [out["prev_ready"] for out in actual] == [False, True, True, True, True]
    assert [out["frozen"] for out in actual] == [0.0, 1.0, 2.0, 2.0, 2.0]


@pytest.mark.parametrize("hz", [None, 100.0])
@pytest.mark.parametrize("stride", [1, 3])
def test_recorded_clock_helpers_match_previous_cutoffs_and_own_schedule_replay(hz, stride):
    rows = np.round(np.arange(50) / 100, 10)
    values = np.sin(np.arange(len(rows)))
    values[17] = np.nan
    sim = Binding.from_series(rows, {"joint/arm/q": values}, tick_rate=hz)
    q = sim.joint("arm").q
    ticks = rows[::stride]
    queries = np.unique(np.r_[rows, rows + 0.005, -0.1, 0.6])
    since_reset = elapsed(ticks, hz=hz)
    second = ticks[1]
    prev = previous_sample(q, ticks)
    np.testing.assert_equal([prev.value.at(t) for t in queries],
                            [q.at(ticks[i - 2]) if (i := ticks.searchsorted(t, side="right")) >= 2
                             else None for t in queries])
    assert [prev.ready.at(t) for t in queries] == [bool(t >= second) for t in queries]

    for after, eps in [(0.1, 0), (0.17, 0), (0.095, 0), (0.12, 0.004), (0, 0), (0.7, 0)]:
        ref = reference(q, ticks, after=after, eps=eps, hz=hz)
        index = since_reset.searchsorted(after - eps)
        capture = ticks[index] if index < len(ticks) else np.inf
        np.testing.assert_equal([ref.value.at(t) for t in queries],
                                [q.at(capture) if t >= capture else None for t in queries])
        assert [ref.ready.at(t) for t in queries] == [bool(t >= capture) for t in queries]

    frozen = frozen_after_reset(q, 0.17, ticks=ticks, hz=hz)
    cutoff = ticks[since_reset.searchsorted(0.17, side="right") - 1] if hz else 0.17
    np.testing.assert_equal([frozen.value.at(t) for t in queries], [q.at(min(t, cutoff)) for t in queries])

    ref = reference(q, ticks, after=0.1, hz=hz)
    outputs = {"ref": ref.value, "ready": ref.ready, "prev": prev.value,
               "prev_ready": prev.ready, "frozen": frozen.value}
    _, actual = step_program(outputs, schedule="own").replay(rows)
    for name, output in outputs.items():
        # Compiled inputs normalize NaN to missing.
        expected = [output.at(t) for t in rows]
        assert [out[name] for out in actual] == [
            None if isinstance(v, float) and math.isnan(v) else v for v in expected
        ]


def test_rate_ticks_keeps_a_time_once_period_seconds_passed():
    times = np.array([0.0, 0.019, 0.02, 0.03, 0.04, 0.0599999999995, 0.07])
    assert rate_ticks(times, period=0.02).tolist() == [0.0, 0.02, 0.04, 0.0599999999995]   # tol absorbs float error
    assert rate_ticks(times, period=0.02, tol=0.0).tolist() == [0.0, 0.02, 0.04, 0.07]
    assert rate_ticks(times, period=0.02, after=0.0).tolist() == [0.019, 0.04, 0.0599999999995]
    assert rate_ticks(times, period=0.02, on=[0.02, 0.07]).tolist() == [0.02]
    assert rate_ticks([], period=0.02).tolist() == []
    with pytest.raises(ValueError, match="sorted"):
        rate_ticks([0.1, 0.0], period=0.02)


def test_binding_clock_is_rate_ticks_over_its_rows():
    sim = Binding(ROWS, {})
    assert sim.clock(period=0.05).tolist() == rate_ticks(ROWS, period=0.05).tolist() == [0.0, 0.05, 0.1, 0.15, 0.2]
    assert sim.clock(period=0.05, after=0.0).tolist() == rate_ticks(ROWS, period=0.05, after=0.0).tolist()


def test_reference_captures_the_first_tick_at_least_after_minus_eps_seconds_after_origin():
    x = Behavior.sampled(ROWS, np.arange(21.0))
    ticks = ROWS[::4]                                          # 0.0, 0.04, ..., 0.2
    ref, ready = reference(x, ticks, after=0.1, origin=0.005)  # elapsed >= 0.1: first tick 0.12
    assert [ref.at(t) for t in (0.1, 0.12, 0.2)] == [None, 12.0, 12.0]
    assert [ready.at(t) for t in (0.11, 0.12, 0.2)] == [False, True, True]
    ref_eps, _ = reference(x, ticks, after=0.12, origin=0.005, eps=0.01)    # elapsed >= 0.11: tick 0.12
    late, _ = reference(x, ticks, after=0.12, origin=0.005)                  # elapsed >= 0.12: tick 0.16
    assert ref_eps.at(0.2) == 12.0 and late.at(0.2) == 16.0
    never, not_ready = reference(x, ticks, after=1.0)
    assert never.at(0.2) is None and not_ready.at(0.2) is False


def test_reference_keeps_a_missing_capture_missing():
    values = np.ma.masked_invalid(np.where(ROWS == 0.12, np.nan, ROWS))
    x = Behavior.sampled(ROWS, values)
    ref, ready = reference(x, ROWS[::4], after=0.12)
    assert ref.at(0.2) is None and ready.at(0.2) is True      # the tick came; its value is missing


def test_previous_sample_is_missing_at_the_first_tick_and_unknown_after_a_missing_sample():
    counts = np.ma.masked_invalid(np.array([1.0, 9.0, 2.0, 9.0, np.nan]))
    t = ROWS[:5]
    x = Behavior.sampled(t, counts)
    prev, ready = previous_sample(x, t[::2])                   # ticks 0.0, 0.02, 0.04: values 1, 2, missing
    assert [prev.at(s) for s in t[::2]] == [None, 1.0, 2.0]
    assert [ready.at(s) for s in t[::2]] == [False, True, True]
    same = ready & (x == prev)
    assert [same.at(s) for s in t[::2]] == [False, False, None]   # 2 != 1; then unknown, not False
    _, alone = previous_sample(x, [0.0])
    assert alone.at(1.0) is False


def test_frozen_after_reset_and_whether_its_tick_was_kept():
    x = Behavior.sampled(ROWS, np.arange(21.0))
    frozen, ready = frozen_after_reset(x, 0.1, origin=0.0)
    assert frozen.at(0.2) == 10.0 and frozen.at(0.05) == 5.0 and ready.at(0.2) is True
    _, kept = frozen_after_reset(x, 0.1, ticks=ROWS, kept=ROWS[::2])        # 0.10 is kept
    _, lost = frozen_after_reset(x, 0.11, ticks=ROWS, kept=ROWS[::2])       # 0.11 is not
    assert kept.at(0.2) is True and lost.at(0.2) is False
    assert lost.at(0.04) is True                                            # before the cutoff: the current tick


def test_binding_helpers_use_named_clocks_and_the_reset_time():
    q = np.arange(21.0)
    sim = Binding.from_series(ROWS, {"joint/j1/q": q, "body/b1/pose": Sparse([0, 10], np.ones((2, 7)))},
                              reset_time=0.02)
    sim.add_clock("slow", lambda: ROWS[::5])                   # 0.0, 0.05, 0.1, 0.15, 0.2
    ref, ready = sim.reference(sim.joint("j1").q, after=0.05, clock="slow")
    assert ref.at(0.2) == 10.0 and ready.at(0.09) is False and ready.at(0.1) is True   # 0.1 - 0.02 >= 0.05
    prev, _ = sim.previous_sample(sim.joint("j1").q, clock="slow")
    assert prev.at(0.15) == 10.0
    frozen, have = sim.frozen_after_reset(sim.body("b1").pose, 0.08)       # cutoff 0.1: row 10 has a frame
    assert have.at(0.2) is True and frozen.at(0.2).tolist() == [1.0] * 7
    _, have_not = sim.frozen_after_reset(sim.body("b1").pose, 0.09)        # cutoff 0.11: no frame
    assert have_not.at(0.2) is False
    _, dense = sim.frozen_after_reset(sim.joint("j1").q, 0.09)             # a dense value is always kept
    assert dense.at(0.2) is True
    assert sim.ticks("frames").tolist() == [0.0, 0.1]
    with pytest.raises(UnknownName, match="slow"):
        sim.ticks("fast")
    with pytest.raises(ValueError, match="built in"):
        sim.add_clock("rows", lambda: ROWS)
    with pytest.raises(InputNotAvailable):
        Binding(ROWS, {}).ticks("frames")
    slow = Binding(ROWS, {"joint/j1/q": q}, default_clock="slow")
    slow.add_clock("slow", lambda: ROWS[::5])
    assert slow.ticks().tolist() == ROWS[::5].tolist()
    assert slow.previous_sample(slow.joint("j1").q).value.at(0.15) == 10.0      # the default clock


# Elapsed time at an exact boundary: a non-zero origin and 60 ticks per second.
ORIGIN, HZ, SETTLE = 3.116, 60, 1.0
GRID = ORIGIN + np.arange(1, 120) * (1 / HZ)                 # row k is k + 1 ticks after ORIGIN


def test_elapsed_counts_whole_ticks_with_hz_and_subtracts_without():
    by_ticks = elapsed(GRID, ORIGIN, hz=HZ)
    assert by_ticks.tolist() == [(k + 1) / HZ for k in range(len(GRID))]   # n / hz, as a tick counter
    assert by_ticks[59] == 1.0
    assert (GRID - ORIGIN)[59] < 1.0                                       # the float difference falls short
    assert elapsed(GRID, ORIGIN).tolist() == (GRID - ORIGIN).tolist()
    with pytest.raises(ValueError, match="cannot be counted in whole ticks"):
        elapsed(GRID + 0.4 / HZ, ORIGIN, hz=HZ)
    with pytest.raises(ValueError, match="positive"):
        elapsed(GRID, ORIGIN, hz=0.0)


def test_reference_at_the_settle_boundary_with_a_tick_rate():
    x = Behavior.sampled(GRID, np.arange(len(GRID), dtype=float))
    ref, ready = reference(x, GRID, after=SETTLE, origin=ORIGIN, hz=HZ)    # elapsed >= 1.0: row 59
    assert (ref.at(GRID[59]), ready.at(GRID[59])) == (59.0, True)
    assert (ref.at(GRID[58]), ready.at(GRID[58])) == (None, False)
    assert ref.at(GRID[-1]) == 59.0
    late, late_ready = reference(x, GRID, after=SETTLE, origin=ORIGIN)       # t - origin >= 1.0: row 60
    assert (late.at(GRID[59]), late_ready.at(GRID[59])) == (None, False)
    assert late.at(GRID[-1]) == 60.0
    eps, _ = reference(x, GRID, after=SETTLE, origin=ORIGIN, eps=1e-8)      # a slack makes the forms agree
    assert eps.at(GRID[-1]) == 59.0


def test_binding_reference_uses_its_tick_rate():
    q = np.arange(len(GRID), dtype=float)
    sim = Binding.from_series(GRID, {"joint/j1/q": q}, reset_time=ORIGIN, tick_rate=HZ)
    ref, ready = sim.reference(sim.joint("j1").q, after=SETTLE)
    assert (ref.at(GRID[59]), ready.at(GRID[59]), ready.at(GRID[58])) == (59.0, True, False)
    plain = Binding.from_series(GRID, {"joint/j1/q": q}, reset_time=ORIGIN)
    assert plain.tick_rate is None and plain.reference(plain.joint("j1").q, after=SETTLE).value.at(GRID[-1]) == 60.0
    with pytest.raises(ValueError, match="tick_rate"):
        Binding(GRID, {}, tick_rate=-1.0)


def test_previous_sample_counts_a_repeated_tick_time_once():
    x = Behavior.sampled([1.0, 2.0, 3.0], [10.0, 20.0, 30.0])
    prev, ready = previous_sample(x, [1.0, 1.0, 2.0, 3.0])
    assert [ready.at(t) for t in (1.0, 2.0, 3.0)] == [False, True, True]
    assert [prev.at(t) for t in (1.0, 2.0, 3.0)] == [None, 10.0, 20.0]
    _, alone = previous_sample(x, [1.0, 1.0])
    assert alone.at(3.0) is False                    # one tick time: no previous sample, never ready


def test_frozen_after_reset_validates_kept_and_ticks_by_name():
    x = Behavior.sampled(ROWS, np.arange(21.0))
    with pytest.raises(ValueError, match="kept must be a sorted"):
        frozen_after_reset(x, 0.1, kept=[0.2, 0.0])
    with pytest.raises(ValueError, match="kept must be a sorted"):
        frozen_after_reset(x, 0.1, ticks=ROWS, kept=[[0.0, 0.1]])
    with pytest.raises(ValueError, match="ticks must be a sorted"):
        frozen_after_reset(x, 0.1, ticks=ROWS[::-1], kept=ROWS)


def test_frozen_after_reset_at_the_boundary_with_a_tick_rate():
    x = Behavior.sampled(GRID, np.arange(len(GRID), dtype=float))
    by_ticks, ready = frozen_after_reset(x, SETTLE, origin=ORIGIN, ticks=GRID, hz=HZ)     # n / 60 <= 1.0: row 59
    assert by_ticks.at(GRID[-1]) == 59.0 and by_ticks.at(GRID[10]) == 10.0 and ready.at(GRID[-1]) is True
    assert frozen_after_reset(x, SETTLE, origin=ORIGIN).value.at(GRID[-1]) == 59.0     # t <= origin + 1.0 agrees here
    assert frozen_after_reset(x, 0.5, origin=ORIGIN, ticks=GRID, hz=HZ).value.at(GRID[-1]) == 29.0
    # Rows at (19 + n) / 6 s, origin 19 / 6 s: the row 6 ticks after the origin is 1.0 s of ticks, but its
    # time is above origin + 1.0 in float, so t <= origin + 1.0 stops one row early.
    origin, rows = 19 / 6, (19 + np.arange(0, 13)) / 6
    assert rows[6] > origin + 1.0 and elapsed(rows, origin, hz=6)[6] == 1.0
    y = Behavior.sampled(rows, np.arange(13.0))
    assert frozen_after_reset(y, 1.0, origin=origin, ticks=rows, hz=6).value.at(rows[-1]) == 6.0
    assert frozen_after_reset(y, 1.0, origin=origin, ticks=rows).value.at(rows[-1]) == 5.0
    _, kept6 = frozen_after_reset(y, 1.0, origin=origin, ticks=rows, kept=rows[::2], hz=6)   # row 6 is kept
    _, kept5 = frozen_after_reset(y, 1.0, origin=origin, ticks=rows, kept=rows[::2])         # row 5 is not
    assert kept6.at(rows[-1]) is True and kept5.at(rows[-1]) is False
    early, _ = frozen_after_reset(y, 1.0, origin=origin, ticks=rows[8:], hz=6)        # no tick within 1.0 s
    assert early.at(rows[-1]) == 5.0                                      # cutoff origin + 1.0, as without hz
    with pytest.raises(ValueError, match="hz needs ticks"):
        frozen_after_reset(y, 1.0, origin=origin, hz=6)
    with pytest.raises(ValueError, match="cannot be counted in whole ticks"):
        frozen_after_reset(y, 1.0, origin=origin, ticks=rows + 0.4 / 6, hz=6)


def test_binding_frozen_after_reset_uses_its_tick_rate():
    origin, rows = 19 / 6, (19 + np.arange(0, 13)) / 6
    q = np.arange(13.0)
    sim = Binding.from_series(rows, {"joint/j1/q": q}, reset_time=origin, tick_rate=6)
    assert sim.frozen_after_reset(sim.joint("j1").q, 1.0).value.at(rows[-1]) == 6.0
    plain = Binding.from_series(rows, {"joint/j1/q": q}, reset_time=origin)
    assert plain.frozen_after_reset(plain.joint("j1").q, 1.0).value.at(rows[-1]) == 5.0
    sparse = Binding.from_series(rows, {"body/b1/x": Sparse([5], np.ones(1))}, reset_time=origin, tick_rate=6)
    assert sparse.frozen_after_reset(sparse.body("b1").x, 1.0).ready.at(rows[-1]) is False   # row 6 has no frame


def test_a_bool_is_never_a_tick_or_a_frequency():
    for bad in ([True, 2.0], [0.0, np.True_], np.array([False, True]), np.array([0.0, True], dtype=object)):
        with pytest.raises(ValueError, match="bool"):
            elapsed(bad)
        with pytest.raises(ValueError, match="bool"):
            rate_ticks(bad, period=0.5)
    with pytest.raises(ValueError, match="hz"):
        elapsed([0.0, 1.0], hz=True)
    x = Behavior.sampled(ROWS, np.arange(21.0))
    with pytest.raises(ValueError, match="kept"):
        frozen_after_reset(x, 0.1, kept=[True, 0.1])
    assert elapsed([0.0, 1.0], hz=1).tolist() == [0.0, 1.0]


def test_ticks_are_sorted_real_numbers_without_nan():
    from collections import deque
    for bad in ([0.0, np.nan], [0.0, 1j], ["0.1"], [[0.0, 1.0]], [1.0, 0.0], deque([0.0, True]),
                np.array(["2020-01-01"], dtype="M8[D]"), np.array([1], dtype="m8[s]"),
                [0.0, np.timedelta64(1, "s")], np.array([0.0, "a"], dtype=object)):
        with pytest.raises(ValueError, match="ticks"):
            elapsed(bad)
        with pytest.raises(ValueError, match="ticks"):
            rate_ticks(bad, period=0.5)
    with pytest.raises(ValueError, match="kept"):
        frozen_after_reset(Behavior.sampled(ROWS, np.arange(21.0)), 0.1, kept=[0.0, np.nan])
    assert elapsed(deque([0.0, 0.5])).tolist() == [0.0, 0.5]
    assert elapsed(np.array([0, 1], dtype=object)).tolist() == [0.0, 1.0]
    assert elapsed(np.array([0, 2], dtype=np.uint8), hz=1).tolist() == [0.0, 2.0]


def test_frequencies_periods_origins_and_settle_times_are_checked_real_numbers():
    from fractions import Fraction
    x = Behavior.sampled(ROWS, np.arange(21.0))
    calls = (("hz", lambda v: elapsed([0.0, 1.0], hz=v), True),
             ("origin", lambda v: elapsed([0.0, 1.0], origin=v), False),
             ("period", lambda v: rate_ticks([0.0, 1.0], period=v), True),
             ("tol", lambda v: rate_ticks([0.0, 1.0], period=0.5, tol=v), True),
             ("after", lambda v: rate_ticks([0.0, 1.0], period=0.5, after=v), False),
             ("after", lambda v: reference(x, ROWS, after=v), False),
             ("eps", lambda v: reference(x, ROWS, after=0.1, eps=v), True),
             ("origin", lambda v: reference(x, ROWS, after=0.1, origin=v), False),
             ("seconds", lambda v: frozen_after_reset(x, v), False),
             ("origin", lambda v: frozen_after_reset(x, 0.1, origin=v), False),
             ("hz", lambda v: frozen_after_reset(x, 0.1, ticks=ROWS, hz=v), True))
    for name, call, signed in calls:
        bads = [True, np.bool_(False), np.nan, np.inf, -np.inf, "1", 1j, np.timedelta64(1, "s"), np.array([1.0]),
                10**400, np.array(np.nan)]
        for bad in bads + ([-1, -0.5] if signed else []):
            with pytest.raises(ValueError, match=name):
                call(bad)
    assert elapsed([0.0, 1.0], origin=np.array(0.5), hz=np.int64(2)).tolist() == [-0.5, 0.5]
    assert list(rate_ticks([0.0, 0.5, 1.0], period=Fraction(1, 2), tol=np.float32(0.0))) == [0.0, 0.5, 1.0]
    assert list(rate_ticks([0.0, 0.5, 1.0], period=0.5, after=np.int8(0), on=(0.5, 2.0))) == [0.5]
    with pytest.raises(ValueError, match="on"):
        rate_ticks([0.0, 0.5], period=0.5, on=[0.5, True])


LONG_DOUBLE = np.finfo(np.longdouble).nmant > 52                 # a long double holds more than a float64 here


def test_a_bool_nested_in_a_list_is_never_a_time():
    for bad in ([[True, 2.0]], [(True,)], [np.array(True), 0.1], [np.array([True]), [0.1]], [[0.0, [False]]]):
        with pytest.raises(ValueError, match="on must be real numbers, got a bool"):
            rate_ticks(ROWS, period=0.05, on=bad)
        with pytest.raises(ValueError, match="ticks must be real numbers, got a bool"):
            elapsed(bad)
    with pytest.raises(ValueError, match="on must be a sorted 1-D array, got 2 dimensions"):
        rate_ticks(ROWS, period=0.05, on=[[0.05]])
    assert list(rate_ticks(ROWS, period=0.05, on=[np.array(0.05), 0.1])) == [0.05, 0.1]     # 0-d arrays are scalars


def test_rate_ticks_on_is_checked_as_the_binding_on_is():
    from fractions import Fraction
    sim = Binding(ROWS, {})
    cases = [([0.1, math.nan], "on must be a sorted 1-D array without NaN"),
             ([math.nan], "on must be a sorted 1-D array without NaN"),
             (np.array([0.1, math.nan, 0.2]), "on must be a sorted 1-D array without NaN"),
             ([0.2, 0.1], "on must be a sorted 1-D array, got 0.2 before 0.1"),
             ([Fraction(1, 3), 1 / 3], "on must be a sorted 1-D array, got 1/3 before"),
             ([2**53 + 1, 2**53], "on must be a sorted 1-D array, got 9007199254740993 before")]
    for bad, message in cases:
        with pytest.raises(ValueError, match=message):
            rate_ticks(ROWS, period=0.05, on=bad)
        with pytest.raises(ValueError, match=message):
            sim.clock(period=0.05, on=bad)
        with pytest.raises(ValueError, match=message):
            Binding(ROWS, {}, on=bad)                 # the same message as the binding's own on
    assert list(rate_ticks(ROWS, period=0.05, on=[0.05, 0.05, 0.1])) == [0.05, 0.1]    # repeated times are sorted


def test_lists_read_in_one_step_give_what_their_items_give():
    from retriever.sim.clock import _real_values
    vals = np.arange(0, 120, 7)                       # held exactly by every dtype below
    for dtype in (np.float64, np.float32, np.float16, np.longdouble, np.int64, np.uint64, np.int8, np.uint16):
        items = list(vals.astype(dtype))
        want = _real_values("t", items)               # what the 0-d arrays' scalars give
        got = _real_values("t", [np.array(v) for v in items])
        assert got.dtype == want.dtype and np.array_equal(got, want)
        assert elapsed([np.array(v) for v in items]).tolist() == elapsed(items).tolist() == vals.tolist()
    for items in ([np.array(v, dtype=">i8") for v in (0, 5, 2**62)], [np.array(v, dtype=">f8") for v in (0.5, 0.25)],
                  [np.array(2**63 - 1)] * 2, [np.array(2**64 - 1, dtype=np.uint64)] * 2):
        want = _real_values("t", [v[()] for v in items])
        got = _real_values("t", items)
        assert got.dtype == want.dtype and got.dtype.isnative and got.tolist() == want.tolist()
    with pytest.raises(ValueError, match="ticks must be real numbers, got MaskedConstant"):
        elapsed([np.ma.masked_array(1.0, mask=True), np.ma.masked_array(2.0)])    # a masked value is no time
    assert elapsed([np.ma.masked_array(1.0), np.ma.masked_array(2.0)]).tolist() == [1.0, 2.0]
    with pytest.raises(ValueError, match="ticks must be real numbers, got a bool"):
        elapsed([np.array(True), np.array(False)])
    with pytest.raises(ValueError, match="ticks must be real numbers, got complex128"):
        elapsed([np.array(1j), np.array(2j)])
    assert elapsed([np.array(1.0), np.array(2)]).tolist() == [1.0, 2.0]                # two dtypes: item by item
    mixed = _real_values("t", [np.array(2**53 + 1), np.array(2.0**60)])                # an exact integer kept
    assert mixed.dtype == object and mixed.tolist() == [2**53 + 1, 2.0**60]
    with pytest.raises(ValueError, match="got 2 dimensions"):
        elapsed([np.array([1.0]), np.array([2.0])])                                    # not 0-d: not scalars
    with pytest.raises(ValueError, match="ticks must be real numbers"):
        elapsed([np.array(1.0), np.array([2.0])])
    assert elapsed([np.float32(0.1), np.float32(0.2)]).tolist() == [float(np.float32(0.1)), float(np.float32(0.2))]


def test_large_integers_among_floats_are_ordered_exactly():
    from fractions import Fraction
    rng = random.Random(4)
    outcomes = set()
    for _ in range(400):
        base = rng.choice([2**53, 2**60, -2**60, 2**63, 10**20, 3])
        items = []
        for _ in range(rng.randint(2, 8)):
            v = base + rng.randint(-4, 4)
            items.append(rng.choice([v, float(v), v, Fraction(2 * v + 1, 2)]))
        items.sort()
        if rng.random() < 0.5:
            k = rng.randrange(len(items) - 1)
            items[k], items[k + 1] = items[k + 1], items[k]   # often equal as floats, unequal as given
        if rng.random() < 0.05:
            items[rng.randrange(len(items))] = math.nan
        want = all(b >= a for a, b in zip(items, items[1:], strict=False))
        given = [np.int64(v) if type(v) is int and -2**63 <= v < 2**63 and rng.random() < 0.3 else v for v in items]
        try:
            got = elapsed(given).tolist()             # numpy integers among them: the same floats and order
        except ValueError as e:
            assert not want and "sorted 1-D array" in str(e)
            outcomes.add(False)
            continue
        assert want and got == [float(v) for v in items]
        outcomes.add(True)
    assert outcomes == {True, False}


def test_ticks_are_checked_on_their_exact_values_before_they_become_floats():
    from fractions import Fraction
    for bad in ([2**53 + 1, 2**53], [0.5, 2**53 + 1, 2.0**53], [Fraction(1, 3), 1 / 3], [2**64 + 1, 2**64],
                np.array([2**53 + 1, 2**53], dtype=object)):
        with pytest.raises(ValueError, match="ticks must be a sorted 1-D array, got"):
            elapsed(bad)                                  # equal as floats, decreasing as given
    assert elapsed([2**53, 2**53 + 1]).tolist() == [2.0**53, 2.0**53]      # in order as given: rounding keeps it
    assert elapsed([1 / 3, Fraction(1, 3)]).tolist() == [1 / 3, 1 / 3]
    assert elapsed([np.uint64(2**64 - 1)] * 2).tolist() == [2.0**64] * 2
    assert elapsed([Fraction(np.uint64(7)), 8], hz=Fraction(np.uint64(1))).tolist() == [7.0, 8.0]
    for bad in ([0, 10**400], [0.0, Fraction(10**400, 3)], np.array([0, 10**400], dtype=object)):
        with pytest.raises(ValueError, match="ticks must be real numbers within the float range"):
            elapsed(bad)
    with pytest.raises(ValueError, match="hz must be .* within the float range"):
        elapsed([0.0, 1.0], hz=10**400)
    with pytest.raises(ValueError, match="hz must be .* within the float range"):
        elapsed([0.0, 1.0], hz=Fraction(1, 10**400))     # positive, but 0.0 as a float
    with pytest.raises(ValueError, match="origin must be .* within the float range, got (an int value too long|10)"):
        elapsed([0.0, 1.0], origin=10**5000)              # more digits than Python prints by default
    assert rate_ticks([0.0, 1.0], period=0.5, tol=Fraction(1, 10**400)).tolist() == [0.0, 1.0]   # a tol may round to 0


@pytest.mark.skipif(not LONG_DOUBLE, reason="long double is a float64 here")
def test_long_double_ticks_and_frequencies_are_checked_before_rounding():
    one = np.longdouble(1)
    huge = np.array([0, 1], dtype=np.longdouble) * np.ldexp(one, 2000)     # finite, beyond the float64 range
    for bad in (huge, list(huge)):
        with pytest.raises(ValueError, match="ticks must be real numbers within the float range"):
            elapsed(bad)
    with pytest.raises(ValueError, match="on must be real numbers within the float range"):
        rate_ticks(ROWS, period=0.05, on=huge)
    down = np.array([one + np.ldexp(one, -60), one])                        # decreasing, equal as floats
    for bad in (down, list(down), [down[0], 1.0], down.astype(object)):
        with pytest.raises(ValueError, match="ticks must be a sorted 1-D array, got"):
            elapsed(bad)
    assert elapsed(down[::-1].copy()).tolist() == [1.0, 1.0]
    tiny = np.ldexp(one, -16000)
    with pytest.raises(ValueError, match="hz must be .* within the float range"):
        elapsed([0.0, 1.0], hz=tiny)                                        # positive, but 0.0 as a float
    with pytest.raises(ValueError, match="origin must be .* within the float range"):
        elapsed([0.0, 1.0], origin=np.ldexp(one, 2000))
    assert rate_ticks([0.0, 1.0], period=0.5, tol=tiny).tolist() == [0.0, 1.0]


def test_period_and_hz_are_keyword_only():
    with pytest.raises(TypeError):
        rate_ticks(ROWS, 0.02)
    with pytest.raises(TypeError):
        Binding(ROWS, {}).clock(0.02)
    with pytest.raises(TypeError):
        elapsed(ROWS, 0.0, 60)


def test_elapsed_counts_ticks_at_epoch_scale():
    origin = 1_700_000_000.0
    ticks = origin + np.arange(100) / 50.0
    assert np.allclose(elapsed(ticks, origin, hz=50), np.arange(100) / 50.0, atol=0.0, rtol=0.0)
    sim = Binding.from_series(ticks, {"joint/j1/q": np.arange(100.0)}, reset_time=origin, tick_rate=50)
    ref, ready = sim.reference(sim.joint("j1").q, after=1.0)
    assert ref.at(ticks[-1]) == 50.0 and ready.at(ticks[-1]) is True
    frozen, f_ready = sim.frozen_after_reset(sim.joint("j1").q, 1.0)
    assert frozen.at(ticks[-1]) == 50.0 and f_ready.at(ticks[-1]) is True
    np.testing.assert_array_equal(elapsed(ticks + 0.004, origin, hz=50), np.arange(100) / 50)
    np.testing.assert_array_equal(elapsed(ticks + 1e-5, origin, hz=50), np.arange(100) / 50)
    assert elapsed([0.0, 1e-8], hz=1).tolist() == [0, 0]
    with pytest.raises(ValueError, match="time is not finite"):
        elapsed([0.0, math.inf], hz=50)


@pytest.mark.parametrize("physics_hz,stride,steps,origin,expect_drift", [
    (1000, 1, 86400000, 0.0, False),
    (500, 1, 43200000, 0.0, False),
    (500, 1, 900000, 0.0, False),
    (500, 10, 43200000, 0.0, False),
    (1000, 10, 86400000, 0.0, False),
    (500, 10, 43200000, 600.0, False),
    (10000, 1, 216000000, 0.0, True),
])
def test_accumulated_clock_rows(physics_hz, stride, steps, origin, expect_drift):
    hz = physics_hz / stride
    t = origin
    rejected = False
    for start in range(0, steps, 200000):
        count = min(200000, steps - start)
        increments = np.full(count + 1, 1.0 / physics_hz)
        increments[0] = t
        rows = np.cumsum(increments)[::stride]
        t = rows[-1]  # each chunk ends on a recording boundary
        expected = np.arange(start // stride, (start + count) // stride + 1) / hz
        sim = Binding(rows, {}, tick_rate=hz, reset_time=origin)
        value = Behavior.constant(7)
        off_grid = np.abs((rows - origin) * hz - np.rint((rows - origin) * hz)) > 0.25
        if off_grid.any():
            rejected = True
            msg = rf"tick {off_grid.argmax()} of the clock .*offset .* ticks.*cannot be counted in whole ticks.*no tick rate"
            with pytest.raises(ValueError, match=msg):
                elapsed(rows, origin, hz=hz)
            with pytest.raises(ValueError, match=msg):
                sim.reference(value, after=expected[-1])
            with pytest.raises(ValueError, match=msg):
                sim.frozen_after_reset(value, expected[-1])
        else:
            np.testing.assert_array_equal(elapsed(rows, origin, hz=hz), expected)
            for ref in (sim.reference(value, after=expected[-1]),
                        sim.frozen_after_reset(value, expected[-1])):
                assert ref.ready.at(t) and ref.value.at(t) == 7
    assert rejected == expect_drift


@pytest.mark.parametrize("seconds", [1, 86400])
@pytest.mark.parametrize("offset", [0.2, 0.25, 0.3, 0.5])
def test_quarter_tick_window(seconds, offset):
    # An exactly representable period also tests the inclusive boundary.
    hz = 1024
    t = seconds + offset / hz
    rows = [0.0, t]
    sim = Binding(rows, {"field/n": [0, 1]}, tick_rate=hz)
    value = sim.value("field", "n")
    if offset <= 0.25:
        assert elapsed(rows, hz=hz)[-1] == seconds
        for ref in (sim.reference(value, after=seconds), sim.frozen_after_reset(value, seconds)):
            assert ref.ready.at(t) and ref.value.at(t) == 1
    else:
        with pytest.raises(ValueError, match="tick 1 of the clock .*offset"):
            elapsed(rows, hz=hz)
        with pytest.raises(ValueError, match="tick 1 of the clock .*offset"):
            sim.reference(value, after=seconds)
        with pytest.raises(ValueError, match="tick 1 of the clock .*offset"):
            sim.frozen_after_reset(value, seconds)


@pytest.mark.parametrize("hz", [500, 60])
def test_epoch_rate_ticks(hz):
    period = 1 / hz
    rows = 1.7e9 + np.cumsum(np.full(5000, period))
    sim = Binding(rows, {})
    for ticks in (rate_ticks(rows, period=period), sim.clock(period=period)):
        np.testing.assert_array_equal(ticks, rows)
    strict = rate_ticks(rows, period=period, tol=0.0)
    np.testing.assert_array_equal(sim.clock(period=period, tol=0), strict)
    # Find a row provably too early under zero tolerance at either frequency.
    early = [rows[0], np.nextafter(rows[0] + period, -np.inf)]
    assert len(rate_ticks(early, period=period, tol=0.0)) == 1
    assert len(rate_ticks(early, period=period)) == 2


def test_rate_ticks_keeps_infinite_boundaries():
    rows = np.array([-np.inf, 0.0, np.inf])
    np.testing.assert_array_equal(rate_ticks(rows, period=1), rows)

def test_nominal_reset_between_accumulated_rows():
    rows = np.cumsum(np.full(301000, 1 / 500.0))[299998:]
    origin = 600.0
    assert rows[0] < origin < rows[-1] and origin not in rows
    expected = (np.arange(299999, 301001) - 300000) / 500
    np.testing.assert_array_equal(elapsed(rows, origin, hz=500), expected)
    sim = Binding(rows, {"field/x": expected}, reset_time=origin, tick_rate=500)
    x = sim.value("field", "x")
    for ref in (sim.reference(x, after=1.0), sim.frozen_after_reset(x, 1.0)):
        assert ref.ready.at(rows[-1]) and ref.value.at(rows[-1]) == 1.0


@pytest.mark.parametrize("t,hz", [(float("inf"), 1), (1e308, 100)])
def test_nonfinite_clock_coordinate(t, hz):
    with pytest.raises(ValueError, match="time is not finite") as error:
        elapsed([0, t], hz=hz)
    assert f"tick 1 of the clock at {t!r}" in str(error.value)
    assert "drift" not in str(error.value)


def test_named_clock_diagnostic_indexes_clock_ticks():
    sim = Binding([0, 0.25, 0.5, 0.75], {}, tick_rate=2)
    sim.add_clock("selected", lambda: [0.0, 0.75])
    for read in (lambda: sim.reference(Behavior.constant(1), after=0, clock="selected"),
                 lambda: sim.frozen_after_reset(Behavior.constant(1), 0, clock="selected")):
        with pytest.raises(ValueError, match=r"tick 1 of the clock at 0\.75: offset 0\.5 ticks"):
            read()
