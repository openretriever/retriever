# SPDX-License-Identifier: Apache-2.0
"""A batch can leave a verdict open. It never gives the opposite of the live rule."""

from collections import Counter
from itertools import product

import numpy as np
import pytest

import retriever.temporal as rt
from retriever import Behavior

BACKENDS = ["numpy", "torch", "jax"]
x, y = rt.input_signal("x"), rt.input_signal("y")
p = rt.input_signal("p", dtype=bool)
inf, nan = np.inf, np.nan


def code(value):
    if value is None:
        return -1
    return int(value if isinstance(value, (bool, np.bool_)) else value >= 0)


def live(rule, times, *columns):
    behavior = rule(*(Behavior.sampled(times, column) for column in columns))
    return [code(behavior.at(t)) for t in times]


def batch(rule, signals, times, backend="numpy"):
    pytest.importorskip(backend)
    out = rt.evaluate_batch(rule, signals, times, backend=backend).to_host()
    return np.asarray(out.truth["rule"]).tolist()


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("rule", [p, p.latch(), p.held_for(0), rt.sequence(p), p >= 1])
def test_a_flag_signal_refuses_numbers(rule, backend):
    xp = pytest.importorskip("jax.numpy" if backend == "jax" else backend)
    times = [0.0, 1.0, 2.0]
    for raw in (np.array([0, 255, 0], np.uint8), np.array([0, 1, 0]), np.eye(3)[1]):
        for samples in (
            raw,
            raw.tolist(),
            raw.astype(object),
            [raw],
            [*raw.tolist()[:2], None],
            [True, raw[1], False],
            np.ma.array(raw, mask=[1, 0, 0]),
            xp.asarray(raw),
        ):
            with pytest.raises(TypeError, match=r"'p' holds numbers.*x != 0.*astype\(bool\)"):
                rt.evaluate_batch(rule, {"p": samples}, times, backend=backend)
    flags = np.array([False, True, False])
    for samples in (
        flags,
        [False, None, True],
        [False, nan, True],
        [None] * 3,
        [nan] * 3,
        np.ma.array(flags, mask=[0, 1, 0]),
        xp.asarray(flags),
        rt.TruthArray([0, -1, 0]),
        rt.TruthArray(xp.asarray(np.array([0.0, nan, 1.0]))),
    ):
        rt.evaluate_batch(rule, {"p": samples}, times, backend=backend)


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_dwell_of_stored_flags_agrees(backend):
    """Live, a dwell of 1 is -inf before it is complete, and ~ and latch() read it as true."""
    times = [0.0, 0.5, 1.0]
    for rule in (
        lambda p: ~p.sustained_for(1.0),
        lambda p: p.sustained_for(1.0).latch(),
        lambda p: ~p.sustained_for(1.0).latch(),
    ):
        for raw in ([1, 1, 1], [0, 0, 0], [1, 0, 1]):
            stored = np.array(raw)
            with pytest.raises(TypeError, match="holds numbers"):
                batch(rule(p), {"p": stored}, times, backend)
            for write, signals in (
                (lambda signal, rule=rule: rule(signal != 0), {"x": stored}),
                (lambda signal, rule=rule: rule(signal), {"p": stored.astype(bool)}),
            ):
                (name, row), = signals.items()
                expected = live(write, times, row)
                got = batch(write(rt.input_signal(name, dtype=row.dtype)), signals, times, backend)
                assert got == [expected]


@pytest.mark.parametrize("backend", ["torch", "jax"])
def test_a_truth_array_gives_flags_with_a_gap_on_a_device(backend):
    xp = pytest.importorskip("torch" if backend == "torch" else "jax.numpy")
    signals = {"p": rt.TruthArray(xp.asarray(np.array([0.0, nan, 0.0, 1.0])))}
    times = [0.0, 1.0, 2.0, 3.0]
    # The latch is known again when a clear reading sets it.
    for rule in (p.latch(), rt.sequence(p)):
        assert batch(rule, signals, times, backend) == [[0, -1, -1, 1]]
    assert batch(p.held_for(0), signals, times, backend) == [[0, -1, 0, 1]]


# A live number is missing here, but a batch has a bound of it. A latch counts missing as False.
DOUBTS = {
    "dwell": lambda x, y: (x.sustained_for(1.0) < 0).latch(),
    "window": lambda x, y: (x.window_max(1.0) >= 0).latch(),
    "not window": lambda x, y: (~(x.window_min(1.0) >= 0)).latch(),
    "held": lambda x, y: (x.maximum(y) >= 0).held_for(0.0),
    "sequence": lambda x, y: rt.sequence(x.maximum(y) >= 0, y >= 0),
    "reset": lambda x, y: (y >= -9).latch(reset=x.maximum(y) >= 0),
    "skipped": lambda x, y: (x.running_max() < 1).latch(),
    "running": lambda x, y: x.maximum(y).running_max() >= 1,
    "running dwell": lambda x, y: x.sustained_for(1.0).running_min() >= 0,
    "nested": lambda x, y: ~(x.window_max(1.0) >= 0).latch().latch(),
    "nested dwell": lambda x, y: (x >= 0)
    .sustained_for(1.0)
    .latch(reset=y >= 0)
    .latch(),
    "prev": lambda x, y: (x.window_min(1.0).prev() >= 0).running_min().latch(),
    "prev in a sequence": lambda x, y: rt.sequence(
        y >= -9, (x.window_min(1.0).prev() >= 0).running_min()
    ),
    "since": lambda x, y: rt.since(x >= 0, y >= 0).latch(),
    "implies": lambda x, y: rt.implies(x >= 0, y >= 0).latch(),
}


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("name", DOUBTS)
def test_a_gap_never_gives_the_opposite_verdict(name, backend):
    rule, times = DOUBTS[name], [0.0, 0.5, 1.5]
    rows = list(product([nan, -1.0, 0.0, 2.0], repeat=3))
    pairs = [
        (a, b)
        for a in rows
        for b in ((-1.0, 0.0, 2.0), (2.0, nan, -1.0), (nan, 0.0, 0.0))
    ]
    signals = {
        "x": np.array([a for a, _ in pairs]),
        "y": np.array([b for _, b in pairs]),
    }
    got = batch(rule(x, y), signals, times, backend)
    for (a, b), truth in zip(pairs, got, strict=True):
        expected = live(rule, times, np.array(a), np.array(b))
        for one, other in zip(expected, truth, strict=True):
            assert {one, other} != {0, 1}, (a, b, expected, truth)
        if not np.isnan([a, b]).any() and not name.startswith("prev"):
            assert truth == expected, (a, b)


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_missing_number_times_a_false_flag_is_missing(backend):
    xp = pytest.importorskip("jax.numpy" if backend == "jax" else backend)
    times, columns = [0.0, 1.0], ([nan, 5.0], [1e200, 0.0], [False, True])
    signals = {name: xp.asarray(np.array(v)) for name, v in zip("xyp", columns, strict=True)}
    rules = (
        lambda x, y, p: x * p <= 1,
        lambda x, y, p: ~(p * x <= 1),
        lambda x, y, p: (x * p <= 1).latch(),
        lambda x, y, p: ~(x * p <= 1).held_for(0.0),
        lambda x, y, p: x * x.is_set() <= 1,
        lambda x, y, p: x * (p & p) <= 1,
        lambda x, y, p: -(x * p).running_max() >= 0,
        lambda x, y, p: (y * y * y * p <= 1).latch(),
    )
    for k, rule in enumerate(rules):
        expected = live(rule, times, *map(np.ma.masked_invalid, columns))
        got = batch(rule(x, y, p), signals, times, backend)[0]
        assert got[0] == -1, k
        assert {got[1], expected[1]} != {0, 1}, k


@pytest.mark.parametrize("backend", BACKENDS)
def test_an_infinite_reading_leaves_a_latch_open(backend):
    for values, rule in (
        ([inf, 1.0], (x >= 5).latch()),
        ([1.0, 1.0], (x / (x - 1) >= 5).latch()),
    ):
        assert batch(rule, {"x": np.array(values)}, [0.0, 1.0], backend) == [[-1, -1]]


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(
    "rule",
    [
        x.between(0, inf),
        x.between(-inf, 9, tol=1),
        x <= inf,
        x.band_margin(0, inf) >= 0,
        x.minimum(inf) <= 9,
        x.running_max().maximum(-inf) <= 9,
        x.prev(-inf) <= 9,
    ],
)
def test_an_infinite_limit_is_refused(rule, backend):
    with pytest.raises(ValueError, match=r"infinite.*x\.between\(lo=0\)"):
        batch(rule, {"x": [1.0, 4.0]}, [0.0, 1.0], backend)


@pytest.mark.parametrize("tol", [nan, inf, -inf, None, [0.0, 1.0], 2**53])
def test_between_needs_a_finite_tolerance(tol):
    for rule in (x.between(0, 6, tol=tol), ~x.between(None, 6, tol=tol)):
        with pytest.raises((TypeError, ValueError), match="^tol of between (is|has)"):
            batch(rule, {"x": [1.0, 2.0]}, [0.0, 1.0])


def test_a_row_of_limits_is_refused():
    limits = np.array([0.0, 5.0])
    for rule, place in (
        (x >= limits, "an operand of >="),
        (x >= [0.0, 5.0, 9.0], "an operand of >="),
        (x >= limits[:, None], "an operand of >="),
        (x.between(limits, 9), "an operand of between"),
        (x.prev(limits) >= 0, r"the initial value of prev\(\)"),
        (p & np.array([True, False]), "an operand of &"),
    ):
        match = f"{place} has the type .*Write one number.*pass a signal if the limit"
        with pytest.raises(TypeError, match=match):
            batch(rule, {"x": [1.0, 1.0], "p": [True, True]}, [0.0, 1.0])


@pytest.mark.parametrize("operator", [rt.since, rt.sustained_until])
def test_flags_without_a_known_type_give_a_flag(operator):
    times = [0.0, 1.0]
    flags = Behavior.sampled(times, np.array([False, False]))
    untyped = Behavior(lambda t: t > 0.5).on(flags)
    assert untyped.dtype is None
    rule = operator(untyped, flags)
    assert rule.dtype == bool
    assert [rule.at(t) for t in times] == [False, False]
    # The masked constant in a list hides the type. The goal is still false.
    gap = Behavior.sampled(times, [np.ma.masked, True]).on(flags)
    assert gap.dtype is None
    assert operator(gap, flags).at(0.0) is False


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_violation_after_a_lost_reading_is_certain(backend):
    pytest.importorskip(backend)
    times = np.arange(1000) * 0.01
    force, speed = np.full(1000, 5.0), np.full(1000, 1.0)
    force[0], speed[500:] = nan, 9.0
    worst = (x.margin_below(10.0)).minimum(y.margin_below(4.0)).running_min() >= 0
    out = rt.evaluate_batch(worst, {"x": force, "y": speed}, times, backend=backend).to_host()
    assert out.overall_verdict.tolist() == [False]
    assert out.first_violation_tick.tolist() == [500]
    # The first value of prev() is a gap too.
    rise = (x - x.prev()).margin_below(1.0).minimum(y.margin_below(4.0))
    out = rt.evaluate_batch(rise.running_min() >= 0, {"x": speed, "y": speed}, times)
    assert out.first_violation_tick.tolist() == [500]


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_result_is_certain_again_after_complete_samples(backend):
    times = [0.0, 1.0, 2.0, 3.0]
    row = {"p": [None, True, True, True]}
    assert batch(p.latch(), row, times, backend) == [[-1, 1, 1, 1]]
    assert batch(p.held_for(1.0), row, times, backend) == [[0, -1, 1, 1]]
    assert batch(rt.sequence(p, p), row, times, backend) == [[0, -1, 1, 1]]
    reset = p.latch(reset=~p)
    row = {"p": [True, None, False, True]}
    assert batch(reset, row, times, backend) == [[1, -1, 0, 1]]


def test_a_dwell_of_a_comparison_is_false_before_the_first_reading():
    def rule(p, q):
        # The sum with always() has no known type, but its comparison gives flags.
        less = (rt.always(q) + q) < p
        return (~less.minimum(p).sustained_for(5.0)).latch()

    row = {"p": [None, True], "q": [True, True]}
    p, q = (Behavior.sampled([0.0, 1.0], v) for v in row.values())
    assert [rule(p, q).at(t) for t in (0.0, 1.0)] == [True, True]
    p, q = (rt.input_signal(name, dtype=bool) for name in row)
    assert batch(rule(p, q), row, [0.0, 1.0]) == [[1, 1]]


TICKS = [0.0, 0.5, 1.0, 2.5, 3.0, 3.5]
READINGS = [-1.0, 0.0, 0.5, 2.0]
# Products and sums of these are near 2**53, where a float rounds an integer.
INTEGERS = [0, 1, -3, 94906267, -94906266, 2**52 + 1, 2**53 - 1, 1 - 2**53, 0.5, 1e16]


def first_so_far(a, b):
    """The rule that first_before gives to a batch. This one also runs live."""
    return rt.eventually(b & rt.sustained_until(~b, a & ~b).prev(False))


@pytest.mark.parametrize("backend", BACKENDS)
def test_first_before_is_the_rule_that_the_random_test_checks(backend):
    rows = np.array(list(product([False, True, None], repeat=6)))
    a, b = (rt.input_signal(name, dtype=bool) for name in "ab")
    signals, times = {"a": rows[:, :3], "b": rows[:, 3:]}, [0.0, 1.0, 2.0]
    expected = batch(first_so_far(a, b), signals, times, backend)
    assert batch(rt.first_before(a, b), signals, times, backend) == expected
    assert batch(rt.first(a) < rt.first(b), signals, times, backend) == expected


# Each operator has a letter for each operand: n for a number and f for a flag.
NUMBERS = {
    "add": ("nn", lambda a, b: a + b),
    "sub": ("nn", lambda a, b: a - b),
    "mul": ("nn", lambda a, b: a * b),
    "scale": ("n", lambda a: a * -2.0),
    "triple": ("n", lambda a: a * 3),
    "next": ("n", lambda a: a + 1),
    "square": ("n", lambda a: a * a),
    "gate": ("nf", lambda a, b: a * b),
    "div": ("nn", lambda a, b: a / b),
    "neg": ("n", lambda a: -a),
    "abs": ("n", abs),
    "count": ("ff", lambda a, b: a + b),
    "minimum": ("nn", lambda a, b: a.minimum(b)),
    "maximum": ("nn", lambda a, b: a.maximum(b)),
    "running_min": ("n", lambda a: a.running_min()),
    "running_max": ("n", lambda a: a.running_max()),
    "window_min": ("n", lambda a: a.window_min(1.0)),
    "window_max": ("n", lambda a: a.window_max(0.5)),
    "sustained_for": ("n", lambda a: a.sustained_for(1.0)),
    "prev": ("n", lambda a: a.prev()),
    "prev(1.0)": ("n", lambda a: a.prev(1.0)),
    "above": ("n", lambda a: a.margin_above(0.5)),
    "below": ("nn", lambda a, b: a.margin_below(b)),
    "band": ("n", lambda a: a.band_margin(0.0, 1.0, 0.25)),
    "minimum of three": ("nnn", lambda a, b, c: a.minimum(b).minimum(c)),
}
FLAGS = {
    "at least 0": ("n", lambda a: a >= 0),
    "more": ("nn", lambda a, b: a > b),
    "less": ("nf", lambda a, b: a < b),
    "at most": ("nn", lambda a, b: a <= b),
    "eq": ("nn", lambda a, b: a.eq(b)),
    "ne": ("n", lambda a: a.ne(0.5)),
    "between": ("nn", lambda a, b: a.between(-0.5, b, 0.25)),
    "between integers": ("nn", lambda a, b: a.between(-3, b, 1)),
    "and": ("ff", lambda a, b: a & b),
    "or": ("ff", lambda a, b: a | b),
    "not": ("f", lambda a: ~a),
    "latch": ("f", lambda a: a.latch()),
    "reset": ("ff", lambda a, b: a.latch(reset=b)),
    "held_for": ("f", lambda a: a.held_for(1.0)),
    "always": ("f", rt.always),
    "always within": ("f", lambda a: rt.always(a, 1.0)),
    "eventually": ("f", rt.eventually),
    "once_within": ("f", lambda a: rt.once_within(a, 0.5)),
    "sequence": ("ff", rt.sequence),
    "in_order": ("ff", rt.in_order),
    "implies": ("ff", rt.implies),
    "since": ("ff", rt.since),
    "sustained_until": ("ff", rt.sustained_until),
    "until within": ("ff", lambda a, b: rt.sustained_until(a, b, 1.0)),
    "first": ("ff", first_so_far),
    "minimum": ("ff", lambda a, b: a.minimum(b)),
    "running_max": ("f", lambda a: a.running_max()),
    "window_min": ("f", lambda a: a.window_min(1.0)),
    "sustained_for": ("f", lambda a: a.sustained_for(1.0)),
    "prev": ("f", lambda a: a.prev()),
    "prev(False)": ("f", lambda a: a.prev(False)),
}
# A result of these can be missing on complete readings.
PARTIAL = {"prev", "div"}


def write_rule(rng, kind, depth, exclude=()):
    """Write a random rule. Give its text and a function of the signals."""
    if not depth:
        name = str(rng.choice(list("xy" if kind == "n" else "pq")))
        return name, lambda signals: signals[name]
    table = NUMBERS if kind == "n" else FLAGS
    operator = str(rng.choice([name for name in table if name not in exclude]))
    kinds, apply = table[operator]
    parts = [write_rule(rng, k, rng.integers(depth), exclude) for k in kinds]
    text = f"{operator}({', '.join(part for part, _ in parts)})"
    return text, lambda signals: apply(*(part(signals) for _, part in parts))


def readings(name, values):
    """Read the numbers of random_rows(). A flag is stored as 1 or 0 there."""
    if values.dtype == object:
        return values.tolist()
    return np.ma.masked_invalid(values).astype(bool if name in "pq" else float)


def live_values(rule, row):
    signals = {
        name: Behavior.sampled(TICKS, readings(name, values))
        for name, values in row.items()
    }
    behavior, values = rule(signals), []
    for t in TICKS:
        try:
            values.append(behavior.at(t))
        except ArithmeticError:
            values.append(ArithmeticError)
    return values


def possible(value, lo, hi):
    """Test if the batch allows the live value. A missing one allows everything."""
    if value is ArithmeticError:
        return True
    if value is None or value != value:
        return lo == -inf and hi == inf
    if isinstance(value, (bool, np.bool_)):
        value = inf if value else -inf
    # Python compares an integer with a float exactly.
    return float(lo) <= value <= float(hi)


def check_rule(text, rule, rows, fill, backend="numpy"):
    """Compare a batch with the live rule, and with the live rule on filled gaps."""
    leaves = {name: rt.input_signal(name, dtype=bool if name in "pq" else float) for name in rows}
    signals = rows | {name: readings(name, rows[name]) for name in "pq"}
    out = rt.evaluate_batch(rule(leaves), signals, TICKS, backend=backend).to_host()
    ends = out.values_lo["rule"], out.values_hi["rule"]
    exact = Counter()
    for lane in range(len(rows["x"])):
        row = {name: values[lane] for name, values in rows.items()}
        cases = [(row, live_values(rule, row))]
        cases += [(filled, live_values(rule, filled)) for filled in fill(row)]
        for k, (filled, values) in enumerate(cases):
            for t, value, lo, hi in zip(TICKS, values, *(e[lane] for e in ends), strict=True):
                if k and value is None:
                    continue
                assert possible(value, lo, hi), (text, row, filled, t, value, lo, hi)
                exact[lane, lo == hi or value is None or value != value] += 1
    return exact


def random_rows(rng, lanes, gap, readings=None):
    # An object array keeps an integer beside a float.
    cells = np.array(readings, object) if readings else np.array(READINGS)
    rows = {name: rng.choice(cells, (lanes, len(TICKS))) for name in "xy"}
    rows |= {name: rng.choice([0.0, 1.0], (lanes, len(TICKS))) for name in "pq"}
    for values in rows.values():
        values[1:][rng.random((lanes - 1, len(TICKS))) < gap] = nan
    return rows


def fill_gaps(rng, count, readings=None):
    def fill(row):
        for _ in range(count if any((v != v).any() for v in row.values()) else 0):
            yield {
                name: np.where(
                    v != v,
                    rng.choice(np.array(readings or READINGS, v.dtype), len(v))
                    if name in "xy"
                    else rng.choice([0.0, 1.0], len(v)),
                    v,
                )
                for name, v in row.items()
            }

    return fill


def test_a_batch_contains_the_live_value_and_each_possible_value():
    """The invariant of the batch evaluator, on random rules and random gaps."""
    rng = np.random.default_rng(20)
    for k in range(500):
        exclude = PARTIAL if k % 2 else ()
        text, rule = write_rule(rng, "fn"[k % 5 == 0], 1 + k % 3, exclude)
        rows = random_rows(rng, 3, 0.25)
        exact = check_rule(text, rule, rows, fill_gaps(rng, 2))
        if exclude:
            # On complete readings, a batch leaves nothing open.
            assert not exact[0, False], text


def test_a_batch_contains_each_exact_integer():
    """The same invariant with integers near 2**53, which a float rounds."""
    rng, exact = np.random.default_rng(53), Counter()
    for k in range(500):
        text, rule = write_rule(rng, "fn"[k % 2], 1 + k % 4)
        rows = random_rows(rng, 3, 0.25, INTEGERS)
        exact += check_rule(text, rule, rows, fill_gaps(rng, 2, INTEGERS))
    # The invariant would also hold if each result were open.
    assert exact[0, True] > exact[0, False]


@pytest.mark.parametrize("backend, rules", [("numpy", 200), ("torch", 100), ("jax", 40)])
def test_a_batch_contains_each_tiny_number(backend, rules):
    """The same invariant with numbers that JAX replaces by zero."""
    pytest.importorskip(backend)
    rng = np.random.default_rng(310)
    pool = [0.0, 1e-155, -1e-155, 3e-308, -3e-308, 2.5e-308, 1e-310, -1e-310, 1e-200, 1.0]
    for k in range(rules):
        text, rule = write_rule(rng, "fn"[k % 2], 1 + k % 4)
        rows = random_rows(rng, 3, 0.25, pool)
        check_rule(text, rule, rows, fill_gaps(rng, 2, pool), backend)
