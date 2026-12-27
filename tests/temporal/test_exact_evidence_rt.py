# SPDX-License-Identifier: Apache-2.0
"""A rule may pass only on the readings, flags and times that it was given."""

from itertools import product

import numpy as np
import pytest

import retriever.temporal as rt
from retriever import Behavior
from retriever.types import TriBool

BACKENDS = ["numpy", "torch", "jax"]
EPOCH = 1.7e9
x, c = rt.input_signal("x"), rt.input_signal("c")
flag, other = (rt.input_signal(name, dtype=bool) for name in ("flag", "other"))


def resident(backend, values, dtype=None):
    if backend == "torch":
        torch = pytest.importorskip("torch")
        return torch.as_tensor(np.asarray(values, dtype=dtype))
    if backend == "jax":
        return pytest.importorskip("jax.numpy").asarray(np.asarray(values, dtype=dtype))
    return np.asarray(values, dtype=dtype)


def verdicts(rule, signals, times, backend="numpy", **kwargs):
    signals = {k: resident(backend, v) for k, v in signals.items()}
    out = rt.evaluate_batch(rule, signals, times, **kwargs).to_host()
    return np.asarray(out.truth["rule"]).tolist()


# Time windows


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("start", [0.0, EPOCH, -EPOCH])
@pytest.mark.parametrize(
    "within", [(1e-7, 1e-6), (1e-6, 1e-6), (1e-6, 1.0), (1e-6, None)]
)
def test_a_later_witness_is_never_the_current_reading(backend, start, within):
    rule = rt.until(x > 0, x > 0, within=within)
    assert verdicts(rule, {"x": [1.0]}, [start], backend) == [[0]]


@pytest.mark.parametrize("start", [0.0, EPOCH])
def test_an_upper_time_bound_does_not_reach_a_later_reading(start):
    data = {"x": [-1.0, 1.0], "c": [1.0, 1.0]}
    times = [start, start + 3e-6]
    for high in (0.0, 1e-6):
        assert verdicts(rt.until(c > 0, x > 0, within=(0.0, high)), data, times) == [
            [0, 1]
        ]


@pytest.mark.parametrize("start", [0.0, EPOCH])
def test_a_witness_at_the_nominal_bound_still_counts(start):
    times = start + np.arange(20) * 0.1
    values = [1.0] * 20
    rule = rt.until(x > 0, x > 0, within=(0.3, 0.3))
    assert verdicts(rule, {"x": values}, times) == [[1] * 17 + [0] * 3]


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("start", [0.0, EPOCH])
@pytest.mark.parametrize("width", [1e-6, 1e-3])
def test_past_windows_agree_with_the_live_rule(backend, start, width):
    times = [start, start + 3 * width]
    rules = (
        lambda s: s.sustained_for(width),
        lambda s: rt.once_within(s, width),
        lambda s: rt.always(s, within=width),
    )
    for rule in rules:
        for values in ([1.0, -1.0], [-1.0, 1.0], [1.0, 1.0]):
            live = rule(Behavior.sampled(times, values) > 0)
            expected = [[int(live.at(t)) for t in times]]
            assert verdicts(rule(x > 0), {"x": values}, times, backend) == expected


# The active mask


@pytest.mark.parametrize(
    "active",
    [[True, None], [False, np.nan], [1.0, 0.5], [2, 0], ["yes", ""], [[True, None]]],
)
@pytest.mark.parametrize("backend", ["numpy", "torch", "jax"])
def test_an_unclear_active_flag_is_refused(active, backend):
    signals = {"x": resident(backend, [1.0, -1.0])}
    with pytest.raises((TypeError, ValueError), match="active"):
        rt.evaluate_batch(x > 0, signals, [0.0, 1.0], active=active)


@pytest.mark.parametrize("backend", ["torch", "jax"])
def test_a_resident_active_mask_is_boolean(backend):
    signals = {"x": resident(backend, [1.0, -1.0])}
    active = resident(backend, [0.0, np.nan])
    with pytest.raises(ValueError, match="active"):
        rt.evaluate_batch(x > 0, signals, [0.0, 1.0], active=active)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("active", [[True, False], [1, 0], [1.0, 0.0], [[1, False]]])
def test_a_clear_active_mask_selects_ticks(backend, active):
    signals = {"x": resident(backend, [1.0, -1.0])}
    result = rt.evaluate_batch(x > 0, signals, [0.0, 1.0], active=active).to_host()
    assert np.asarray(result.overall_verdict).tolist() == [True]


# Large integers


@pytest.mark.parametrize("n", [2**53, 2**53 + 1, -(2**53) - 1, 2**60, 2**63 + 1])
def test_an_integer_that_a_calculation_can_round_is_refused(n):
    samples = (
        [n],
        [[n]],
        [n, 0.5],
        [n, None],
        np.array([n]),
        np.array([n], dtype=object),
        n,
    )
    for raw in samples:
        times = np.arange(float(np.size(raw)))
        with pytest.raises(ValueError, match="integer"):
            rt.evaluate_batch(x > 0, {"x": raw}, times)
    with pytest.raises(ValueError, match="integer"):
        rt.evaluate_batch(x >= n, {"x": [0.0]}, [0.0])


def test_smaller_integers_give_the_live_verdict():
    # The largest results here are 2**53 - 1.
    n, times = 2**53 - 2, [0.0, 1.0, 2.0]
    rules = (
        lambda x: x >= n,
        lambda x: x + 1 > x,
        lambda x: x.between(None, n - 1000, tol=1001),
        lambda x: ~x.between(None, n - 1000, tol=1000),
        lambda x: x.between(-1, None, tol=n),
    )
    for values in ([n, n - 1, -n], np.array([n, n - 1, -n])):
        for rule in rules:
            live = rule(Behavior.sampled(times, values))
            expected = [[int(live.at(t)) for t in times]]
            assert verdicts(rule(x), {"x": values}, times) == expected
    hidden = np.ma.array([2**53 + 1, 1], mask=[True, False])
    assert rt.evaluate_batch(x > 0, {"x": hidden}, [0.0, 1.0]).truth[
        "rule"
    ].tolist() == [[-1, 1]]


def test_a_large_resident_integer_is_unknown():
    torch = pytest.importorskip("torch")
    n = 2**53
    samples = torch.tensor([n + 1, -n, 2**63 - 1, -(2**63), n - 1, 1 - n, 5])
    result = rt.evaluate_batch(x < n - 1, {"x": samples}, np.arange(7.0)).to_host()
    assert result.truth["rule"].tolist() == [[-1, -1, -1, -1, 0, 1, 1]]


def test_jax_does_not_wrap_a_host_integer():
    jnp = pytest.importorskip("jax.numpy")
    data = {"x": [2**40, 1], "c": jnp.asarray([1.0, 1.0])}
    result = rt.evaluate_batch((x >= 2**39) & (c > 0), data, [0.0, 1.0]).to_host()
    assert np.asarray(result.truth["rule"]).tolist() == [[1, 0]]


def test_a_repeated_time_is_refused():
    rule = rt.sequence(x > 0, c > 0)
    data = {"x": [-1, 1, -1, -1], "c": [-1, -1, 1, -1]}
    times = [0.0, 1.0, 1.0, 2.0]
    match = r"the time 1\.0 occurs twice, at positions 1 and 2, keep one reading"
    for grid in (times, np.array(times)):
        with pytest.raises(ValueError, match=match):
            rt.evaluate_batch(rule, data, grid)
    with pytest.raises(ValueError, match=match):
        rt.prepare_clock(times)
    # The live rule uses only the last reading at a time, so it sees no sequence.
    live = rt.sequence(*(Behavior.sampled(times, v) > 0 for v in data.values()))
    assert not live.at(2.0)


def test_a_repeated_resident_time_earns_no_pass():
    jnp = pytest.importorskip("jax.numpy")
    for times, codes in (([0.0, 1.0, 1.0], None), ([0.0, 1.0, 2.0], True)):
        grid = jnp.asarray(times)
        data = {"x": jnp.asarray([1.0, 1.0, 1.0])}
        out = rt.evaluate_batch(x > 0, data, grid).to_host()
        assert out.verdicts["rule"].tolist() == [codes]


def test_a_short_trace_needs_no_repeated_time():
    data = {"x": [[1.0, 1.0, 1.0], [1.0, None, None]]}
    active = [[True, True, True], [True, False, False]]
    out = rt.evaluate_batch(x > 0, data, [0.0, 1.0, 2.0], active=active)
    assert out.overall_verdict.tolist() == [True, True]


# Boolean readings as values


def test_boolean_equality_keeps_known_evidence():
    signal, data = flag, {"flag": [True, False, None], "other": [True, True, True]}
    t = [0.0, 1.0, 2.0]
    expected = {
        "eq true": (signal.eq(True), [1, 0, -1]),
        "ne false": (signal.ne(False), [1, 0, -1]),
        "eq signal": (signal.eq(other), [1, 0, -1]),
        "ne signal": (signal.ne(other), [0, 1, -1]),
        "eq one": (signal.eq(1), [1, 0, -1]),
        "eq two": (signal.eq(2), [0, 0, -1]),
        "at least zero": (signal >= 0, [1, 1, -1]),
        "at least one": (signal >= 1, [1, 0, -1]),
    }
    for name, (rule, codes) in expected.items():
        assert verdicts(rule, data, t) == [codes], name


@pytest.mark.parametrize("backend", BACKENDS)
def test_boolean_equality_agrees_on_every_backend(backend):
    data = {"flag": [True, False], "x": [1.0, 1.0]}
    for rule, codes in (
        (flag.eq(True), [1, 0]),
        (flag.eq(x > 0), [1, 0]),
        ((x > 0).ne(flag), [0, 1]),
        (flag.eq(x), [1, 0]),
    ):
        assert verdicts(rule, data, [0.0, 1.0], backend) == [codes]


def test_boolean_values_agree_with_the_live_rule():
    times, values = [0.0, 1.0], [True, False]
    rules = (
        lambda s: s.eq(True),
        lambda s: s.ne(True),
        lambda s: s.eq(1),
        lambda s: s >= 0,
        lambda s: s.margin_above(1) >= 0,
        lambda s: (s * 2).eq(2),
        lambda s: (s * 2) >= 0,
        lambda s: (s + 1).eq(2),
    )
    for i, rule in enumerate(rules):
        live = rule(Behavior.sampled(times, values))
        expected = [[int(live.at(t)) for t in times]]
        assert verdicts(rule(flag), {"flag": values}, times) == expected, i


# Each entry gives flags. Each use below needs their value as a number.
FLAGS = {
    "reading": lambda s: s,
    "not": lambda s: ~s,
    "prev": lambda s: s.prev(True),
    "on": lambda s: s.on(T5),
    "always": rt.always,
    "eventually": rt.eventually,
    "running_max": lambda s: s.running_max(),
    "running_min": lambda s: s.running_min(),
    "sustained": lambda s: s.sustained_for(1.0),
    "once": lambda s: rt.once_within(s, 1.0),
    "latch": lambda s: s.latch(),
    "since": lambda s: rt.since(s, s),
    "minimum": lambda s: s.minimum(s),
    "implies": lambda s: rt.implies(s, s),
    "between": lambda s: s.between(0, 10),
    "not between": lambda s: ~s.between(1, 10),
    "always between": lambda s: rt.always(s.between(1, 10)),
}
USES = {
    "eq": lambda s: s.eq(True),
    "ne": lambda s: s.ne(1),
    "at least 0": lambda s: s >= 0,
    "at least 2": lambda s: s >= 2,
    "at most 0": lambda s: s <= 0,
    "sum": lambda s: (s + s) >= 2,
    "neg": lambda s: -s >= 0,
    "abs": lambda s: abs(s) >= 1,
    "above": lambda s: s.margin_above(2) >= 0,
    "below": lambda s: s.margin_below(0) >= 0,
    "band": lambda s: s.band_margin(1, 1) >= 0,
    "between": lambda s: s.between(1, 1),
    "minimum": lambda s: (s * 1).minimum(5) >= 3,
    "minimum value": lambda s: (s * 1).minimum(5).eq(5),
    "maximum": lambda s: (s * 1).maximum(-5) <= -3,
    "minimum constant": lambda s: (s * 1).minimum(constant(5.0)) >= 3,
    "maximum constant": lambda s: (s * 1).maximum(constant(-5.0)) <= -3,
    "itself": lambda s: s.eq(s),
}
T5 = [0.0, 1.0, 2.0, 3.0, 4.0]
constant = Behavior.constant


@pytest.mark.parametrize("source", FLAGS)
def test_a_flag_has_the_same_value_as_in_the_live_rule(source):
    signal = x if "between" in source else rt.input_signal("s", dtype=bool)
    for values in ([True] * 5, [False] * 5, [True, False, False, True, True]):
        if "between" in source:
            values = [5.0 if v else -3.0 for v in values]
        live = FLAGS[source](Behavior.sampled(T5, values))
        rules = {name: use(FLAGS[source](signal)) for name, use in USES.items()}
        out = rt.evaluate_batch(rules, {signal.expr.params["source"]: values}, T5)
        for name, use in USES.items():
            rule = use(live)
            expected = [int(rule.at(t)) for t in T5]
            assert out.truth[name][0].tolist() == expected, (name, values)


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_flag_never_exceeds_a_number(backend):
    for rule in (
        (flag * 1).minimum(5) >= 3,
        flag.running_max().margin_above(2) >= 0,
        flag.prev(False).margin_above(2) >= 0,
        x.between(0, 10).eq(False),
    ):
        data = {"flag": [True, True], "x": [0.0, 0.0]}
        assert verdicts(rule, data, [0.0, 1.0], backend) == [[0, 0]]


def test_a_scaled_flag_is_a_number():
    for rule in (2 * flag, flag * 2, flag + 0, flag / 2, (flag * 1).minimum(5)):
        out = rt.evaluate_batch(rule, {"flag": [True, False]}, [0.0, 1.0])
        assert out.values["rule"][0, 0] > 0
        assert out.values["rule"][0, 1] == 0
        # Zero is a satisfied margin.
        assert out.truth["rule"].tolist() == [[1, 1]]


@pytest.mark.parametrize(
    "raw",
    [
        [True, 3.0, None],
        [True, False, True],
        (np.True_, 0.5, 1.0),
        [[1, 2, 3], [True, 0, 0]],
        [TriBool.TRUE, TriBool.UNKNOWN, None],
        np.array([True, False, True]),
        np.array([1.0, None, True], object),
    ],
)
def test_a_number_signal_refuses_flags(raw):
    with pytest.raises(TypeError, match=r"signal 'x' holds flags.*dtype=bool"):
        rt.evaluate_batch(x >= 0, {"x": raw}, [0.0, 1.0, 2.0])


@pytest.mark.parametrize("backend", ["torch", "jax"])
def test_a_number_signal_refuses_resident_flags(backend):
    signals = {"x": resident(backend, [True, False])}
    with pytest.raises(TypeError, match=r"signal 'x' holds flags.*dtype=bool"):
        rt.evaluate_batch(x >= 0, signals, [0.0, 1.0])


def test_each_leaf_has_a_known_type():
    untyped = Behavior(lambda t: True).on([0.0])
    for leaf, fix in (
        (untyped, "dtype=bool"),
        (rt.input_signal("y", dtype=None), "dtype=bool"),
    ):
        with pytest.raises(TypeError, match=f"no known type.*{fix}"):
            signals = {untyped: [True], "x": [1.0], "y": [1.0]}
            rt.evaluate_batch(leaf & (x >= 0), signals, [0.0])
    with pytest.raises(TypeError, match="operand of & has the type NoneType.*one number"):
        rt.evaluate_batch(constant(None) & (x >= 0), {"x": [1.0]}, [0.0])
    twice = rt.input_signal("x", dtype=bool).minimum(x >= 0)
    with pytest.raises(TypeError, match="'x' is declared as a flag and as a number"):
        rt.evaluate_batch(twice, {"x": [1.0]}, [0.0])
    # The time is a number, so it is no truth value.
    with pytest.raises(TypeError, match="needs flags"):
        rt.evaluate_batch(Behavior.time() & (x >= 0), {"x": [1.0]}, [0.0])
    assert verdicts(Behavior.time() >= 1, {}, [0.0, 1.0]) == [[0, 1]]
    time = Behavior.time()  # the clock gives its values, so it takes no readings
    with pytest.raises(TypeError, match="no known type"):
        rt.evaluate_batch(time >= 1, {time: [1.0, 1.0]}, [0.0, 1.0])


def test_the_size_of_a_missing_reading_is_unknown():
    assert verdicts(abs(x) >= 0, {"x": [1.0, None]}, [0.0, 1.0]) == [[1, -1]]


SMALL = ["int8", "int16", "uint8", "uint16", "uint32", "uint64"]


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("dtype", [*SMALL, "int32", "int64"])
def test_resident_integers_are_read_or_refused(backend, dtype):
    data = resident(backend, [0, 1, 2], dtype)
    times = [0.0, 1.0, 2.0]
    if dtype in SMALL:
        for rule in (x > 0, x.margin_above(5) >= 0, x * 0.5 >= 2.5):
            with pytest.raises(TypeError, match=r"'x' has the type.*int64 or float"):
                rt.evaluate_batch(rule, {"x": data}, times)
        numbers = resident(backend, [0, 1, 1], dtype)
        with pytest.raises(TypeError, match="'flag' holds numbers.*x != 0"):
            rt.evaluate_batch(flag, {"flag": numbers}, times)
    else:
        assert verdicts(x > 0, {"x": data}, times, backend) == [[0, 1, 1]]


def test_an_integer_array_in_a_list_is_exact():
    with pytest.raises(ValueError, match="integer"):
        rt.evaluate_batch(x <= 2**53, {"x": [np.array(2**53 + 1), None]}, [0.0, 1.0])


def test_an_overflow_is_not_a_true_flag():
    big = 1.7e308
    assert verdicts((x + x).eq(True), {"x": [big]}, [0.0]) != [[1]]


CALCULATIONS = {
    "sub": lambda x: x - 5 >= 0,
    "reflected sub": lambda x: 5 - x >= 0,
    "add": lambda x: x + 250 >= 5,
    "mul": lambda x: x * 100 >= 300,
    "neg": lambda x: -x <= 0,
    "abs": lambda x: abs(x) >= 0,
    "past": lambda x: x - x.prev() >= 0,
    "window": lambda x: rt.always(x.running_max() - 5 >= 0, within=0.1),
    "flag": lambda x: x - (x >= 5) >= 0,
}


@pytest.mark.parametrize("rule", CALCULATIONS.values(), ids=CALCULATIONS)
@pytest.mark.parametrize("dtype", SMALL)
def test_a_calculation_that_can_wrap_is_refused_by_its_type(rule, dtype):
    # The first reading passes in each type, so only the type can decide.
    signal, times = np.array([[3, 7, 0]], dtype), [0.0, 0.1, 0.2]
    for name, samples in (("x", signal), ("x", signal[0])):
        with pytest.raises(TypeError, match="int64 or float"):
            rt.evaluate_batch(rule(rt.input_signal(name)), {name: samples}, times)
    wide = rt.evaluate_batch(
        rule(rt.input_signal("x")), {"x": signal.astype(np.int64)}, times
    )
    exact = rt.evaluate_batch(
        rule(rt.input_signal("x")), {"x": signal.astype(float)}, times
    )
    assert np.array_equal(wide.truth["rule"], exact.truth["rule"])


FLAG = rt.input_signal("q", dtype=bool)
# Each rule adds a flag to a small integer. The flag comes from another operator.
WITH_FLAG = {
    "not": lambda x, q: x + ~q >= 1,
    "and": lambda x, q: x - (q & q) >= 0,
    "or": lambda x, q: x + (q | q) >= 1,
    "set": lambda x, q: x + x.is_set() >= 1,
    "missing": lambda x, q: x - x.is_missing() >= 0,
    "latch": lambda x, q: x + q.latch() >= 1,
    "held": lambda x, q: x + q.held_for(0.1) >= 1,
    "since": lambda x, q: x + rt.since(q, q) >= 1,
}


@pytest.mark.parametrize("rule", WITH_FLAG.values(), ids=WITH_FLAG)
def test_a_flag_operator_does_not_hide_a_small_integer(rule):
    signals = {"x": np.array([[255, 0]], np.uint8), "q": np.array([[True, False]])}
    with pytest.raises(TypeError, match="int64 or float"):
        rt.evaluate_batch(rule(x, FLAG), signals, [0.0, 0.1])


def test_flags_can_be_counted():
    lanes = np.array([[True, True], [False, True]])
    for count in (FLAG + FLAG >= 2, FLAG * 1 + FLAG * 1 >= 2):
        assert verdicts(count, {"q": lanes}, [0.0, 0.1]) == [[1, 1], [0, 1]]
    assert verdicts(FLAG + FLAG >= 2, {"q": lanes[1]}, [0.0, 0.1]) == [[0, 1]]
    assert verdicts(FLAG + FLAG >= 2, {"q": [False, None]}, [0.0, 0.1]) == [[0, -1]]


@pytest.mark.parametrize(
    ("first", "fix"),
    [(0, "False"), (1.0, "True"), (np.int64(1), "True"), (-2.0, "True.*False")],
)
def test_the_first_value_of_prev_has_the_type_of_the_signal(first, fix):
    for use in (lambda s: s, lambda s: s.running_min() >= 0, lambda s: s & True):
        with pytest.raises(TypeError, match=rf"write prev\({fix}\)"):
            rt.evaluate_batch(use(FLAG.prev(first)), {"q": [True]}, [0.0])
    with pytest.raises(TypeError, match=rf"write prev\({float(first > 0)}\)"):
        rt.evaluate_batch(x.prev(first > 0) >= 0, {"x": [1.0]}, [0.0])
    assert verdicts(x.prev(first) >= 0, {"x": [1.0]}, [0.0]) == [[int(first >= 0)]]


@pytest.mark.parametrize("first", [True, False, None, float("nan")])
def test_a_fold_of_a_previous_flag_agrees_with_the_live_rule(first):
    samples = [[a, b, c] for a in (False, True) for b in (False, True) for c in (False, True)]
    for fold in ("running_min", "running_max"):
        rule = getattr(FLAG.prev(first), fold)() >= 1
        got = verdicts(rule, {"q": np.array(samples)}, [0.0, 1.0, 2.0])
        for row, expected in zip(samples, got, strict=True):
            live = getattr(Behavior.sampled([0.0, 1.0, 2.0], row).prev(first), fold)() >= 1
            values = [live.at(t) for t in (0.0, 1.0, 2.0)]
            values = [-1 if v is None else int(v) for v in values]
            if first is None or first != first:
                # A live extreme skips a gap, and a batch check does not guess it.
                values = [-1 if b == -1 else v for v, b in zip(values, expected, strict=True)]
            assert values == expected


@pytest.mark.parametrize("name", ["is_set", "is_missing"])
def test_a_batch_tests_the_presence_of_a_signal_only(name):
    for value in (x + 1, x.prev(), x.window_max(1.0), x.running_min(), rt.always(flag)):
        with pytest.raises(TypeError, match=rf"{name}\(\) tests a signal.*x\.{name}\(\)"):
            rt.evaluate_batch(getattr(value, name)(), {"x": [1.0], "flag": [1]}, [0.0])


def test_a_rate_passes_on_complete_readings():
    def advised(s):
        return (Behavior.time() <= T5[0]) | (abs(s - s.prev()) <= 0.5)

    with pytest.raises(TypeError, match=r"x\.is_missing\(\)\.prev\(True\) for x\.prev\(\)"):
        rt.evaluate_batch(x.prev().is_missing(), {"x": [1.0]}, [0.0])
    for values in ([5.0, 5.5, 5.0], [5.0, 5.5, 6.5], [5.0, None, 6.5]):
        live = advised(Behavior.sampled(T5[:3], values))
        got = verdicts(advised(x), {"x": values}, T5[:3])
        if None in values:
            assert got == [[1, -1, -1]]
        else:
            assert got == [[int(live.at(t)) for t in T5[:3]]]
    # A lost first reading could be far away, so the second step is unknown.
    assert verdicts(advised(x), {"x": [None, 5.0, 5.0]}, T5[:3]) == [[1, -1, 1]]


@pytest.mark.parametrize("backend", BACKENDS)
def test_the_presence_of_a_reading_is_exact(backend):
    pytest.importorskip(backend)
    times, values = [0.0, 1.0, 2.0], [1.0, None, 2.0]
    sampled = Behavior.sampled(times, values)
    rules = {"set": x.is_set(), "missing": x.is_missing(), "sampled": sampled.is_set()}
    out = rt.evaluate_batch(rules, {"x": values}, times, backend=backend)
    truth = {name: codes.tolist() for name, codes in out.to_host().truth.items()}
    assert truth == {"set": [[1, 0, 1]], "missing": [[0, 1, 0]], "sampled": [[1, 0, 1]]}


y = rt.input_signal("y")


def test_a_list_keeps_its_numbers_on_pytorch():
    torch = pytest.importorskip("torch")
    big = [16777217, 0.5]
    for name, samples, rule in (("a", [0.1], x > 0.1), ("b", big, x > 16777216)):
        got = rt.evaluate_batch(rule, {"x": samples}, T5[: len(samples)], backend="torch")
        exact = rt.evaluate_batch(rule, {"x": np.array(samples)}, T5[: len(samples)])
        assert got.to_host().truth["rule"].tolist() == exact.truth["rule"].tolist(), name
    mixed = rt.evaluate_batch(x > y, {"x": [0.1], "y": torch.tensor([0.1]).double()}, [0.0])
    assert mixed.to_host().truth["rule"].tolist() == [[0]]


@pytest.mark.parametrize("samples", [np.array([1j]), [1j], np.array([1j, None])])
def test_a_complex_reading_is_refused(samples):
    with pytest.raises(TypeError):
        rt.evaluate_batch(x >= 0, {"x": samples}, T5[: len(samples)])


@pytest.mark.parametrize("other", [[5, None], np.array([5, 5], object), [np.int64(5), None]])
def test_a_gap_does_not_hide_a_small_integer(other):
    small = np.array([[3, 3]], np.uint8)
    with pytest.raises(TypeError, match="int64 or float"):
        rt.evaluate_batch(x - y >= 0, {"x": small, "y": other}, [0.0, 1.0])
    for first in (np.uint8(3), np.array([3], np.uint8)):
        with pytest.raises(TypeError, match=r"initial value of prev\(\) has the type"):
            rule = x.prev(first) - 5 >= 0
            rt.evaluate_batch(rule, {"x": np.array([[9, 9]])}, [0.0, 1.0])


def test_a_list_of_truth_values_is_known():
    values = [TriBool.TRUE, TriBool.FALSE, TriBool.UNKNOWN]
    for samples in (values, [values], np.array(values, object)):
        got = rt.evaluate_batch(FLAG, {"q": samples}, [0.0, 1.0, 2.0])
        assert got.truth["rule"].tolist() == [[1, 0, -1]]


@pytest.mark.parametrize("start", [0.0, 1.7e9])
@pytest.mark.parametrize("make", [list, np.array, lambda v: np.array(v, object)])
@pytest.mark.parametrize("lanes", [False, True])
def test_an_unfinished_dwell_of_plain_numbers_does_not_pass(start, make, lanes):
    values, times = [2.0, 1.0, 3.0, 0.5], [start + k for k in range(4)]
    live = Behavior.sampled(times, values).sustained_for(2.0) >= 0
    signal = make([values, values] if lanes else values)
    rule = rt.input_signal("x").sustained_for(2.0) >= 0
    truth = rt.evaluate_batch(rule, {"x": signal}, times).truth["rule"]
    assert [live.at(t) for t in times] == [False, False, True, True]
    assert np.asarray(truth).tolist() == [[0, 0, 1, 1]] * (2 if lanes else 1)


def test_a_list_of_three_valued_flags_can_be_counted():
    flags = [TriBool.TRUE, TriBool.FALSE, TriBool.UNKNOWN]
    assert verdicts_of(flag * 2 >= 1, flags, "flag") == [[1, 0, -1]]


@pytest.mark.parametrize("backend", BACKENDS)
def test_an_unfinished_dwell_is_known_inside_a_comparison(backend):
    values, times = [2.0, 1.0, 3.0, 0.5], [0.0, 1.0, 2.0, 3.0]
    rules = {
        "ne": lambda s: s != 0.5,
        "eq": lambda s: s == 0.5,
        "lt": lambda s: s < 0.5,
        "sum": lambda s: s + 1 < 0.5,
        "abs": lambda s: abs(s) > 2,
        "divided": lambda s: s / Behavior.sampled(times, values) < 0,
        "between": lambda s: s.between(0.0, 1.0),
        "worst": lambda s: s.running_min() < 0.5,
        "latch": lambda s: (s != 0.5).latch(),
        "reset": lambda s: (s >= 0.75).latch(reset=s < 0.75),
    }
    for name, make in rules.items():
        behavior = make(Behavior.sampled(times, values).sustained_for(2.0))
        live = [int(behavior.at(t)) for t in times]
        got = verdicts(make(x.sustained_for(2.0)), {"x": values}, times, backend)
        assert got == [live], name


def test_a_rule_does_not_mix_flags_and_numbers():
    signals, times = {"x": [1.0, 2.0], "flag": [True, False]}, [0.0, 1.0]
    for rule in (flag.minimum(x), x.maximum(flag), flag.minimum(5)):
        with pytest.raises(TypeError, match="Compare the number first"):
            rt.evaluate_batch(rule, signals, times)


@pytest.mark.parametrize("window", ["window_min", "window_max", "sustained_for"])
def test_a_live_window_does_not_mix_flags_and_numbers(window):
    times = [0.0, 1.0]
    mixed = Behavior(lambda t: 0.5 if t else True).on(times)
    rule = getattr(mixed, window)(1.0)
    rule.at(0.0)
    with pytest.raises(TypeError, match="only flags or only numbers"):
        rule.at(1.0)


@pytest.mark.parametrize("last", [None, float("nan"), True])
def test_an_unfinished_dwell_of_flags_is_false_at_a_gap(last):
    values, times = [False, True, last], [0.0, 1.0, 2.0]
    dwell = Behavior.sampled(times, values).sustained_for(5.0)
    assert [dwell.at(t) for t in times] == [False] * 3
    rule = FLAG.sustained_for(5.0) >= 0
    assert verdicts(rule, {"q": np.array(values, object)}, times) == [[1, 1, 1]]


@pytest.mark.parametrize("gap", [np.ma.masked, np.ma.array(True, mask=True)])
def test_a_masked_cell_does_not_make_a_number_column_a_flag_column(gap):
    for column in ([gap, None, -1.0], np.array([gap, None, -1.0, 0], object)[:-1]):
        for rule in (x >= 0, x.sustained_for(0.0) >= 0, x.minimum(x) >= -0.5):
            truth = verdicts_of(rule, column)
            assert truth == [[-1, -1, 0]]


def verdicts_of(rule, column, name="x"):
    times = [float(k) for k in range(len(column))]
    return rt.evaluate_batch(rule, {name: column}, times).truth["rule"].tolist()


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("operator", [rt.since, rt.sustained_until])
def test_an_operator_on_two_flag_signals_gives_a_flag(backend, operator):
    times = [0.0, 1.0, 2.0]
    pairs = list(product(product([False, True], repeat=3), repeat=2))
    signals = {"flag": [p for p, _ in pairs], "other": [q for _, q in pairs]}
    for use in (lambda v: v >= 0, lambda v: v < 0, lambda v: ~(v >= 0.5)):
        live = [
            use(operator(*(Behavior.sampled(times, v) for v in pair)))
            for pair in pairs
        ]
        got = verdicts(use(operator(flag, other)), signals, times, backend)
        assert got == [[int(rule.at(t)) for t in times] for rule in live]
