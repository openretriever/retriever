# SPDX-License-Identifier: Apache-2.0
"""A batch and each new operator refuse a number where they need a flag."""

from itertools import product

import numpy as np
import pytest

import retriever.temporal as rt
from retriever import Behavior
from retriever.rt.step import step_program

TIMES = [0.0, 1.0, 2.0]
# Every combination of sign, either signed zero, and missing, at every tick.
ROWS = np.array(list(product([-1.0, -0.0, 0.0, 1.0, np.nan], repeat=3)))
LOGIC = {
    "and": lambda x: x & True,
    "and_right": lambda x: True & x,
    "or": lambda x: x | False,
    "or_right": lambda x: False | x,
    "not": lambda x: ~x,
    "held_for": lambda x: x.held_for(1),
    "latch": lambda x: x.latch(),
    "reset": lambda x: x.ne(x).latch(reset=x),
    "first_stage": lambda x: rt.sequence(x, x.eq(x)),
    "later_stage": lambda x: rt.sequence(x.eq(x), x),
    "always": rt.always,
    "always_within": lambda x: rt.always(x, within=1),
}
# These refuse a number when the rule is written.
FLAGS_ONLY = {
    "eventually": rt.eventually,
    "eventually within": lambda x: rt.eventually(x, within=1),
    "once_within": lambda x: rt.once_within(x, 1),
    "in_order": lambda x: rt.in_order(x, x.eq(x)),
    "in_order later": lambda x: rt.in_order(x.eq(x), x),
    "implies": lambda x: rt.implies(x, x.eq(x)),
    "implies right": lambda x: x.eq(x) >> x,
    "since": lambda x: rt.since(x, x.eq(x)),
    "since right": lambda x: rt.since(x.eq(x), x),
    "sustained_until": lambda x: rt.sustained_until(x, x.eq(x)),
    "sustained_until right": lambda x: rt.sustained_until(x.eq(x), x, within=1),
    "first": lambda x: rt.first(x) < rt.first(x.eq(x)),
    "first right": lambda x: rt.first_before(x.eq(x), x),
}
# These read a gap as False in a live rule. A batch leaves the result open.
SKIP_GAPS = {"held_for", "latch", "reset", "first_stage", "later_stage"}
HINT = r"m >= 0.*x\.ne\(0\)"


@pytest.mark.parametrize("name", FLAGS_ONLY)
def test_a_new_operator_refuses_numbers(name):
    apply, operator = FLAGS_ONLY[name], name.split()[0]
    numbers = Behavior.sampled(TIMES, [1, 0, 1])
    for x in (numbers, numbers.running_min(), Behavior.constant(0.5)):
        with pytest.raises(TypeError, match=rf"{operator} needs flags.*{HINT}"):
            apply(x)
    with pytest.raises(TypeError, match=rf"{operator} .*signal 'x'.*dtype=bool"):
        apply(rt.input_signal("x"))
    # The type of a function shows only in its samples.
    untyped = Behavior(lambda t: 0.5 if t else True).on(TIMES)
    rule = apply(untyped)
    if operator == "first":
        return  # It has no live samples.
    rule.at(0.0)
    with pytest.raises(TypeError, match=rf"{operator} needs flags"):
        rule.at(1.0)
    gap = apply(Behavior(lambda t: None).on(TIMES))
    flags = apply(Behavior.sampled(TIMES, np.ma.array([True] * 3, mask=True)))
    assert [gap.at(t) for t in TIMES] == [flags.at(t) for t in TIMES]


def test_until_refuses_numbers():
    x = rt.input_signal("x")
    for write in (lambda: rt.until(x, x >= 0), lambda: rt.until(x >= 0, x)):
        with pytest.raises(TypeError, match=rf"until needs flags.*'x'.*{HINT}"):
            write()


@pytest.mark.parametrize("name", LOGIC)
def test_a_batch_refuses_numbers_that_a_live_rule_reads_as_true_or_false(name):
    apply = LOGIC[name]
    speed = Behavior.sampled(TIMES, [3.0] * 3)
    flags = Behavior.sampled(TIMES, [1, 0, 1])
    for x in (flags, speed.margin_below(1), speed.running_min()):
        with pytest.raises(TypeError, match=HINT):
            rt.evaluate_batch(apply(x), {}, TIMES)
        # The live rule reads the number as x.ne(0) does.
        live = [repr(apply(x).at(t)) for t in TIMES]
        assert live == [repr(apply(x.ne(0)).at(t)) for t in TIMES]
    raw = rt.input_signal("x")
    for x, hint in ((raw, "signal 'x'.*dtype=bool"), (raw.margin_below(1), HINT)):
        with pytest.raises(TypeError, match=hint):
            rt.evaluate_batch(apply(x), {"x": [1.0, 0.0, 1.0]}, TIMES)
    for rule in (apply(raw.ne(0)), apply(raw >= 0)):
        rt.evaluate_batch(rule, {"x": [1.0, 0.0, 1.0]}, TIMES)


@pytest.mark.parametrize("backend", ["numpy", "torch", "jax"])
@pytest.mark.parametrize("name", LOGIC | FLAGS_ONLY)
def test_a_batch_checks_an_opaque_source_before_use(name, backend):
    pytest.importorskip(backend)
    source = Behavior(lambda t: True, dtype=bool).on(TIMES)
    rule = (LOGIC | FLAGS_ONLY)[name](source)
    for samples in ([[-2.0] * 3], [0, 1, 7], [1, 1, 0], [np.nan, 1.0, 0.0]):
        with pytest.raises(TypeError, match="a bound signal holds numbers.*x != 0"):
            rt.evaluate_batch(rule, {source: samples}, TIMES, backend=backend)
    for samples in ([True, True, False], [np.nan, True, False], [None] * 3):
        got = rt.evaluate_batch(rule, {source: samples}, TIMES, backend=backend)
        assert got.to_host().truth["rule"].shape == (1, 3)


@pytest.mark.parametrize("backend", ["numpy", "torch", "jax"])
def test_sampled_flags_can_have_gaps(backend):
    pytest.importorskip(backend)
    flag = Behavior.sampled(TIMES, [True, None, False])
    predicate = flag & True
    assert [predicate.at(t) for t in TIMES] == [True, None, False]
    rules = {"raw": flag, "predicate": predicate, "previous": flag.prev(False)}
    result = rt.evaluate_batch(rules, {}, TIMES, backend=backend).to_host()
    assert result.truth["raw"].tolist() == [[1, -1, 0]]
    assert result.truth["predicate"].tolist() == [[1, -1, 0]]
    assert result.truth["previous"].tolist() == [[0, 1, -1]]


def assert_same(name, live, batch, complete):
    """A batch gives the live truth, or leaves an operator open after a gap."""
    live = np.where((batch == -1) & ~complete, -1, live) if name in SKIP_GAPS else live
    np.testing.assert_array_equal(live, batch, err_msg=name)


WITHIN = [None, 0.0, 1.0, 1.5]


@pytest.mark.parametrize("within", WITHIN)
def test_always_and_eventually_are_twins(within):
    for values in product([-1.0, 0.0, 2.0, None], repeat=3):
        x = Behavior.sampled(TIMES, values)
        every, some = rt.always(x, within), rt.eventually(x.ne(0), within)
        dual = ~rt.eventually(~x, within)
        assert every.dtype == some.dtype == np.dtype(bool)
        for i, t in enumerate(TIMES):
            start = 0 if within is None else max(0, i - int(within))
            seen = [None if v is None else v != 0 for v in values[start : i + 1]]
            gap = None in seen
            assert every.at(t) is dual.at(t)
            assert every.at(t) is (False if False in seen else None if gap else True)
            assert some.at(t) is (True if True in seen else None if gap else False)


@pytest.mark.parametrize("backend", ["numpy", "torch", "jax"])
@pytest.mark.parametrize("within", WITHIN)
def test_always_and_eventually_agree_with_a_batch(backend, within):
    pytest.importorskip(backend)
    x = rt.input_signal("x")
    for rule in (rt.always, rt.eventually):
        for flag in (lambda v: v.ne(0), lambda v: v >= 0):
            got = rt.evaluate_batch(rule(flag(x), within), {"x": ROWS}, TIMES, backend=backend)
            live = [rule(flag(Behavior.sampled(TIMES, row)), within) for row in ROWS]
            expected = [[code(r.at(t)) for t in TIMES] for r in live]
            assert got.to_host().truth["rule"].tolist() == expected


@pytest.mark.parametrize("backend", ["numpy", "torch"])
def test_compiled_steps_match_batch_for_every_explicit_predicate(backend):
    pytest.importorskip(backend)
    margin = Behavior.sampled(TIMES, [0.0] * 3)
    specs = {
        name: apply(margin >= 0)
        for name, apply in LOGIC.items()
        if name != "always_within"  # step_program cannot compile a window.
    }
    specs["flag"] = margin.ne(0)
    expected = rt.evaluate_batch(specs, {margin: ROWS}, TIMES)
    program = step_program(
        specs, inputs={"m": margin}, schedule="tick", backend=backend
    )
    state = None
    for tick, t in enumerate(TIMES):
        state, out = program.step_batch(
            state, t, {"m": ROWS[:, tick].copy()}, row_ids=list(range(len(ROWS)))
        )
        for name, value in out.items():
            actual = np.where(np.asarray(value.known), np.asarray(value.data), -1)
            complete = ~np.isnan(ROWS).any(axis=1)
            assert_same(name, actual, expected.truth[name][:, tick], complete)


def rules(x):
    m = x.margin_below(0.0)
    other = x.margin_above(0.0)
    result = {name: apply(m >= 0) for name, apply in LOGIC.items()}
    result.update(
        flag=rt.always(x.ne(0)),
        arith_neg=-m,
        left=-1 * m,
        right=m * -1,
        divided=m / -1,
        subtracted=0 - m,
        inverted=~(m >= 0),
        min_margin=m.minimum(-m),
        max_margin=m.maximum(-m),
        dwell=m.sustained_for(1.0),
        window_min=m.window_min(1.0),
        window_max=m.window_max(1.0),
        implies=rt.implies(m >= 0, other >= 0),
        in_order=rt.in_order(m >= 0, other >= 0),
        sustained_until=rt.sustained_until(m >= 0, other >= 0),
        since=rt.since(m >= 0, other >= 0),
        dwell_predicate=m.sustained_for(1.0) >= 0,
        min_predicate=m.window_min(1.0) >= 0,
        max_predicate=m.window_max(1.0) >= 0,
        previous=m.prev(),
        band=x.band_margin(-0.5, 0.5),
        between=x.between(-0.5, 0.5),
        three_stages=rt.in_order(m >= 0, other >= 0, m >= 0),
        bool_always=rt.always(m >= 0),
        bool_eventually=rt.eventually(m >= 0),
        bool_dwell=(m >= 0).sustained_for(1.0),
        bool_window_min=(m >= 0).window_min(1.0),
        bool_window_max=(m >= 0).window_max(1.0),
    )
    return result


def code(value):
    if value is None or np.isnan(value):
        return -1
    if isinstance(value, (bool, np.bool_)):
        return int(value)
    return int(value >= 0)


@pytest.mark.parametrize("backend", ["numpy", "torch", "jax"])
def test_all_three_tick_margin_traces_and_boolean_evidence(backend):
    pytest.importorskip(backend)
    rows = ROWS
    specs = rules(rt.input_signal("x"))
    actual = rt.evaluate_batch(specs, {"x": rows}, TIMES, backend=backend).to_host()
    live = {name: [] for name in specs}
    for row in rows:
        for name, rule in rules(Behavior.sampled(TIMES, row)).items():
            live[name].append([code(rule.at(t)) for t in TIMES])

    complete = ~np.isnan(rows).any(axis=1, keepdims=True)
    for name in specs:
        assert_same(name, np.array(live[name]), actual.truth[name], complete)
    for name in ("arith_neg", "left", "right", "divided", "subtracted"):
        # All five arithmetic operations undo the sign of the zero-centered margin.
        np.testing.assert_array_equal(
            actual.values_lo[name], np.where(np.isnan(rows), -np.inf, rows)
        )
        np.testing.assert_array_equal(
            actual.values_hi[name], np.where(np.isnan(rows), np.inf, rows)
        )
        assert (actual.truth[name][rows == 0] == 1).all()
    assert (actual.truth["inverted"][rows == 0] == 0).all()


def test_negative_scaling_reverses_partial_interval_endpoints():
    m = rt.input_signal("x").running_min()
    rules = {"neg": -m, "mul": m * -2, "div": m / -0.5}
    result = rt.evaluate_batch(rules, {"x": [[np.nan, 0.0, -2.0]]}, TIMES)
    for name, final in (("neg", 2), ("mul", 4), ("div", 4)):
        assert result.values_lo[name].tolist() == [[-np.inf, 0.0, final]]
        assert result.values_hi[name].tolist() == [[np.inf] * 3]
        assert result.truth[name].tolist() == [[-1, 1, 1]]
