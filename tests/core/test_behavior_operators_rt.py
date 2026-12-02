"""Behavior operators at one time: arithmetic, comparisons, three-valued logic,
indexing, reductions, between, stack, missing values, schedules and expression
structure."""

from __future__ import annotations

import warnings

import pytest

np = pytest.importorskip("numpy")

from retriever.flow.types import Behavior, StreamExpr, TimedBuffer  # noqa: E402

MA = np.ma


def const(v):
    return Behavior.constant(v)


def stream(*events):
    return TimedBuffer(list(events))


# ---------------------------------------------------------------------------
# Construction stays backward compatible
# ---------------------------------------------------------------------------


def test_top_level_import_and_existing_paths():
    import retriever
    import retriever.rt as rt
    from retriever import Behavior as TopBehavior, EventStream as TopEventStream
    from retriever.flow.types import EventStream as FlowEventStream

    assert TopBehavior is Behavior
    assert TopEventStream is FlowEventStream
    assert rt.Behavior is Behavior and rt.EventStream is FlowEventStream
    assert "Behavior" in retriever.__all__ and "EventStream" in retriever.__all__


def test_positional_construction_and_sample_field_unchanged():
    b = Behavior(lambda t: 2 * t)
    assert b.sample(3.0) == 6.0
    assert b.at(3.0) == 6.0
    assert b.at_time(3.0) == 6.0
    assert b.schedule is None
    assert b.expr is None


def test_hash_is_identity_and_bool_raises():
    a = Behavior(lambda t: 1)
    b = Behavior(lambda t: 1)
    assert hash(a) != hash(b) or a is not b
    assert {a: 1, b: 2}[a] == 1
    with pytest.raises(TypeError, match="no single truth value"):
        bool(a)
    with pytest.raises(TypeError, match="no single truth value"):
        if a > 0:
            pass
    with pytest.raises(TypeError, match="not iterable"):
        list(a)


def test_list_membership_raises_and_identity_lookups_work():
    a, b = const(1), const(2)
    # `==` returns a Behavior, so a list search that reaches another element raises
    with pytest.raises(TypeError, match="no single truth value"):
        b in [a, b]
    with pytest.raises(TypeError, match="no single truth value"):
        [a, b].index(b)
    with pytest.raises(TypeError, match="no single truth value"):
        [a, b].remove(b)
    # Python checks identity before `==`, so a search that meets the object first finds it
    assert a in [a, b] and [a, b].index(a) == 0
    # dicts and sets are keyed by identity
    assert {a: "a", b: "b"}[b] == "b"
    assert b in {a, b} and len({a, b, a}) == 2
    assert any(x is b for x in [a, b])


# ---------------------------------------------------------------------------
# Arithmetic and comparisons
# ---------------------------------------------------------------------------


def test_arithmetic_on_scalars_with_reflected_forms():
    x = Behavior.time()
    assert (x + 1).at(2.0) == 3.0
    assert (1 + x).at(2.0) == 3.0
    assert (x - 1).at(2.0) == 1.0
    assert (10 - x).at(2.0) == 8.0
    assert (x * 3).at(2.0) == 6.0
    assert (3 * x).at(2.0) == 6.0
    assert (x / 4).at(2.0) == 0.5
    assert (1 / x).at(2.0) == 0.5
    assert (-x).at(2.0) == -2.0
    assert abs(-x).at(2.0) == 2.0
    assert (x + x).at(1.5) == 3.0


def test_arithmetic_returns_python_scalars():
    x = const(np.float64(2.0))
    assert type((x + 1).at(0.0)) is float
    assert type((x > 1).at(0.0)) is bool


def test_arithmetic_and_comparison_on_arrays_both_sides():
    v = const(np.array([1.0, 2.0, 3.0]))
    arr = np.array([10.0, 20.0, 30.0])
    np.testing.assert_array_equal((v + arr).at(0), [11.0, 22.0, 33.0])
    np.testing.assert_array_equal((arr + v).at(0), [11.0, 22.0, 33.0])
    np.testing.assert_array_equal((arr - v).at(0), [9.0, 18.0, 27.0])
    np.testing.assert_array_equal((arr * v).at(0), [10.0, 40.0, 90.0])
    np.testing.assert_array_equal((arr / v).at(0), [10.0, 10.0, 10.0])
    np.testing.assert_array_equal((v < 2).at(0), [True, False, False])
    np.testing.assert_array_equal((v <= 2).at(0), [True, True, False])
    np.testing.assert_array_equal((v > 2).at(0), [False, False, True])
    np.testing.assert_array_equal((v >= 2).at(0), [False, True, True])
    np.testing.assert_array_equal((v == 2).at(0), [False, True, False])
    np.testing.assert_array_equal((v != 2).at(0), [True, False, True])
    np.testing.assert_array_equal((arr > v).at(0), [True, True, True])
    np.testing.assert_array_equal((2 < v).at(0), [False, False, True])


def test_list_values_are_elementwise():
    v = const([1, 2, 3])
    np.testing.assert_array_equal((v * 2).at(0), [2, 4, 6])


def test_arithmetic_and_comparison_missing_in_missing_out():
    m = const(None)
    x = const(2.0)
    assert (m + 1).at(0) is None
    assert (1 + m).at(0) is None
    assert (x * m).at(0) is None
    assert (-m).at(0) is None
    assert (m < 1).at(0) is None
    assert (m == None).at(0) is None  # noqa: E711
    arr = const(MA.array([1.0, 2.0, 3.0], mask=[False, True, False]))
    res = (arr + 1).at(0)
    assert isinstance(res, MA.MaskedArray)
    assert list(MA.getmaskarray(res)) == [False, True, False]
    assert res[0] == 2.0 and res[2] == 4.0
    cmp = (arr > 1.5).at(0)
    assert list(MA.getmaskarray(cmp)) == [False, True, False]
    assert cmp[0] is np.False_ or cmp[0] == False  # noqa: E712
    # None elements in a list become masked elements
    lst = (const([1.0, None, 3.0]) * 2).at(0)
    assert list(MA.getmaskarray(lst)) == [False, True, False]


# ---------------------------------------------------------------------------
# Three-valued logic
# ---------------------------------------------------------------------------

T, F, M = True, False, None


@pytest.mark.parametrize(
    "a,b,expected",
    [
        (T, T, T), (T, F, F), (T, M, M),
        (F, T, F), (F, F, F), (F, M, F),
        (M, T, M), (M, F, F), (M, M, M),
    ],
)
def test_and_truth_table_scalars(a, b, expected):
    assert (const(a) & const(b)).at(0) is expected
    assert (const(a) & b).at(0) is expected
    assert (a & const(b)).at(0) is expected


@pytest.mark.parametrize(
    "a,b,expected",
    [
        (T, T, T), (T, F, T), (T, M, T),
        (F, T, T), (F, F, F), (F, M, M),
        (M, T, T), (M, F, M), (M, M, M),
    ],
)
def test_or_truth_table_scalars(a, b, expected):
    assert (const(a) | const(b)).at(0) is expected
    assert (const(a) | b).at(0) is expected


@pytest.mark.parametrize("a,expected", [(T, F), (F, T), (M, M)])
def test_not_truth_table_scalars(a, expected):
    assert (~const(a)).at(0) is expected


def test_reflected_boolean_with_python_bool():
    x = const(True)
    assert (False | x).at(0) is True
    assert (True & x).at(0) is True
    assert (False & x).at(0) is False


def _masked_bools(values):
    data = [bool(v) if v is not None else False for v in values]
    mask = [v is None for v in values]
    return MA.array(data, mask=mask)


def _as_list(res):
    if isinstance(res, MA.MaskedArray):
        return [None if m else bool(v) for v, m in zip(res.data, MA.getmaskarray(res))]
    return [bool(v) for v in res]


def test_truth_tables_on_arrays():
    a_vals = [T, T, T, F, F, F, M, M, M]
    b_vals = [T, F, M, T, F, M, T, F, M]
    a = const(_masked_bools(a_vals))
    b = const(_masked_bools(b_vals))
    assert _as_list((a & b).at(0)) == [T, F, M, F, F, F, M, F, M]
    assert _as_list((a | b).at(0)) == [T, T, T, T, F, M, T, M, M]
    assert _as_list((~a).at(0)) == [F, F, F, T, T, T, M, M, M]


def test_boolean_on_plain_bool_arrays_returns_plain_array():
    a = const(np.array([True, False, True]))
    b = const(np.array([True, True, False]))
    res = (a & b).at(0)
    assert type(res) is np.ndarray
    np.testing.assert_array_equal(res, [True, False, False])
    np.testing.assert_array_equal((a | b).at(0), [True, True, True])
    np.testing.assert_array_equal((~a).at(0), [False, True, False])


# ---------------------------------------------------------------------------
# Indexing and masks
# ---------------------------------------------------------------------------


def test_index_int_slice_and_key():
    v = const(np.array([5.0, 6.0, 7.0]))
    assert v[1].at(0) == 6.0
    np.testing.assert_array_equal(v[1:].at(0), [6.0, 7.0])
    d = const({"temperature": 21.5})
    assert d["temperature"].at(0) == 21.5
    # a plain tuple keeps its element types under an int key
    assert const((True, 3.0))[0].at(0) is True


def test_mask_indexing_with_a_mask_that_changes_over_time():
    values = Behavior.hold(
        np.array([0.0, 0.0, 0.0]),
        stream((1.0, np.array([1.0, 2.0, 3.0])), (2.0, np.array([4.0, 5.0, 6.0]))),
    )
    masks = Behavior.hold(
        np.array([False, False, False]),
        stream((1.0, np.array([True, False, True])), (2.0, np.array([False, True, False]))),
    )
    picked = values[masks]
    np.testing.assert_array_equal(picked.at(0.5), [])
    np.testing.assert_array_equal(picked.at(1.0), [1.0, 3.0])
    np.testing.assert_array_equal(picked.at(2.5), [5.0])
    assert picked.sum().at(1.0) == 4.0
    assert picked.sum().at(2.0) == 5.0
    # comparison-built mask on the same behavior
    big = values[values > 1.5]
    np.testing.assert_array_equal(big.at(1.0), [2.0, 3.0])
    np.testing.assert_array_equal(big.at(2.0), [4.0, 5.0, 6.0])


def test_mask_with_missing_element_gives_missing():
    v = const(np.array([1.0, 2.0]))
    mask = const(MA.array([True, False], mask=[False, True]))
    assert v[mask].at(0) is None
    assert const(None)[0].at(0) is None


def test_masked_element_index_is_missing():
    v = const(MA.array([1.0, 2.0], mask=[False, True]))
    assert v[1].at(0) is None
    assert v[0].at(0) == 1.0


# ---------------------------------------------------------------------------
# Reductions
# ---------------------------------------------------------------------------


def test_reductions_on_arrays():
    v = const(np.array([3.0, 4.0]))
    assert v.sum().at(0) == 7.0
    assert v.max().at(0) == 4.0
    assert v.min().at(0) == 3.0
    assert v.mean().at(0) == 3.5
    assert v.norm().at(0) == 5.0
    b = const(np.array([True, False]))
    assert b.all().at(0) is False
    assert b.any().at(0) is True
    assert const(np.array([True, True])).all().at(0) is True
    assert const(np.array([False, False])).any().at(0) is False


def test_reductions_on_empty_arrays():
    e = const(np.array([]))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert e.all().at(0) is True
        assert e.any().at(0) is False
        assert e.sum().at(0) == 0
        assert np.isnan(e.max().at(0))
        assert np.isnan(e.min().at(0))
        assert np.isnan(e.mean().at(0))
        assert e.norm().at(0) == 0.0


def test_reductions_of_scalar_value_treat_it_as_one_item():
    assert const(True).all().at(0) is True
    assert const(5.0).sum().at(0) == 5.0
    assert const(-2.0).norm().at(0) == 2.0


def test_reduction_axis_on_two_dimensional_values():
    v = const(np.array([[1.0, 2.0], [3.0, 4.0]]))
    np.testing.assert_array_equal(v.sum().at(0), [4.0, 6.0])
    np.testing.assert_array_equal(v.sum(axis=-1).at(0), [3.0, 7.0])
    assert v.sum(axis=None).at(0) == 10.0


@pytest.mark.parametrize(
    "values,all_expected,any_expected",
    [
        ([T, T], T, T),
        ([T, M], M, T),
        ([F, M], F, M),
        ([M, M], M, M),
        ([F, F], F, F),
        ([T, F, M], F, T),
    ],
)
def test_all_and_any_with_missing(values, all_expected, any_expected):
    b = const(_masked_bools(values))
    assert b.all().at(0) is all_expected
    assert b.any().at(0) is any_expected


def test_numeric_reductions_missing_if_any_element_missing():
    v = const(MA.array([1.0, 2.0], mask=[False, True]))
    for name in ("sum", "max", "min", "mean", "norm"):
        assert getattr(v, name)().at(0) is None
    assert const(None).sum().at(0) is None
    assert const(None).all().at(0) is None


# ---------------------------------------------------------------------------
# between, stack, is_set, default
# ---------------------------------------------------------------------------


def test_between_with_and_without_tol_and_open_bounds():
    x = Behavior.time()
    r = x.between(170, 190)
    assert [r.at(t) for t in (169.0, 170.0, 180.0, 190.0, 190.5)] == [F, T, T, T, F]
    r = x.between(170, 190, tol=1.0)
    assert [r.at(t) for t in (168.5, 169.0, 191.0, 191.5)] == [F, T, T, F]
    assert x.between(None, 5).at(-100.0) is True
    assert x.between(None, 5).at(6.0) is False
    assert x.between(5, None).at(1e9) is True
    assert x.between().at(3.0) is True
    arr = const(np.array([0.0, 5.0, 10.0]))
    np.testing.assert_array_equal(arr.between(1, 9).at(0), [False, True, False])
    assert const(None).between(1, 9).at(0) is None
    assert const(None).between().at(0) is None


def test_between_with_behavior_bounds():
    x = const(5.0)
    lo = Behavior.time()
    assert x.between(lo, 10).at(4.0) is True
    assert x.between(lo, 10).at(6.0) is False


def test_stack_with_dict_and_conjunction_of_checks():
    temp = Behavior.time()
    checks = {
        "warm": temp > 20,
        "not_hot": temp < 30,
        "always": True,
    }
    s = Behavior.stack(checks)
    np.testing.assert_array_equal(s.at(25.0), [True, True, True])
    np.testing.assert_array_equal(s.at(35.0), [True, False, True])
    assert s.all().at(25.0) is True
    assert s.all().at(35.0) is False
    assert s.expr.params["names"] == ("warm", "not_hot", "always")


def test_stack_with_missing_item_and_empty_stack():
    s = Behavior.stack([const(True), const(None)])
    assert s.all().at(0) is None
    assert Behavior.stack([const(False), const(None)]).all().at(0) is False
    assert Behavior.stack([]).all().at(0) is True
    assert Behavior.stack([const(1.0), const(2.0)]).sum().at(0) == 3.0


def test_is_set_is_missing_and_default():
    assert const(None).is_set().at(0) is False
    assert const(float("nan")).is_set().at(0) is False
    assert const(0.0).is_set().at(0) is True
    assert const("x").is_set().at(0) is True
    assert const(None).is_missing().at(0) is True
    arr = const(MA.array([1.0, np.nan, 3.0, 4.0], mask=[False, False, True, False]))
    np.testing.assert_array_equal(arr.is_set().at(0), [True, False, False, True])
    np.testing.assert_array_equal(arr.is_missing().at(0), [False, True, True, False])
    obj = const([1.0, None])
    np.testing.assert_array_equal(obj.is_set().at(0), [True, False])
    filled = arr.default(0.0).at(0)
    assert type(filled) is np.ndarray
    np.testing.assert_array_equal(filled, [1.0, 0.0, 0.0, 4.0])
    assert const(None).default(7).at(0) == 7
    assert const(3).default(7).at(0) == 3
    assert (const(None) & True).default(False).at(0) is False


# ---------------------------------------------------------------------------
# Schedules
# ---------------------------------------------------------------------------


def test_hold_takes_schedule_from_stream_times():
    s = stream((1.0, 10.0), (2.0, 20.0))
    x = Behavior.hold(0.0, s)
    assert list(x.schedule()) == [1.0, 2.0]
    s.append((3.0, 30.0))
    assert list(x.schedule()) == [1.0, 2.0, 3.0]


def test_constant_and_time_have_no_schedule():
    assert Behavior.constant(1).schedule is None
    assert Behavior.time().schedule is None


def test_pointwise_schedule_rules():
    s1 = stream((1.0, 1.0), (2.0, 2.0))
    s2 = stream((1.5, 1.0))
    x = Behavior.hold(0.0, s1)
    x_again = Behavior.hold(5.0, s1)
    y = Behavior.hold(0.0, s2)
    # same schedule (constants ignored) is inherited
    assert (x + 1).schedule is x.schedule
    assert ((x > 0) & (x < 5)).schedule is x.schedule
    assert list((x + x_again).schedule()) == [1.0, 2.0]
    assert (x + Behavior.time()).schedule is x.schedule
    # different schedules give no schedule (no union)
    assert (x + y).schedule is None
    assert Behavior.stack([x, y]).schedule is None
    # map keeps the schedule
    assert x.map(lambda v: v * 2).schedule is x.schedule


def test_on_sets_schedule_from_each_kind_of_source():
    s1 = stream((1.0, 1.0), (2.0, 2.0))
    x = Behavior.hold(0.0, s1)
    c = Behavior.constant(True)
    assert list(c.on([3.0, 1.0, 2.0]).schedule()) == [1.0, 2.0, 3.0]
    assert list(c.on(lambda: [0.5]).schedule()) == [0.5]
    assert c.on(x).schedule is x.schedule
    assert list(c.on(s1).schedule()) == [1.0, 2.0]
    assert c.on([1.0]).on(None).schedule is None
    assert c.on([1.0]).at(99.0) is True
    with pytest.raises(ValueError, match="no sampling schedule"):
        c.on(Behavior.time())


# ---------------------------------------------------------------------------
# Expression structure
# ---------------------------------------------------------------------------


def _walk(b, depth=0, out=None):
    out = [] if out is None else out
    expr = b.expr
    out.append((depth, None if expr is None else expr.op))
    if expr is not None:
        for child in expr.operands:
            _walk(child, depth + 1, out)
    return out


def test_expression_structure_walk():
    s = stream((1.0, np.array([1.0, 2.0])))
    x = Behavior.hold(np.array([0.0, 0.0]), s)
    e = ((x[x > 1.5]).sum() >= 2) & ~Behavior.constant(False)
    assert isinstance(e.expr, StreamExpr)
    assert _walk(e) == [
        (0, "and"),
        (1, "ge"),
        (2, "sum"),
        (3, "getitem"),
        (4, "hold"),
        (4, "gt"),
        (5, "hold"),
        (5, "constant"),
        (2, "constant"),
        (1, "not"),
        (2, "constant"),
    ]
    assert e.expr.operands[0].expr.operands[1].expr.params["value"] == 2
    assert e.expr.operands[0].expr.operands[0].expr.params["axis"] == 0
    with pytest.raises(TypeError):
        e.expr.params["x"] = 1  # read-only mapping
    # opaque closures have no structure
    assert x.map(lambda v: v).expr is None
    assert Behavior.lift2(lambda a, b: a, x, x).expr is None
    # reflected operators record operands in source order
    r = 10 - x
    assert r.expr.op == "sub"
    assert r.expr.operands[0].expr.op == "constant"
    assert r.expr.operands[1] is x
