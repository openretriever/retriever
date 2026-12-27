# SPDX-License-Identifier: Apache-2.0
"""The scalar, stream, and array paths share the same three-valued truth table."""

from itertools import product

import numpy as np
import pytest

import retriever.flow as rf
import retriever.temporal as rt
from retriever import Behavior
from retriever.types import TriBool

T, F, U = TriBool
VALUES = (T, F, U)


def code(value):
    return {T: 1, F: 0, U: -1}[value]


AND = (T, F, U, F, F, F, U, F, U)
OR = (T, T, T, T, F, U, T, U, U)
IMPLIES = (T, F, U, T, T, T, T, U, U)


@pytest.mark.parametrize("value,raw", [(T, True), (F, False), (U, None)])
def test_scalar_conversion(value, raw):
    assert value.to_optional() is raw
    assert TriBool.from_optional(raw) is value
    assert value.is_true is (raw is True)
    assert value.is_false is (raw is False)
    assert value.is_unknown is (raw is None)
    assert value.is_known is (raw is not None)
    assert value.to_pair() == (raw is True, raw is False)
    assert TriBool.from_pair(*value.to_pair()) is value
    if raw is None:
        with pytest.raises(TypeError, match="UNKNOWN"):
            bool(value)
    else:
        assert bool(value) is raw
    with pytest.raises(TypeError):
        TriBool.from_optional(1)


def test_all_scalar_stream_and_array_combinations():
    pairs = list(product(VALUES, repeat=2))
    times = list(range(9))
    left, right = zip(*pairs, strict=True)
    for i, (x, y) in enumerate(pairs):
        assert (x & y, x | y, x >> y) == (AND[i], OR[i], IMPLIES[i])
        assert (x >> y) == (~x | y)
    assert (~T, ~F, ~U) == (F, T, U)

    def sampled(seq):
        return Behavior.sampled(times, [item.to_optional() for item in seq])

    x, y = sampled(left), sampled(right)
    observed = Behavior.sampled([0, 1, 2], VALUES, initial=U)
    assert [observed.at(t) for t in [-1, 0, 1, 2]] == [None, True, False, None]
    assert rt.evaluate_batch(~observed, {}, [0, 1, 2]).truth_for().codes.tolist() == [
        [0, 1, -1]
    ]
    for rule, expected in [(x & y, AND), (x | y, OR), (x >> y, IMPLIES)]:
        assert [rule.at(t) for t in times] == [item.to_optional() for item in expected]
        out = rt.evaluate_batch(rule, {}, times)
        assert out.truth_for().codes.tolist() == [[code(v) for v in expected]]
    assert (x & U).at(0) is None
    assert (F | y).at(0) is True
    assert (U >> y).at(1) is None
    assert (~x).at(8) is None

    a, b = rt.TruthArray(left), rt.TruthArray(right)
    for truth, expected in [(a & b, AND), (a | b, OR), (a >> b, IMPLIES)]:
        assert truth.to_optional().tolist() == [item.to_optional() for item in expected]
    assert (~a).codes.tolist() == [code(~item) for item in left]
    assert (U & a).codes.tolist() == [code(U & v) for v in left]
    assert (F >> a).is_true.all()
    with pytest.raises(TypeError):
        bool(a)


def test_truth_arrays_bind_to_boolean_inputs_only():
    values = rt.TruthArray([[True, None, False], [1, 0, float("nan")]])
    expr = rt.input_signal("x", dtype=bool)
    result = rt.evaluate_batch(~expr, {"x": values}, [0, 1, 2])
    assert result.truth_for().codes is result.truth["rule"]
    assert result.truth_for().to_optional().tolist() == [
        [False, None, True],
        [False, True, None],
    ]
    with pytest.raises(TypeError, match="holds flags.*dtype=bool"):
        rt.evaluate_batch(rt.input_signal("x"), {"x": values}, [0, 1, 2])
    assert rt.TruthArray(
        np.ma.array([0, 1, 0], mask=[0, 1, 0])
    ).is_unknown.tolist() == [False, True, False]


def test_flow_and_temporal_use_the_same_expressions():
    assert rf.always is rt.always
    assert rf.sequence is rt.sequence
    x = rt.input_signal("x", dtype=bool)
    y = rt.input_signal("y", dtype=bool)
    rule = rt.first(x) < rt.first(y)
    assert isinstance(rule, Behavior)
    times = rt.prepare_clock([0, 0.2, 0.4])
    yes, no = True, False
    data = {
        "x": [[yes, no, no], [no, yes, no], [None, no, yes]],
        "y": [[no, yes, no]] * 3,
    }
    for expr in (rule, rt.first_before("x", "y")):
        got = rt.evaluate_batch(expr, data, times, aggregation="final")
        assert got.overall_verdict.tolist() == [True, False, None]
    assert rt.always(rt.until(x, y)).expr.operands[0].expr.op == "until"


def test_scalar_type_does_not_import_array_libraries():
    import subprocess
    import sys

    subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            """
import sys
from retriever.types import TriBool
assert not {"numpy", "torch", "jax", "retriever.temporal", "retriever.verify"} & sys.modules.keys()
assert (TriBool.UNKNOWN & False) is TriBool.FALSE
assert (True | TriBool.UNKNOWN) is TriBool.TRUE
assert (False >> TriBool.UNKNOWN) is TriBool.TRUE
assert (TriBool.UNKNOWN >> None) is TriBool.UNKNOWN
""",
        ],
        check=True,
    )


def test_dual_boolean_masks_and_ambiguous_observations():
    yes = np.array([True, False, False, True])
    no = np.array([False, True, False, True])
    truth = rt.TruthArray.from_masks(yes, no)
    assert truth.to_optional().tolist() == [True, False, None, None]
    a, b = truth.to_masks()
    np.testing.assert_array_equal(a, [True, False, False, False])
    np.testing.assert_array_equal(b, [False, True, False, False])
    with pytest.raises(ValueError, match="shapes"):
        rt.TruthArray.from_masks(yes, no[:1])
    with pytest.raises(TypeError, match="Boolean"):
        rt.TruthArray.from_masks(yes, no.astype(float))


def test_serialization_and_inconsistent_pairs():
    import json

    assert json.loads(json.dumps(VALUES)) == ["true", "false", "unknown"]
    assert tuple(map(TriBool, ("true", "false", "unknown"))) == VALUES
    with pytest.raises(ValueError, match="both"):
        TriBool.from_pair(True, True)
    for invalid in [(False, 1), (None, False), ("false", True)]:
        with pytest.raises(TypeError):
            TriBool.from_pair(*invalid)
    truth = rt.TruthArray([list(VALUES)])
    assert truth.is_known.tolist() == [[True, True, False]]
    assert truth.to_optional().tolist() == [[True, False, None]]
    with pytest.raises(TypeError):
        rt.TruthArray(["false"])
