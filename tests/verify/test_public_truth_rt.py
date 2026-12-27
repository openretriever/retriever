# SPDX-License-Identifier: Apache-2.0
"""The names of a check, and its three-valued truth on each array library."""

import subprocess
import sys
from itertools import product
from operator import and_, or_, rshift

import numpy as np
import pytest

import retriever
import retriever.temporal as rt
import retriever.verify as rv
from retriever.types import TriBool


def test_verify_does_not_export_the_rules_again():
    assert not set(rt.__all__) & set(vars(rv))
    assert not {"Behavior", "TriBool"} & set(vars(rv))


def test_no_optional_import_at_startup():
    code = (
        "import sys; import retriever.verify; "
        "assert not {'torch', 'jax', 'jaxlib', 'retriever.temporal._jax'} & sys.modules.keys()"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_one_type_and_one_expression_tree():
    assert retriever.verify is rv
    program = rv.Checks("pressure")
    pressure = program.signal("value")
    assert retriever.Behavior is retriever.flow.types.Behavior
    assert isinstance(pressure, retriever.Behavior)
    program.require("limit", pressure <= 5, robot_id="arm", stage="carry")
    report = program.evaluate({"value": [[1, 2], [0, 6], [1, None]]}, [0.0, 0.1])
    assert report.verdicts == (TriBool.TRUE, TriBool.FALSE, TriBool.UNKNOWN)
    assert report.result.truth == {}
    assert report.violations == (
        None,
        rv.Violation(1, 0.1, "limit", "arm", "carry"),
        None,
    )


def _resident(name, value):
    if name == "torch":
        return pytest.importorskip("torch").as_tensor(value)
    if name == "jax":
        return pytest.importorskip("jax").numpy.asarray(value)
    return np.asarray(value)


@pytest.mark.parametrize("backend", ["numpy", "torch", "jax"])
def test_array_truth_table_agrees_with_scalar_and_trace(backend):
    x, y = zip(*product(TriBool, repeat=2), strict=True)

    def packed(seq):
        yes, no = zip(*(t.to_pair() for t in seq), strict=True)
        return rt.TruthArray.from_masks(
            _resident(backend, [yes]), _resident(backend, [no])
        )

    a, b = packed(x), packed(y)
    assert a.to_optional().tolist() == [[v.to_optional() for v in x]]
    assert a.is_known.tolist() == [[v.is_known for v in x]]
    rules = rv.Checks("interlock")
    p, q = (rules.signal(name, dtype=bool) for name in ("left", "right"))
    expected = {"and": a & b, "or": a | b, "not": ~a, "implies": a >> b}
    for name, expr in (("and", p & q), ("or", p | q), ("not", ~p), ("implies", p >> q)):
        rules.require(name, expr)
    trace = rules.suite(backend=backend).run({"left": a, "right": b}, range(9))
    for name, v in expected.items():
        assert trace.truth_for(name).codes.tolist() == v.codes.tolist()
    for op in [and_, or_, rshift]:
        assert op(a, b).to_optional().tolist() == [
            [op(left, right).to_optional() for left, right in zip(x, y, strict=True)]
        ]
    assert (TriBool.FALSE >> a).is_true.all()
    assert (TriBool.UNKNOWN & b).is_unknown.tolist() == [[not v.is_false for v in y]]
    if backend == "jax":
        import jax

        with jax.transfer_guard("disallow"):
            compiled = jax.jit(lambda left, right: (left >> right) & ~right)(a, b)
        np.testing.assert_array_equal(compiled.codes, ((a >> b) & ~b).codes)


def test_suite_snapshot_never_accepts_empty_or_undecidable_rules():
    checks = rv.Checks("valve")
    with pytest.raises(ValueError, match="at least one"):
        checks.suite()
    open_ = checks.events("open").pulse
    checks.require("closed", ~open_)
    suite = checks.suite()
    checks.goal("reopen", open_)
    assert tuple(suite.specs) == ("closed",)
    with pytest.raises(TypeError):
        suite.specs["closed"] = open_
    assert suite.evaluate_counts({"open": [[None], [True], [False]]}, [0]) == {
        "pass": 1,
        "fail": 1,
        "unknown": 1,
    }
    with pytest.raises(ValueError, match="missing required"):
        suite.evaluate({}, [0])
