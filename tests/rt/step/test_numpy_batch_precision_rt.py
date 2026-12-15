import numpy as np
import pytest

from retriever import Behavior
from retriever.rt.step import Masked, step_program


def _select_batch(a, b):
    choose = Behavior.sampled([0.0], [True])
    value = Behavior.select(choose, Behavior.constant(a), Behavior.constant(b))
    program = step_program(value, inputs={"choose": choose}, schedule="tick")
    return program.step_batch(None, 0.0, {"choose": [True, False]}, row_ids=[0, 1])[1]


@pytest.mark.parametrize(("a", "b"), [
    pytest.param(2**53 + 1, 0.5, id="int-float"),
    pytest.param(np.array([2**63 + 1], dtype=np.uint64),
                 np.array([-1], dtype=np.int64), id="signed-unsigned"),
])
def test_numpy_batch_rejects_lossy_integer_promotion(a, b):
    with pytest.raises(ValueError, match=r"^step_batch: output precision: "):
        _select_batch(a, b)


@pytest.mark.parametrize(("a", "b", "dtype", "values"), [
    pytest.param(1.25, 0.5, np.float64, [1.25, 0.5], id="float-only"),
    pytest.param(2**53, 0.5, np.float64, [float(2**53), 0.5], id="exact-int-float"),
    pytest.param(np.array([2**63], dtype=np.uint64), np.array([-1], dtype=np.int64),
                 np.float64, [[float(2**63)], [-1.0]], id="exact-signed-unsigned"),
    pytest.param(np.array([17], dtype=np.int32), np.array([-4], dtype=np.int64),
                 np.int64, [[17], [-4]], id="widen-signed"),
])
def test_numpy_batch_keeps_exact_promotions(a, b, dtype, values):
    result = _select_batch(a, b)
    assert result.data.dtype == dtype
    assert result.data.tolist() == values
    assert result.known.all()


@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize(("dtype", "initial", "base"), [
    (np.uint64, -1, 2**63 + 1),
    (np.uint64, 0, 2**63 + 1),
    (np.int64, -1.0, 2**53 + 3),
])
def test_prev_keeps_integer_comparisons_when_another_row_starts(dtype, initial, base, strict):
    counter = Behavior.sampled([0.0], np.array([1], dtype=dtype))
    stale = counter <= counter.prev(initial)
    program = step_program({"stale": stale, "seen": stale.on(counter).latch()},
                           inputs={"x": counter}, schedule="tick", strict_inputs=strict)
    assert program._numpy_batch_ok
    state = None
    for tick, (ids, values, expected, seen) in enumerate([
        (["a", "b"], [base, 7], [False, False], [False, False]),
        (["c", "a"], [0, base + 1], [initial == 0, False], [initial == 0, False]),
        (["a", "c"], [base, 1], [True, False], [True, initial == 0]),
        (["b", "a"], [1, base + 1], [False, False], [False, True]),
    ]):
        state, out = program.step_batch(state, tick, {"x": np.array(values, dtype=dtype)}, row_ids=ids)
        for name, truth in (("stale", expected), ("seen", seen)):
            assert out[name].known.all()
            np.testing.assert_array_equal(out[name].data, truth)


def test_prev_rejects_lossy_output_when_another_row_starts():
    counter = Behavior.sampled([0.0], np.array([1], dtype=np.uint64))
    program = step_program(counter.prev(-1), inputs={"x": counter}, schedule="tick")
    column = {"x": np.array([2**63 + 1, 1], dtype=np.uint64)}
    state, _ = program.step_batch(None, 0.0, column, row_ids=["a", "b"])
    with pytest.raises(ValueError, match=r"^step_batch: output precision: "):
        program.step_batch(state, 1.0, column, row_ids=["a", "c"])


def test_prev_handles_masked_vectors_and_new_rows_without_changing_the_slot_dtype():
    x = Behavior.sampled([0.0], np.zeros((1, 2), dtype=np.uint64))
    prog = step_program(x > x.prev([-1, 0]), inputs={"x": x}, schedule="tick")
    base = 2**63 + 1
    old = Masked(np.array([[base, base]], dtype=np.uint64), np.array([[True, False]]))
    state, _ = prog.step_batch(None, 0.0, {"x": old}, row_ids=["a"])
    new = np.array([[0, 0], [base + 1, base + 1]], dtype=np.uint64)
    state, out = prog.step_batch(state, 1.0, {"x": new}, row_ids=["b", "a"])
    np.testing.assert_array_equal(out.known, [[True, True], [True, False]])
    np.testing.assert_array_equal(out.data[out.known], [True, False, True])
    _, out = prog.step_batch(state, 2.0, {"x": new + 1}, row_ids=["b", "a"])
    assert out.data.all() and out.known.all()


def test_prev_checks_only_retained_known_values_for_permissive_inputs():
    x = Behavior.sampled([0.0], [1])
    prog = step_program(x.prev(-1), inputs={"x": x}, schedule="tick")
    values = np.array([2**63 + 1, 7], dtype=np.uint64)
    state, _ = prog.step_batch(None, 0.0, {"x": values}, row_ids=["a", "b"])
    _, out = prog.step_batch(state, 1.0, {"x": values}, row_ids=["c", "b"])
    np.testing.assert_array_equal(out.data, [-1, 7])
    with pytest.raises(ValueError, match=r"^step_batch: output precision: "):
        prog.step_batch(state, 1.0, {"x": values}, row_ids=["a", "c"])


@pytest.mark.parametrize("partner", ["b", "c"])
@pytest.mark.parametrize("other_stream", [True, False])
def test_prev_compares_float_and_integer_readings_consistently(partner, other_stream):
    x = Behavior.sampled([0.0], np.array([1], dtype=np.uint64))
    y = Behavior.sampled([0.0], [1.0])
    old = np.array([2**53 + 1, 1], dtype=np.uint64)
    current = np.array([2**53, 2], dtype=np.float64)
    if other_stream:
        prog = step_program(y == x.prev(-1), inputs={"x": x, "y": y}, schedule="tick")
        first = second = {"x": old, "y": current}
    else:
        # A permissive column may change dtype between ticks.
        prog = step_program(x == x.prev(float(2**53)), inputs={"x": x}, schedule="tick")
        first, second = {"x": old}, {"x": current}
    state, start = prog.step_batch(None, 0.0, first, row_ids=["a", "b"])
    _, out = prog.step_batch(state, 1.0, second, row_ids=["a", partner])
    assert start.known[0] and not start.data[0]
    assert out.known[0] and not out.data[0]


def test_prev_presence_queries_do_not_require_a_representable_payload():
    x = Behavior.sampled([0.0], [1])
    prev = x.prev(-1)
    prog = step_program({"set": prev.is_set(), "missing": prev.is_missing()},
                        inputs={"x": x}, schedule="tick")
    old = Masked(np.array([2**63 + 1, 7], dtype=np.uint64), np.array([True, False]))
    state, _ = prog.step_batch(None, 0.0, {"x": old}, row_ids=["a", "b"])
    _, out = prog.step_batch(state, 1.0, {"x": [1, 2, 3]}, row_ids=["b", "c", "a"])
    np.testing.assert_array_equal(out["set"].data, [False, True, True])
    np.testing.assert_array_equal(out["missing"].data, [True, False, False])
    assert out["set"].known.all() and out["missing"].known.all()


def test_prev_batch_planning_does_not_require_scalar_values_to_share_a_dtype():
    x = Behavior.sampled([0.0], [1])
    initial = np.datetime64("2020-01-01")
    prog = step_program(x.prev(initial), inputs={"x": x}, schedule="tick")
    state, first = prog.step(prog.init(), 0.0, {"x": 1})
    _, second = prog.step(state, 1.0, {"x": 2})
    assert first == initial
    assert second == 1
