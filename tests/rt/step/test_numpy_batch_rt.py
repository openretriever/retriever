import numpy as np
import pytest

from retriever import Behavior
from retriever.rt.step import Masked, step_program


@pytest.mark.parametrize("compare_torch", [False, True], ids=["numpy", "numpy-torch"])
def test_batch_division_by_zero_records_only_the_affected_row(compare_torch):
    if compare_torch:
        pytest.importorskip("torch")
    f = Behavior.sampled([0.0], [4.0])
    g = Behavior.sampled([0.0], [2.0])
    opts = dict(inputs={"f": f, "g": g}, schedule="tick", record_first=["quotient"])
    program = step_program({"quotient": f / g}, **opts)
    columns = {"f": [4.0, 4.0], "g": [2.0, 0.0]}
    with pytest.raises(ZeroDivisionError):
        program.step(program.init(), 0.0, {"f": 4.0, "g": 0.0})
    state, out = program.step_batch(None, 0.0, columns, row_ids=["good", "zero"])
    quotient = out["quotient"]
    record = program.first_ticks(state)["quotient"]
    np.testing.assert_array_equal(quotient.known, [True, False])
    np.testing.assert_array_equal(quotient.data[quotient.known], [2.0])
    np.testing.assert_array_equal(record.first_unknown, [np.nan, 0.0])
    np.testing.assert_array_equal(record.known_now, [True, False])
    assert record.first_false is None

    if compare_torch:
        torch_program = step_program({"quotient": f / g}, backend="torch", **opts)
        torch_state, torch_out = torch_program.step_batch(None, 0.0, columns, row_ids=state.row_ids)
        torch_quotient = torch_out["quotient"]
        torch_record = torch_program.first_ticks(torch_state)["quotient"]
        np.testing.assert_array_equal(quotient.known, torch_quotient.known.cpu().numpy())
        np.testing.assert_array_equal(quotient.data[quotient.known],
                                      torch_quotient.data[torch_quotient.known].cpu().numpy())
        np.testing.assert_array_equal(record.first_unknown, torch_record.first_unknown.cpu().numpy())
        np.testing.assert_array_equal(record.known_now, torch_record.known_now.cpu().numpy())
        assert torch_record.first_false is None


@pytest.mark.parametrize("use_apply", [False, True], ids=["dynamic-selection", "untyped-apply"])
def test_numpy_batch_records_selected_unknown_shape(use_apply):
    v = Behavior.sampled([0.0], [[1, -1]])
    result = v.apply(lambda sample: bool((sample > 0).all())) if use_apply else (v[v > 0] > 0).all()
    assert result.shape is None
    program = step_program({"o": result}, inputs={"v": v}, schedule="tick", record_first=["o"])
    assert "o" in program.node_keys()
    state, out = program.step_batch(None, 1.0, {"v": [[1, 2], [1, -1]]}, row_ids=[0, 1])
    np.testing.assert_array_equal(out["o"].data, [True, not use_apply])
    record = program.first_ticks(state)["o"]
    np.testing.assert_array_equal(record.first_false, [np.nan, 1.0 if use_apply else np.nan])
    np.testing.assert_array_equal(record.known_now, [True, True])


def test_numpy_batch_rejects_selected_vector_at_runtime():
    v = Behavior.sampled([0.0], [[1, -1]])
    result = v.apply(lambda sample: bool(sample[0]) if sample[0] > 0 else sample)
    program = step_program({"o": result}, inputs={"v": v}, schedule="tick", record_first=["o"])
    ids = ["row"]
    state, _ = program.step_batch(None, 0.0, {"v": [[1, -1]]}, row_ids=ids)
    with pytest.raises(ValueError, match="record_first at o requires a scalar sample"):
        program.step_batch(state, 1.0, {"v": [[-1, 1]]}, row_ids=ids)


def test_numpy_batch_rejects_selected_known_numeric_vector():
    v = Behavior.sampled([0.0], [[1, -1]])
    with pytest.raises(TypeError, match="record_first at o requires a scalar sample"):
        step_program({"o": v}, inputs={"v": v}, schedule="tick", record_first=["o"])


def test_numpy_batch_masks_zero_divisors_inside_vectors():
    v = Behavior.sampled([0.0], [[1.0, 1.0]])
    program = step_program(4 / v, inputs={"v": v}, schedule="tick")
    _, out = program.step_batch(None, 0.0, {"v": [[2.0, 0.0], [1.0, 2.0]]}, row_ids=[0, 1])
    np.testing.assert_array_equal(out.known, [[True, False], [True, True]])
    np.testing.assert_array_equal(out.data[out.known], [2.0, 4.0, 2.0])


def test_numpy_batch_matches_eager_rows_through_reorder_drop_and_refill():
    x = Behavior.sampled([0.0], [0])
    v = Behavior.sampled([0.0], [[0, 0]])
    program = step_program({"number": x.prev(-1) + x, "vector": v.prev([0, 0]) + v},
                           inputs={"x": x, "v": v}, schedule="tick")
    state = None
    active = {}
    for t, (ids, numbers) in enumerate([(("a", "b"), [1, 2]), (("b", "a"), [3, 4]),
                                       (("b",), [5]), (("a", "b"), [6, 7])]):
        vectors = np.array([[n, -n] for n in numbers])
        known = vectors % 2 == 0
        known[:, t % 2] = True
        state, outputs = program.step_batch(state, t, {"x": numbers, "v": Masked(vectors, known)}, row_ids=ids)
        active = {row: [*active.get(row, []), (t, numbers[i], np.ma.array(vectors[i], mask=~known[i]))]
                  for i, row in enumerate(ids)}
        for i, row in enumerate(ids):
            times, parts, samples = zip(*active[row])
            eager_x = Behavior.sampled(times, parts)
            eager_v = Behavior.sampled(times, np.ma.stack(samples))
            expected = {"number": (eager_x.prev(-1) + eager_x).at(t),
                        "vector": (eager_v.prev([0, 0]) + eager_v).at(t)}
            for name, sample in expected.items():
                output = outputs[name]
                mask = ~np.ma.getmaskarray(sample)
                np.testing.assert_array_equal(output.known[i], mask)
                np.testing.assert_array_equal(output.data[i][mask], np.ma.getdata(sample)[mask])


def test_numpy_batch_rejects_different_output_shapes_across_rows():
    v = Behavior.sampled([0.0], [[1, 1]])
    program = step_program(v[v > 0], inputs={"v": v}, schedule="tick")
    with pytest.raises(ValueError, match="same sample shape across rows"):
        program.step_batch(None, 0.0, {"v": [[1, 1], [1, -1]]}, row_ids=[0, 1])


def test_numpy_batch_vectorized_matches_scalar_across_ops_and_reorders():
    x = Behavior.sampled([0.0], [1.0])
    y = Behavior.sampled([0.0], [1.0])
    v = Behavior.sampled([0.0], [[1.0, 2.0]])
    flag = Behavior.sampled([0.0], [False])

    outputs = {
        "arith": ((x * 2.0 + y) > 3.0) & (x >= 0.0),
        "logic_or": (x > 2.0) | flag,
        "logic_not": ~flag,
        "is_set": x.is_set(),
        "is_missing": x.is_missing(),
        "between": x.between(0.5, 2.5, tol=0.1),
        "clip": x.clip(0.0, 2.0),
        "default": x.default(-9.0),
        "select": Behavior.select(flag, x + 10.0, y - 10.0),
        "v_sum": v.sum(axis=0),
        "v_mean": v.mean(axis=0),
        "v_norm": v.norm(axis=0),
        "v_all": (v > 0.0).all(axis=0),
        "v_any": (v > 1.5).any(axis=0),
        "v_slice": v[0],
        "v_stack": Behavior.stack([x, y]),
        "prev": x.prev(-1.0),
        "rising": flag.rising(),
        "held_time": flag.held_time(),
        "held_for": flag.held_for(0.5),
        "accum": flag.accumulated_when(),
        "latch": flag.latch(),
        "last_when": x.last_when(flag.on(x), initial=-5.0),
        "run_max": x.running_max(),
        "run_min": x.running_min(),
        "captured": x.captured_at(1.0, skip_missing=True),
        "frozen": x.frozen_after(1.5),
    }
    program = step_program(
        outputs,
        inputs={"x": x, "y": y, "v": v, "flag": flag},
        schedule="tick",
        record_first=["arith", "logic_or"],
    )
    assert program._numpy_batch_ok

    schedule = [
        (0.0, ("a", "b", "c"),
         Masked([1.0, np.nan, 3.0], [True, False, True]),
         [2.0, 1.0, 0.0],
         [[1.0, 2.0], [0.0, 2.0], [-1.0, 1.0]],
         [True, False, True]),
        (0.5, ("c", "a", "d"),
         Masked([2.0, 2.0, 0.5], [True, True, True]),
         None,
         [[2.0, 3.0], [1.0, -1.0], [0.5, 0.5]],
         [True, True, False]),
        (1.2, ("d", "a"),
         [1.5, 4.0],
         [0.5, 1.0],
         [[1.0, 1.0], [2.0, 2.0]],
         [True, False]),
        (2.0, ("a", "b"),
         [0.0, 1.0],
         [1.0, 2.0],
         [[3.0, 4.0], [1.0, 1.0]],
         [False, True]),
    ]

    batch_state = None
    scalar_states = {}
    for t, ids, x_col, y_col, v_col, flag_col in schedule:
        batch_state, batch_out = program.step_batch(
            batch_state,
            t,
            {"x": x_col, "y": y_col, "v": v_col, "flag": flag_col},
            row_ids=ids,
        )
        # Drop states for absent rows, matching step_batch semantics.
        scalar_states = {row: scalar_states.get(row, program.init()) for row in ids}
        for i, row in enumerate(ids):
            if isinstance(x_col, Masked):
                x_row = Masked(x_col.data[i], x_col.known[i])
            else:
                x_row = x_col[i]
            y_row = None if y_col is None else y_col[i]
            row_cols = {"x": x_row, "y": y_row, "v": v_col[i], "flag": flag_col[i]}
            scalar_states[row], scalar_out = program.step(scalar_states[row], t, row_cols)
            for name, expected in scalar_out.items():
                actual = batch_out[name]
                if expected is None:
                    assert not np.any(actual.known[i]), f"{name} at t={t} row={row}"
                elif isinstance(expected, np.ma.MaskedArray):
                    exp_k = ~np.ma.getmaskarray(expected)
                    np.testing.assert_array_equal(actual.known[i], exp_k)
                    np.testing.assert_allclose(actual.data[i][exp_k], np.ma.getdata(expected)[exp_k])
                else:
                    assert np.all(actual.known[i]), f"{name} at t={t} row={row}"
                    np.testing.assert_allclose(actual.data[i], expected)


def test_numpy_batch_preserves_float32_with_weak_scalar_constants():
    x = Behavior.sampled([0.0], np.zeros((1,), dtype=np.float32))
    program = step_program(x * 2.0 + 1.0, inputs={"x": x}, schedule="tick")
    assert program._numpy_batch_ok
    _, out = program.step_batch(None, 0.0, {"x": np.array([1.5, 2.5], dtype=np.float32)}, row_ids=[0, 1])
    reference = step_program(x * 2.0 + 1.0, inputs={"x": x}, schedule="tick")
    reference._numpy_batch_ok = False
    _, expected = reference.step_batch(None, 0.0, {"x": np.array([1.5, 2.5], dtype=np.float32)}, row_ids=[0, 1])
    assert out.data.dtype == expected.data.dtype
    np.testing.assert_allclose(out.data, [4.0, 6.0])


def test_numpy_batch_vector_latch_and_accumulated_when_per_lane_reset():
    cond = Behavior.sampled([0.0], [[False, False]])
    reset = Behavior.sampled([0.0], [False])
    program = step_program(
        {
            "latch": cond.latch(reset=reset.on(cond)),
            "accum": cond.accumulated_when(reset=reset.on(cond)),
        },
        inputs={"cond": cond, "reset": reset},
        schedule="tick",
    )
    assert program._numpy_batch_ok
    st, out0 = program.step_batch(
        None, 0.0,
        {"cond": [[True, False], [True, True]], "reset": [False, False]},
        row_ids=[0, 1],
    )
    np.testing.assert_array_equal(out0["latch"].data, [[True, False], [True, True]])

    st, out1 = program.step_batch(
        st, 1.0,
        {"cond": [[True, True], [True, False]], "reset": [False, False]},
        row_ids=[0, 1],
    )
    np.testing.assert_array_equal(out1["latch"].data, [[True, True], [True, True]])
    np.testing.assert_allclose(out1["accum"].data, [[1.0, 1.0], [1.0, 0.0]])

    # Reset lane 0 only; lane 1 must keep its latched/accumulated values across all components.
    _, out2 = program.step_batch(
        st, 2.0,
        {"cond": [[False, False], [False, True]], "reset": [True, False]},
        row_ids=[0, 1],
    )
    np.testing.assert_array_equal(out2["latch"].data, [[False, False], [True, True]])
    np.testing.assert_allclose(out2["accum"].data, [[0.0, 0.0], [1.0, 1.0]])


def test_numpy_batch_scalar_norm():
    x = Behavior.sampled([0.0], [-3.0])
    program = step_program(x.norm(), inputs={"x": x}, schedule="tick")
    assert program._numpy_batch_ok
    _, out = program.step_batch(
        None, 0.0, {"x": Masked([-3.0, 4.0], [True, False])}, row_ids=[0, 1]
    )
    np.testing.assert_array_equal(out.known, [True, False])
    np.testing.assert_allclose(out.data[out.known], [3.0])


def test_numpy_batch_rejects_bool_and_float_row_ids_matching_int_ids():
    x = Behavior.sampled([0.0], [1.0])
    program = step_program(x + 1.0, inputs={"x": x}, schedule="tick")
    assert program._numpy_batch_ok
    st, _ = program.step_batch(None, 0.0, {"x": [1.0, 2.0]}, row_ids=[0, 1])
    with pytest.raises(TypeError, match="each row ID must be an integer or string"):
        program.step_batch(st, 1.0, {"x": [1.0, 2.0]}, row_ids=[False, True])
    with pytest.raises(TypeError, match="each row ID must be an integer or string"):
        program.step_batch(st, 1.0, {"x": [1.0, 2.0]}, row_ids=[0.0, 1.0])


def test_numpy_batch_reduction_rejects_axis_targeting_batch_dim():
    v = Behavior.sampled([0.0], [[1.0, 2.0]])
    program = step_program(v.sum(axis=-2), inputs={"v": v}, schedule="tick")
    assert program._numpy_batch_ok
    with pytest.raises(np.exceptions.AxisError):
        program.step_batch(None, 0.0, {"v": [[1.0, 2.0], [3.0, 4.0]]}, row_ids=[0, 1])


def test_numpy_batch_scalar_norm_int8_no_overflow():
    x = Behavior.sampled([0.0], np.array([np.int8(-128)]))
    program = step_program(x.norm(), inputs={"x": x}, schedule="tick")
    assert program._numpy_batch_ok
    _, out = program.step_batch(None, 0.0, {"x": np.array([-128, -5], dtype=np.int8)}, row_ids=[0, 1])
    assert out.data.dtype == np.float64
    np.testing.assert_allclose(out.data, [128.0, 5.0])


def test_numpy_batch_scalar_bool_sum_returns_int64():
    b = Behavior.sampled([0.0], [True])
    program = step_program(b.sum(), inputs={"b": b}, schedule="tick")
    assert program._numpy_batch_ok
    _, out = program.step_batch(None, 0.0, {"b": [True, False]}, row_ids=[0, 1])
    assert out.data.dtype == np.int64
    np.testing.assert_array_equal(out.data, [1, 0])


def _fast_and_reference(make, inputs, *, strict=False):
    fast = step_program(make(), inputs=inputs, schedule="tick", strict_inputs=strict)
    reference = step_program(make(), inputs=inputs, schedule="tick", strict_inputs=strict)
    reference._numpy_batch_ok = False
    assert fast._numpy_batch_ok
    return fast, reference


def _lane_crossing_reset(program):
    f_rows = {"f": [[True, True], [True, True]], "r": [False, False]}
    state, _ = program.step_batch(None, 0.0, f_rows, row_ids=["a", "b"])
    return program.step_batch(state, 1.0, {"f": [False, False], "r": [True, False]}, row_ids=["a", "b"])


def test_numpy_batch_reset_stays_in_its_row_when_a_sample_shape_changes():
    f = Behavior.sampled([0.0], [False])
    r = Behavior.sampled([0.0], [False])
    program = step_program(f.latch(reset=r.on(f)), inputs={"f": f, "r": r}, schedule="tick")
    assert program._numpy_batch_ok
    _, out = _lane_crossing_reset(program)
    np.testing.assert_array_equal(out.data, [[False, False], [True, True]])
    np.testing.assert_array_equal(out.known, [[True, True], [True, True]])


def test_strict_numpy_batch_rejects_a_sample_shape_change():
    from retriever.rt.step import StepInputTypeError

    f = Behavior.sampled([0.0], [False])
    r = Behavior.sampled([0.0], [False])
    program = step_program(f.latch(reset=r.on(f)), inputs={"f": f, "r": r}, schedule="tick", strict_inputs=True)
    assert program._numpy_batch_ok
    with pytest.raises(StepInputTypeError, match="expected batch shape"):
        _lane_crossing_reset(program)


@pytest.mark.parametrize("make_expr", [
    lambda f, r: f.latch(reset=r.on(f)),
    lambda f, r: f.accumulated_when(reset=r.on(f)),
    lambda f, r: f.held_time(),
    lambda f, r: Behavior.hold(False, r.on(f)),
    lambda f, r: f.last_when(r.on(f)),
    lambda f, r: f.running_max(),
], ids=["latch", "accumulated_when", "held_time", "hold", "last_when", "running_max"])
def test_numpy_batch_stateful_ops_match_reference_across_sample_shape_changes(make_expr):
    f = Behavior.sampled([0.0], [False])
    r = Behavior.sampled([0.0], [False])
    fast, reference = _fast_and_reference(lambda: make_expr(f, r), {"f": f, "r": r})
    ticks = [
        (0.0, {"f": [[True, True], [True, True]], "r": [False, False]}),
        (1.0, {"f": [False, False], "r": [True, False]}),
        (2.0, {"f": [[False, True], [True, False]], "r": [False, False]}),
    ]
    st_f = st_r = None
    for t, cols in ticks:
        st_f, out_f = fast.step_batch(st_f, t, cols, row_ids=["a", "b"])
        st_r, out_r = reference.step_batch(st_r, t, cols, row_ids=["a", "b"])
        np.testing.assert_array_equal(out_f.known, out_r.known)
        np.testing.assert_array_equal(out_f.data[out_f.known], out_r.data[out_r.known])


@pytest.mark.parametrize("make, value, expected", [
    (lambda x: x + 1.0, 16777216.0, 16777217.0),
    (lambda x: x > 0.1, 0.1, True),
], ids=["float32-add", "float32-compare"])
def test_numpy_batch_promotes_declared_float32_like_the_reference(make, value, expected):
    x = Behavior.sampled([0.0], np.zeros((1,), dtype=np.float32))
    fast, reference = _fast_and_reference(lambda: make(x), {"x": x}, strict=True)
    column = {"x": np.array([value, value], dtype=np.float32)}
    _, out = fast.step_batch(None, 0.0, column, row_ids=[0, 1])
    _, ref = reference.step_batch(None, 0.0, column, row_ids=[0, 1])
    np.testing.assert_array_equal(out.data, [expected, expected])
    np.testing.assert_array_equal(out.data, ref.data)
    assert out.data.dtype == ref.data.dtype
    assert fast.step(fast.init(), 0.0, {"x": np.float32(value)})[1] == expected


@pytest.mark.parametrize("dtype", [np.int64, np.int8, np.uint8, np.int32])
@pytest.mark.parametrize("op", ["add", "neg"])
def test_numpy_batch_raises_on_scalar_int_overflow_like_the_reference(dtype, op):
    x = Behavior.sampled([0.0], np.zeros((1,), dtype=dtype))
    make = (lambda: x + 1) if op == "add" else (lambda: -x)
    fast, reference = _fast_and_reference(make, {"x": x}, strict=True)
    info = np.iinfo(dtype)
    edge = info.max if op == "add" else info.min
    column = {"x": np.array([0, edge], dtype=dtype)}
    outcomes = []
    for program in (fast, reference):
        try:
            _, out = program.step_batch(None, 0.0, column, row_ids=[0, 1])
            outcomes.append(("ok", out.data.tolist(), str(out.data.dtype)))
        except OverflowError as exc:
            outcomes.append(("OverflowError", str(exc)))
    assert outcomes[0] == outcomes[1]


def test_numpy_batch_bool_arithmetic_counts_like_python():
    b = Behavior.sampled([0.0], [False])
    fast, reference = _fast_and_reference(lambda: b + b, {"b": b}, strict=True)
    column = {"b": np.array([True, False])}
    _, out = fast.step_batch(None, 0.0, column, row_ids=[0, 1])
    _, ref = reference.step_batch(None, 0.0, column, row_ids=[0, 1])
    np.testing.assert_array_equal(out.data, ref.data)
    assert out.data.dtype == ref.data.dtype


@pytest.mark.parametrize("mask", [[False, True], [True, False]], ids=["missing-second", "missing-first"])
def test_numpy_batch_scalar_division_stays_valid_beside_a_missing_row(mask):
    a = Behavior.sampled([0.0], [1.0])
    b = Behavior.sampled([0.0], [1.0])
    program = step_program(a / b, inputs={"a": a, "b": b}, schedule="tick")
    assert program._numpy_batch_ok
    column = {"a": np.ma.array([1e100, 1e100], mask=mask), "b": [1e-208, 1e-208]}
    _, out = program.step_batch(None, 0.0, column, row_ids=[0, 1])
    present = [not m for m in mask]
    np.testing.assert_array_equal(out.known, present)
    assert out.data[present.index(True)] == pytest.approx(1e308)


def test_numpy_batch_vector_division_isolates_masked_rows():
    a = Behavior.sampled([0.0], [[1.0, 1.0]])
    b = Behavior.sampled([0.0], [[1.0, 1.0]])
    fast, reference = _fast_and_reference(lambda: a / b, {"a": a, "b": b})
    column = {
        "a": np.ma.array([[1e100, 1e100], [1e100, 1e100]], mask=[[False, False], [False, True]]),
        "b": np.array([[1e-208, 1e-208], [1e-208, 1e-208]]),
    }
    _, out = fast.step_batch(None, 0.0, column, row_ids=[0, 1])
    _, ref = reference.step_batch(None, 0.0, column, row_ids=[0, 1])
    np.testing.assert_array_equal(out.known, ref.known)
    np.testing.assert_allclose(out.data[out.known], ref.data[ref.known])
