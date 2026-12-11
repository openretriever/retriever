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
