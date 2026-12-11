import pickle

import numpy as np
import pytest

from retriever import Behavior
from retriever.flow import StepFlow, StepInput
from retriever.rt import step
from retriever.rt.step import Masked, StepInputError, step_program


def _program(*, remember=False, **options):
    door = Behavior.sampled([0.0], [False])
    temp = Behavior.sampled([0.0], [0.0])
    warm = temp > 20.0
    outputs = {"open": door, "warm": warm, "both": door & warm}
    if remember:
        outputs["previous"] = door.prev()
    return step_program(outputs,
                        inputs={"door": door, "temp": temp}, schedule="tick", **options)


@pytest.mark.parametrize(("column", "value", "reason"), [
    ("door", "0", "expected bool, got str '0'"),
    ("door", 0, "expected bool"),
    ("door", 1, "expected bool"),
    ("door", "false", "expected bool"),
    ("door", float("nan"), "expected bool"),
    ("door", [False], "expected sample shape ()"),
    ("temp", float("inf"), "expected finite"),
    ("temp", float("-inf"), "expected finite"),
    ("temp", float("nan"), "expected finite"),
    ("temp", [21.0], "expected sample shape ()"),
    ("temp", "21", "expected real integer or float"),
    ("temp", True, "expected real integer or float"),
])
def test_check_input_before_evaluation(column, value, reason):
    program = _program(strict_inputs=True)
    row = {"door": True, "temp": 21.0, column: value}
    with pytest.raises(step.StepInputTypeError) as error:
        program.step(program.init(), 0.0, row)
    assert list(error.value.invalid) == [column]
    assert reason in error.value.invalid[column]
    assert column in str(error.value)


@pytest.mark.parametrize("missing", [None, Masked(float("nan"), known=False)])
def test_explicit_missing_keeps_its_meaning(missing):
    row = {"door": missing, "temp": missing}
    for strict in (False, True):
        program = _program(strict_inputs=strict)
        _, out = program.step(program.init(), 0.0, row)
        assert out == {"open": None, "warm": None, "both": None}


def test_reports_all_violations_and_checks_missing_names_first():
    program = _program(strict_inputs=True)
    with pytest.raises(StepInputError) as missing:
        program.step(program.init(), 2.0, {"door": "0"})
    assert missing.value.missing == ("temp",)

    with pytest.raises(step.StepInputTypeError) as invalid:
        program.step(program.init(), 2.0, {"door": "0\n1", "temp": np.inf})
    assert set(invalid.value.invalid) == {"door", "temp"}
    assert all(len(reason.splitlines()) == 1 for reason in invalid.value.invalid.values())
    restored = pickle.loads(pickle.dumps(invalid.value))
    assert restored.invalid == invalid.value.invalid
    assert str(restored) == str(invalid.value)
    assert "t=2.0" in str(restored)


def test_integer_and_array_sample_types():
    count = Behavior.sampled([0.0], [0])
    vector = Behavior.sampled([0.0], [[True, False]])
    program = step_program({"count": count, "all": vector.all()},
                           inputs={"count": count, "vector": vector}, strict_inputs=True)
    for value in (4, np.int32(-1), np.uint16(3), 2**80):
        _, out = program.step(program.init(), 0.0, {"count": value, "vector": np.ones(2, dtype=bool)})
        assert out == {"count": value, "all": True}
    for value in (True, np.bool_(True), 1.0):
        with pytest.raises(step.StepInputTypeError) as error:
            program.step(program.init(), 0.0, {"count": value, "vector": np.ones(2, dtype=int)})
        assert set(error.value.invalid) == {"count", "vector"}


def test_rejected_step_leaves_state_and_valid_observers_can_consume_the_refusal():
    door = Behavior.sampled([0.0], [False])
    temp = Behavior.sampled([0.0], [0.0])
    edge = door & ~door.prev(False)
    program = step_program({"edge": edge, "previous": temp.prev()}, inputs={"door": door, "temp": temp},
                           schedule="tick", strict_inputs=True, refusal_observers=[edge])
    start = {"door": False, "temp": 10.0}
    before, _ = program.step(program.init(), 0.0, start)
    bad = {"door": True, "temp": np.inf}
    with pytest.raises(step.StepInputTypeError):
        program.step(before, 1.0, bad)

    corrected = {"door": True, "temp": 21.0}
    fresh, _ = program.step(program.init(), 0.0, start)
    _, out = program.step(before, 1.0, corrected)
    assert out == program.step(fresh, 1.0, corrected)[1] == {"edge": True, "previous": 10.0}

    refused = program.refuse(before, 1.0, bad)
    assert refused.t == before.t == 0.0
    _, out = program.step(refused, 1.0, corrected)
    assert out == {"edge": False, "previous": 10.0}

    refused = program.refuse(before, 1.0, {"door": "false", "temp": 21.0})
    assert program.step(refused, 1.0, corrected)[1] == {"edge": True, "previous": 10.0}


@pytest.fixture(params=["numpy", "cpu", "cuda"])
def batch_backend(request):
    if request.param == "numpy":
        return {"backend": "numpy"}, np.array
    torch = pytest.importorskip("torch")
    device = request.param
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    return {"backend": "torch", "device": device}, lambda values: torch.tensor(values, device=device)


def test_batch_admission_and_state(batch_backend):
    options, array = batch_backend
    strict, loose = (_program(remember=True, strict_inputs=flag, **options) for flag in (True, False))
    ids = [10, 20]
    good = {"door": array([True, False]), "temp": Masked(array([21.0, -np.inf]), array([True, False]))}
    state, _ = strict.step_batch(None, 0.0, good, row_ids=ids)
    fresh, _ = loose.step_batch(None, 0.0, good, row_ids=ids)

    with pytest.raises(StepInputError) as missing:
        strict.step_batch(state, 1.0, {"door": array([0, 1])}, row_ids=ids)
    assert missing.value.missing == ("temp",)

    for row in (
        {"door": array([1, 0]), "temp": array([np.nan, 21.0])},
        {"door": array([[True], [False]]), "temp": array([21.0])},
        {"door": array([np.nan, 0.0]), "temp": array([True, False])},
    ):
        with pytest.raises(step.StepInputTypeError) as error:
            strict.step_batch(state, 1.0, row, row_ids=ids[::-1])
        assert set(error.value.invalid) == {"door", "temp"}

    _, actual = strict.step_batch(state, 1.0, good, row_ids=ids[::-1])
    _, expected = loose.step_batch(fresh, 1.0, good, row_ids=ids[::-1])
    assert actual["previous"].data.tolist() == [False, True]
    for name in actual:
        assert actual[name].known.tolist() == expected[name].known.tolist() == (
            [True, False] if name == "warm" else [True, True])
        known = actual[name].known
        assert actual[name].data[known].tolist() == expected[name].data[known].tolist()


def test_random_admitted_values_match_default_program():
    strict, loose = _program(strict_inputs=True), _program()
    strict_state, loose_state = strict.init(), loose.init()
    rng = np.random.default_rng(763)
    for t in range(128):
        door = bool(rng.integers(2))
        temp = rng.uniform(-35.0, 55.0)
        row = {"door": (door, np.bool_(door), None)[t % 3],
               "temp": (temp, np.float32(temp), int(temp), np.int64(temp), None)[t % 5]}
        strict_state, actual = strict.step(strict_state, t, row)
        loose_state, expected = loose.step(loose_state, t, row)
        assert actual == expected, (t, row)


@pytest.mark.parametrize("wrap", [
    lambda data, known: Masked(data, known),
    lambda data, known: np.ma.array(data, mask=np.logical_not(known)),
])
@pytest.mark.parametrize("data, known", [
    (np.array([1.5, "x"], dtype=object), [True, False]),
    (["x", "x"], [False, False]),
])
def test_masked_payload_only_checks_known_values(wrap, data, known):
    x = Behavior.sampled([0.0], [[0.0, 0.0]])
    program = step_program({"x": x, "positive": x > 0}, {"x": x}, strict_inputs=True)
    _, out = program.step(program.init(), 0.0, {"x": wrap(data, known)})
    assert out["x"].dtype.kind == "f"
    assert out["x"].data.tolist() == [1.5 if known[0] else 0.0, 0.0]
    assert out["positive"].shape == (2,)
    assert out["positive"].mask.tolist() == np.logical_not(known).tolist()
    assert out["positive"].compressed().tolist() == ([True] if known[0] else [])


def test_masked_payload_checks_known_values_and_rejects_unmasked_object_arrays():
    x = Behavior.sampled([0.0], [[0.0, 0.0]])
    program = step_program(x, {"x": x}, strict_inputs=True)
    for value in (
        Masked([True, 1.5], [True, True]),
        Masked([1.5, np.inf], [True, True]),
        Masked(np.array(["x", 1.5], dtype=object), [True, False]),
        np.array([1.5, 2.5], dtype=object),
    ):
        with pytest.raises(step.StepInputTypeError, match="x"):
            program.step(program.init(), 0.0, {"x": value})


def test_masked_payload_in_batch(batch_backend):
    options, _ = batch_backend
    x = Behavior.sampled([0.0], [0.0])
    program = step_program({"x": x, "positive": x > 0}, {"x": x},
                           schedule="tick", strict_inputs=True, **options)
    _, out = program.step_batch(None, 0.0, {
        "x": Masked(np.array([1.5, "x"], dtype=object), [True, False]),
    }, row_ids=[0, 1])
    assert out["x"].data.tolist() == [1.5, 0.0]
    assert out["positive"].known.tolist() == [True, False]
    assert out["positive"].data[0].item() is True


@pytest.mark.parametrize("value", [[True, 7], (np.bool_(True), 7)])
def test_mixed_integer_sequence_is_invalid_in_step_replay_and_flow(value):
    x = Behavior(lambda _: value, dtype=int, shape=(2,))
    program = step_program(x, {"x": x}, schedule="tick", strict_inputs=True)
    with pytest.raises(step.StepInputTypeError, match="expected integer"):
        program.step(program.init(), 0.0, {"x": value})
    with pytest.raises(step.StepInputTypeError, match="expected integer"):
        program.replay([0.0])
    flow = StepFlow(program)
    before = flow.state
    with pytest.raises(step.StepInputTypeError, match="expected integer"):
        flow.step(StepInput(t=0.0, columns={"x": value}))
    assert flow.state is before


def test_refusal_skips_invalid_sequence_for_observers():
    x = Behavior.sampled([0.0], [[0, 0]])
    previous = x.prev()
    program = step_program(previous, {"x": x}, schedule="tick", strict_inputs=True,
                           refusal_observers=[previous])
    refused = program.refuse(program.init(), 0.0, {"x": [True, 7]})
    assert program.step(refused, 0.0, {"x": [1, 2]})[1] is None


def test_mixed_integer_batch_sequence_is_invalid(batch_backend):
    options, _ = batch_backend
    x = Behavior.sampled([0.0], [0])
    program = step_program(x, {"x": x}, schedule="tick", strict_inputs=True, **options)
    with pytest.raises(step.StepInputTypeError, match="expected integer"):
        program.step_batch(None, 0.0, {"x": [True, 7]}, row_ids=[0, 1])


@pytest.mark.parametrize("dtype, value", [
    (float, [[True, 7.5]]),
    (int, [[1, 2.0]]),
    (bool, [[True, 0]]),
])
def test_nested_sequences_use_scalar_rules(dtype, value):
    x = Behavior(lambda _: None, dtype=dtype, shape=(1, 2))
    program = step_program(x, {"x": x}, strict_inputs=True)
    with pytest.raises(step.StepInputTypeError, match="x"):
        program.step(program.init(), 0.0, {"x": value})


def test_large_python_integer_has_the_same_value_in_step_and_batch():
    x = Behavior.sampled([0.0], [0])
    program = step_program(x, {"x": x}, schedule="tick", strict_inputs=True)
    big = 2**100
    _, out = program.step_batch(None, 0.0, {"x": [big]}, row_ids=[0])
    assert out.known.tolist() == [True]
    assert out.data.tolist() == [program.step(program.init(), 0.0, {"x": big})[1]] == [big]


def test_unknown_scalar_placeholder_is_missing_for_vector_leaf():
    x = Behavior.sampled([0.0], [[0.0, 0.0]])
    for strict in (False, True):
        program = step_program(x, {"x": x}, strict_inputs=strict)
        _, out = program.step(program.init(), 0.0, {"x": Masked("unknown", False)})
        assert out is None

    class UnreadablePayload:
        def __array__(self, *args, **kwargs):
            pytest.fail("a wholly missing sample must never inspect its payload")

    _, out = program.step(program.init(), 0.0, {"x": Masked(UnreadablePayload(), np.array(False))})
    assert out is None
    _, out = program.step(program.init(), 0.0, {"x": Masked(["x", "x"], False)})
    assert out is None


def test_batch_unknown_scalar_mask_still_requires_row_axis(batch_backend):
    options, _ = batch_backend
    x = Behavior.sampled([0.0], [0.0])
    program = step_program(x > 0, {"x": x}, schedule="tick", strict_inputs=True, **options)
    _, out = program.step_batch(None, 0.0, {"x": Masked(["x", "x"], False)}, row_ids=[0, 1])
    assert out.known.tolist() == [False, False]
    with pytest.raises(step.StepInputTypeError, match="expected batch shape"):
        program.step_batch(None, 0.0, {"x": Masked("unknown", False)}, row_ids=[0, 1])


def test_ndarray_admission_checks_shape_and_dtype_without_repacking(monkeypatch):
    from retriever.rt._step._inputs import admit_input

    column = np.array([1.5, 2.5])
    invalid_type = np.array([True, True])
    dtype = np.dtype(float)
    isfinite = np.isfinite
    checked = []

    def record_isfinite(value):
        checked.append(value)
        return isfinite(value)

    with monkeypatch.context() as patch:
        patch.setattr(np, "isfinite", record_isfinite)
        patch.setattr(np, "asarray", lambda *a, **k: pytest.fail("already typed arrays need no conversion"))
        admitted, reason = admit_input(column, dtype, (), 2, None)
        assert admitted is column and reason is None
        assert admit_input(column, dtype, (), 3, None)[1].startswith("expected batch shape")
        assert admit_input(invalid_type, dtype, (), 2, None)[1].startswith("expected real")
    assert len(checked) == 1 and checked[0] is column


def test_batch_keeps_exact_integers_when_row_dtypes_mix_signs():
    x = Behavior.sampled([0.0], [0])
    program = step_program(x, {"x": x}, schedule="tick", strict_inputs=True)
    values = [-1, np.uint64(2**64 - 1)]
    expected = [program.step(program.init(), 0.0, {"x": value})[1] for value in values]
    _, out = program.step_batch(None, 0.0, {"x": values}, row_ids=[0, 1])
    assert out.known.tolist() == [True, True]
    assert out.data.tolist() == [-1, 2**64 - 1] == expected
