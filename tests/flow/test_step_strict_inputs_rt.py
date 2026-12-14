import pickle
from array import array
from collections import deque
from ctypes import c_short, py_object

import numpy as np
import pytest

from retriever import Behavior, behavior, event_stream
from retriever.flow import StepFlow, StepInput
from retriever.rt import step
from retriever.rt.step import Masked, StepInputError, step_program


@pytest.mark.parametrize("source", ["sampled", "hold"])
def test_strict_scheduled_declaration_applies_when_bound(source):
    leaf = behavior([], times=[]) if source == "sampled" else event_stream([], times=[]).hold()
    view = behavior(leaf.on([]).on([]), dtype=bool, shape=())
    discovered = step_program(view, schedule="tick", strict_inputs=True)
    name = f"{source}0"
    assert discovered.inputs[name] is leaf
    assert discovered.step(discovered.init(), 0.0, {name: "abc"})[1] == "abc"

    explicit = step_program(view, inputs={"x": view}, schedule="tick", strict_inputs=True)
    with pytest.raises(step.StepInputTypeError):
        explicit.step(explicit.init(), 0.0, {"x": "abc"})


def test_strict_discovered_input_uses_shape_declared_on_leaf():
    leaf = Behavior.sampled([], np.empty((0, 2), dtype=bool), initial=np.array([True]))
    program = step_program(behavior(leaf.on([]), shape=(2,)), schedule="tick", strict_inputs=True)
    assert program.inputs["sampled0"] is leaf
    assert leaf.dtype == np.dtype(bool)
    assert leaf.shape is None
    np.testing.assert_array_equal(program.step(program.init(), 0.0, {"sampled0": [True]})[1], [True])
    _, batch = program.step_batch(None, 0.0, {"sampled0": [[True], [False]]}, row_ids=[10, 20])
    np.testing.assert_array_equal(batch.data, [[True], [False]])
    assert np.all(batch.known)

    declared = behavior(leaf, shape=(2,))
    program = step_program(declared.on([]), schedule="tick", strict_inputs=True)
    assert program.inputs["sampled0"] is declared
    with pytest.raises(step.StepInputTypeError, match="expected sample shape"):
        program.step(program.init(), 0.0, {"sampled0": [True]})
    with pytest.raises(step.StepInputTypeError, match="expected .*shape"):
        program.step_batch(None, 0.0, {"sampled0": [[True], [False]]}, row_ids=[10, 20])


@pytest.mark.parametrize("declared", [False, True])
def test_strict_named_hold_uses_its_own_metadata(declared):
    hold = event_stream([], times=[]).hold()
    if declared:
        hold = behavior(hold, dtype=bool)
    view = behavior(hold.on([]).on([]), dtype=bool)
    outputs = {"plain": hold, "view": view}
    program = step_program(outputs, inputs={"x": hold}, schedule="tick", strict_inputs=True)
    assert program.inputs["x"] is hold
    if declared:
        with pytest.raises(step.StepInputTypeError):
            program.step(program.init(), 0.0, {"x": "abc"})
        discovered = step_program(view, schedule="tick", strict_inputs=True)
        with pytest.raises(step.StepInputTypeError):
            discovered.step(discovered.init(), 0.0, {"hold0": "abc"})
    else:
        assert program.step(program.init(), 0.0, {"x": "abc"})[1] == {
            "plain": "abc", "view": "abc",
        }


@pytest.mark.parametrize("op", ["running_max", "running_min"])
def test_strict_running_extrema_keep_uint64_on_batch_feedback(op):
    x = Behavior.sampled([0.0], np.array([0], dtype=np.uint64))
    program = step_program(getattr(x, op)(), {"x": x}, schedule="tick", strict_inputs=True)
    top = 2**64 - 1
    single = program.init()
    batch = None
    for t in (0.0, 1.0):
        single, expected = program.step(single, t, {"x": top})
        batch, out = program.step_batch(batch, t, {"x": [1, top]}, row_ids=[0, 1])
    _, out = program.step_batch(batch, 2.0, {"x": out}, row_ids=[0, 1])
    assert out.data.dtype == np.uint64
    assert out.data.tolist() == [1, expected] == [1, top]
    assert out.known.tolist() == [True, True]


@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize("container", ["deque", "generator", "set"])
def test_strict_rejects_unsupported_containers(batched, container):
    x = Behavior.sampled([0.0], [[0.0, 0.0]])
    program = step_program(x, {"x": x}, schedule="tick", strict_inputs=True)
    make = {"deque": deque, "generator": lambda values: (v for v in values), "set": set}[container]
    value = make([2**53 + 1, 1.0])
    if batched:
        value = [value] if container == "set" else make([value])
    with pytest.raises(step.StepInputTypeError) as error:
        if batched:
            program.step_batch(None, 0.0, {"x": value}, row_ids=[0])
        else:
            program.step(program.init(), 0.0, {"x": value})
    assert error.value.invalid == {
        "x": f"unsupported input type {container}; pass a built-in number, list, tuple or array"
    }


class WrongInt(int):
    def __int__(self):
        pytest.fail("an integer subclass conversion must not run")


class WrongFloat(float):
    def __float__(self):
        pytest.fail("a float subclass conversion must not run")


class WrongNumpyInt(np.int64):
    def __int__(self):
        pytest.fail("a NumPy scalar subclass conversion must not run")


class TailHidden(list):
    def __iter__(self):
        return iter(self[:1])


class TailHiddenTuple(tuple):
    def __iter__(self):
        return iter(self[:1])


class WrongShape(np.ndarray):
    @property
    def shape(self):
        return (2,)


class PretendArray:
    @property
    def __class__(self):
        return np.ndarray

    def __array__(self, *args, **kwargs):
        pytest.fail("array conversion must not run on a foreign type")


class WrongMaskedShape(np.ma.MaskedArray):
    @property
    def shape(self):
        pytest.fail("read shape only after normalizing a masked array")


def _strict_identity(value, dtype, shape, batched):
    x = Behavior(lambda _: None, dtype=dtype, shape=shape)
    program = step_program(x, {"x": x}, schedule="tick", strict_inputs=True)
    if batched:
        return program.step_batch(None, 0.0, {"x": value}, row_ids=[0])[1]
    return program.step(program.init(), 0.0, {"x": value})[1]


@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize(("value", "dtype", "shape"), [
    (WrongInt(65536), np.int16, ()),
    (WrongFloat(1.1), np.float32, ()),
    (WrongNumpyInt(1), np.int16, ()),
    (TailHidden([1, 65536]), np.int16, (2,)),
    (TailHiddenTuple([1, 65536]), np.int16, (2,)),
    (PretendArray(), np.int16, ()),
])
def test_strict_rejects_subclasses_before_conversion(batched, value, dtype, shape):
    with pytest.raises(step.StepInputTypeError) as error:
        _strict_identity([value] if batched else value, dtype, shape, batched)
    assert error.value.invalid == {
        "x": f"unsupported input type {type(value).__name__}; pass a built-in number, list, tuple or array"
    }


@pytest.mark.parametrize("batched", [False, True])
def test_strict_array_shape_comes_from_base_array(batched):
    value = np.array([42], dtype=np.int16).view(WrongShape)
    column = [[value]] if batched else [value]
    with pytest.raises(step.StepInputTypeError, match="expected (batch|sample) shape"):
        _strict_identity(column, np.int16, (1, 2), batched)
    out = _strict_identity(column, np.int16, (1, 1), batched)
    assert (out.data if batched else out).tolist() == ([[[42]]] if batched else [[42]])


@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize("known", [
    np.ma.array([True, True], mask=[False, True]),
    Masked(False, True),
    [True, 1],
    np.array([1, 0]),
    (True, False),
])
def test_strict_rejects_invalid_known_operands(batched, known):
    column = Masked([[3, 99]] if batched else [3, 99], known)
    with pytest.raises(step.StepInputTypeError) as error:
        _strict_identity(column, np.int16, (2,), batched)
    assert error.value.invalid == {"x": "one mask per column; pass one Masked or one masked array"}


@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize("cyclic", [False, True])
def test_strict_rejects_excessive_sequence_depth(batched, cyclic):
    value = []
    if cyclic:
        value.append(value)
    else:
        for _ in range(2000):
            value = [value]
    with pytest.raises(step.StepInputTypeError, match="expected (batch|sample) shape"):
        _strict_identity([value] if batched else value, np.int16, (2,), batched)


@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize("value", [py_object(5), np.array(5, dtype=object)])
def test_strict_rejects_unmasked_object_array_and_buffer_at_any_depth(batched, value):
    with pytest.raises(step.StepInputTypeError) as error:
        _strict_identity([value] if batched else value, np.int64, (), batched)
    assert error.value.invalid == {"x": "expected integer, got dtype object"}
    shaped = [value] if batched else value
    out = _strict_identity(Masked(shaped, True), np.int64, (), batched)
    assert (out.data.tolist() if batched else out) == ([5] if batched else 5)


@pytest.mark.parametrize("batched", [False, True])
def test_strict_accepts_matrix_and_masked_array(batched):
    with pytest.warns(PendingDeprecationWarning):
        matrix = np.matrix([[1, 2]])
    data = np.ma.array([[1, 99]], mask=[[False, True]])
    if batched:
        matrix, data = [matrix], data[None]
    out = _strict_identity(matrix, np.int64, (1, 2), batched)
    assert (out.data if batched else out).tolist() == ([[[1, 2]]] if batched else [[1, 2]])
    out = _strict_identity(data, np.int64, (1, 2), batched)
    assert out.data.tolist() == ([[[1, 0]]] if batched else [[1, 0]])
    assert (out.known if batched else ~out.mask).tolist() == ([[[True, False]]] if batched else [[True, False]])


@pytest.mark.parametrize("batched", [False, True])
def test_strict_masked_array_without_mask_uses_base_shape(batched):
    data = np.ma.array([[42]] if batched else [42]).view(WrongMaskedShape)
    out = _strict_identity(data, np.int16, (1,), batched)
    assert (out.data if batched else out).tolist() == ([[42]] if batched else [42])


@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize("case", ["masked-in-list", "masked-array-in-tuple", "wrapped-array", "wrapped-masked"])
def test_strict_rejects_nested_masks(batched, case):
    row = np.ma.array([1., 99.], mask=[False, True])
    if case == "masked-in-list":
        dtype, shape = np.bool_, (1, 2, 2)
        value = [Masked([False, True], [True, False])]
        column = [value] if batched else value
    elif case == "masked-array-in-tuple":
        dtype, shape = np.float64, (1, 2)
        column = [(row,)] if batched else (row,)
    elif case == "wrapped-array":
        dtype, shape = np.float64, (2,)
        column = Masked(row[None] if batched else row, True)
    else:
        dtype, shape = np.float64, (2,)
        inner = Masked([[1., 99.]] if batched else [1., 99.], [True, False])
        column = Masked(inner, False)
    x = Behavior(lambda _: None, dtype=dtype, shape=shape)
    program = step_program(x, {"x": x}, schedule="tick", strict_inputs=True)
    with pytest.raises(step.StepInputTypeError) as error:
        if batched:
            program.step_batch(None, 0.0, {"x": column}, row_ids=[0])
        else:
            program.step(program.init(), 0.0, {"x": column})
    assert error.value.invalid == {"x": "one mask per column; pass one Masked or one masked array"}


@pytest.mark.parametrize(("dtype", "shape", "raw", "expected"), [
    (np.uint8, (2,), b"\x01\x02", [1, 2]),
    (np.uint8, (2,), np.bytes_(b"\x01\x02"), [1, 2]),
    (np.uint8, (2,), bytearray(b"\x01\x02"), [1, 2]),
    (np.int16, (), c_short(12), 12),
])
def test_strict_buffer_exporters_match_memoryview(dtype, shape, raw, expected):
    x = Behavior(lambda _: None, dtype=dtype, shape=shape)
    program = step_program(x, {"x": x}, schedule="tick", strict_inputs=True)
    for value in (memoryview(raw), raw):
        _, single = program.step(program.init(), 0.0, {"x": value})
        _, batch = program.step_batch(None, 0.0, {"x": [value]}, row_ids=[0])
        assert np.asarray(single).tolist() == expected
        assert batch.data.tolist() == [expected]


@pytest.mark.filterwarnings("error::RuntimeWarning")
@pytest.mark.parametrize("batched", [False, True])
def test_strict_integer_overflow_reports_column_error(batched):
    dtype = np.dtype(np.longdouble)
    x = Behavior(lambda _: None, dtype=dtype, shape=())
    program = step_program(x, {"x": x}, schedule="tick", strict_inputs=True)
    value = 2 ** np.finfo(dtype).maxexp
    with pytest.raises(step.StepInputTypeError) as error:
        if batched:
            program.step_batch(None, 0.0, {"x": [value]}, row_ids=[0])
        else:
            program.step(program.init(), 0.0, {"x": value})
    assert error.value.invalid == {"x": f"integer not exactly representable as {dtype.name}"}


def test_strict_inputs_do_not_check_apply_return_dtype():
    x = Behavior.sampled([0.0], [False])
    output = x.apply(lambda _: np.array([-1], dtype=np.int8), dtype=np.uint64, shape=(1,))
    program = step_program(output, {"x": x}, schedule="tick", strict_inputs=True)
    _, single = program.step(program.init(), 0.0, {"x": True})
    _, batch = program.step_batch(None, 0.0, {"x": [True]}, row_ids=[0])
    assert single.tolist() == [-1]
    assert batch.data.tolist() == [[-1]]


@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize("buffer", ["array", "memoryview"])
def test_strict_masked_numeric_buffers(batched, buffer):
    shape = (2,) if buffer == "memoryview" or not batched else ()
    x = Behavior(lambda _: None, dtype=np.float64, shape=shape)
    program = step_program(x, {"x": x}, schedule="tick", strict_inputs=True)
    if buffer == "array":
        data = array("d", [1.0, 99.0])
    else:
        data = memoryview(np.array([[1.0, 99.0]] if batched else [1.0, 99.0]))
    value = Masked(data, [True, False])
    if batched:
        _, out = program.step_batch(None, 0.0, {"x": value}, row_ids=[0] if shape else [0, 1])
        payload, known = out.data, out.known
    else:
        _, out = program.step(program.init(), 0.0, {"x": value})
        payload, known = out.data, ~out.mask
    np.testing.assert_array_equal(payload.ravel(), [1.0, 0.0])
    np.testing.assert_array_equal(known.ravel(), [True, False])


def test_strict_object_leaf_retains_default_masked_payload_and_arithmetic():
    x = Behavior(lambda _: None, dtype=object, shape=(2,))
    for strict in (False, True):
        program = step_program({"leaf": x, "sum": x + 1}, {"x": x}, schedule="tick", strict_inputs=strict)
        data = np.array([1, 999], dtype=object)
        _, single = program.step(program.init(), 0.0, {"x": Masked(data, [True, False])})
        _, batch = program.step_batch(None, 0.0, {"x": Masked(data[None], [True, False])}, row_ids=[0])
        for name, values in (("leaf", [1, 999]), ("sum", [2, 1000])):
            assert single[name].data.dtype == batch[name].data.dtype == object
            assert single[name].data.tolist() == values
            assert batch[name].data.tolist() == [values]
            assert single[name].mask.tolist() == [False, True]
            assert batch[name].known.tolist() == [[True, False]]


def test_strict_batch_preserves_agreed_non_native_dtype():
    dtype = np.dtype(">i2")
    x = Behavior(lambda _: None, dtype=dtype, shape=(2,))
    program = step_program(x, {"x": x}, schedule="tick", strict_inputs=True)
    value = np.array([3, 2], dtype=dtype)
    _, single = program.step(program.init(), 0.0, {"x": value})
    state, batch = program.step_batch(None, 0.0, {"x": value[None]}, row_ids=[0])
    _, feedback = program.step_batch(state, 1.0, {"x": batch}, row_ids=[0])
    assert single.dtype == batch.data.dtype == feedback.data.dtype == dtype
    assert feedback.data.tobytes() == value.tobytes()


@pytest.mark.parametrize("small", [1, -1])
def test_strict_batch_checks_declared_dtype_before_promoting_mixed_rows(small):
    x = Behavior.sampled([0.0], [False])
    top = 2**64 - 1
    output = x.apply(lambda high: top if high else small, dtype=np.uint64, shape=())
    program = step_program(output, {"x": x}, schedule="tick", strict_inputs=True)
    if small < 0:
        with pytest.raises(ValueError, match=r"^step_batch: output precision: "):
            program.step_batch(None, 0.0, {"x": [False, True]}, row_ids=[0, 1])
        return

    _, batch = program.step_batch(None, 0.0, {"x": [False, True]}, row_ids=[0, 1])
    assert batch.data.dtype == np.uint64
    assert batch.data.tolist() == [small, top]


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
    ("door", "0", "unsupported input type str"),
    ("door", 0, "expected bool"),
    ("door", 1, "expected bool"),
    ("door", "false", "unsupported input type str"),
    ("door", float("nan"), "expected bool"),
    ("door", [False], "expected sample shape ()"),
    ("temp", float("inf"), "expected finite"),
    ("temp", float("-inf"), "expected finite"),
    ("temp", float("nan"), "expected finite"),
    ("temp", [21.0], "expected sample shape ()"),
    ("temp", "21", "unsupported input type str"),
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
    for value in (4, np.int32(-1), np.uint16(3), 2**63 - 1):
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
    asarray = np.asarray
    checked = []
    normalized = []

    def record_isfinite(value):
        checked.append(value)
        return isfinite(value)

    def record_asarray(value):
        normalized.append(value)
        result = asarray(value)
        assert result is value
        return result

    with monkeypatch.context() as patch:
        patch.setattr(np, "isfinite", record_isfinite)
        patch.setattr(np, "asarray", record_asarray)
        admitted, reason = admit_input(column, dtype, (), 2, None)
        assert admitted is column and reason is None
        assert admit_input(column, dtype, (), 3, None)[1].startswith("expected batch shape")
        assert admit_input(invalid_type, dtype, (), 2, None)[1].startswith("expected real")
    assert len(checked) == 1 and checked[0] is column
    assert len(normalized) == 3 and all(a is b for a, b in zip(normalized, (column, column, invalid_type)))


def test_strict_batch_output_can_feed_the_next_step(batch_backend):
    options, _ = batch_backend
    x = Behavior.sampled([0.0], [0])
    program = step_program(x, {"x": x}, schedule="tick", strict_inputs=True, **options)
    values = [-1, np.uint64(2**63 - 1), None]
    expected = [program.step(program.init(), 0.0, {"x": value})[1] for value in values]
    ids = [0, 1, 2]
    state, out = program.step_batch(None, 0.0, {"x": Masked(values, [True, True, False])}, row_ids=ids)
    _, fed_back = program.step_batch(state, 1.0, {"x": out}, row_ids=ids)
    if options["backend"] == "torch":
        assert all(isinstance(result, Masked) for result in expected)
        assert [result.known.item() for result in expected] == [True, True, False]
        expected = [result.data.item() if result.known.item() else None for result in expected]
    assert expected == [-1, 2**63 - 1, None]
    for result in (out, fed_back):
        assert str(result.data.dtype).split(".")[-1] == "int64"
        assert result.known.tolist() == [True, True, False]
        assert result.data.tolist() == [-1, 2**63 - 1, 0]


def test_strict_batch_rejects_masked_foreign_type_before_shape(batch_backend):
    options, _ = batch_backend
    x = Behavior.sampled([0.0], [0.0])
    program = step_program(x, {"x": x}, schedule="tick", strict_inputs=True, **options)
    with pytest.raises(step.StepInputTypeError, match="unsupported input type PretendArray"):
        program.step_batch(None, 0.0, {"x": Masked(PretendArray(), True)}, row_ids=[0])


@pytest.mark.parametrize("dtype, value, reason", [
    ("int64", 2**100, "integer out of range for int64"),
    ("int64", np.uint64(2**64 - 1), "integer out of range for int64"),
    ("uint8", -1, "integer out of range for uint8"),
    ("int8", np.int16(128), "integer out of range for int8"),
    ("float64", 2**53 + 1, "integer not exactly representable as float64"),
    ("float32", np.int64(2**24 + 1), "integer not exactly representable as float32"),
    ("float32", 0.1, "float not exactly representable as float32"),
    ("float16", np.float64(1e100), "float not exactly representable as float16"),
    ("float16", np.float64(2.0**-30), "float not exactly representable as float16"),
])
def test_strict_rejects_values_outside_the_declared_dtype(dtype, value, reason):
    x = Behavior(lambda _: None, dtype=np.dtype(dtype), shape=())
    program = step_program(x, {"x": x}, schedule="tick", strict_inputs=True)
    with pytest.raises(step.StepInputTypeError) as single:
        program.step(program.init(), 0.0, {"x": value})
    assert single.value.invalid == {"x": reason}
    for column in ([value], np.array([value]), Masked([value, None], [True, False])):
        ids = list(range(len(column.data if isinstance(column, Masked) else column)))
        if isinstance(column, np.ndarray) and column.dtype.kind == "O":
            continue  # An unmasked object ndarray is rejected by its dtype.
        with pytest.raises(step.StepInputTypeError) as batch:
            program.step_batch(None, 0.0, {"x": column}, row_ids=ids)
        assert batch.value.invalid == single.value.invalid


def _vector_results(program, value):
    single = program.step(program.init(), 0.0, {"x": value})[1]
    column = Masked([value.data], [value.known]) if isinstance(value, Masked) else [value]
    batch = program.step_batch(None, 0.0, {"x": column}, row_ids=[0])[1]
    return single, batch


@pytest.mark.parametrize("dtype, value", [
    ("float64", np.float32(0.1)),
    ("float64", 2**53 + 2),
    ("float32", np.float64(1.25)),
    ("int8", np.uint64(127)),
    ("uint64", np.uint64(2**64 - 1)),
])
def test_strict_casts_exact_values_to_the_declared_dtype(dtype, value):
    x = Behavior(lambda _: None, dtype=np.dtype(dtype), shape=(1,))
    program = step_program(x, {"x": x}, schedule="tick", strict_inputs=True)
    single, batch = _vector_results(program, np.array([value]))
    assert single.dtype == batch.data.dtype == np.dtype(dtype)
    assert single.tolist() == batch.data[0].tolist() == [value]
    assert batch.known.tolist() == [[True]]


@pytest.mark.parametrize("division", [True, False])
def test_strict_division_zero_fills_unknown_integer_lanes(division):
    x = Behavior.sampled([0.0], [[0, 0]])
    program = step_program(1 / x if division else x / 2, {"x": x},
                           schedule="tick", strict_inputs=True)
    for value, expected in [(2**100, None), (2, 0.5 if division else 1.0)]:
        masked = Masked([value, "ignored"], [True, False])
        if expected is None:
            with pytest.raises(step.StepInputTypeError, match="integer out of range for int64"):
                program.step(program.init(), 0.0, {"x": masked})
            with pytest.raises(step.StepInputTypeError, match="integer out of range for int64"):
                program.step_batch(None, 0.0, {"x": Masked([masked.data], [masked.known])}, row_ids=[0])
        else:
            single, batch = _vector_results(program, masked)
            assert single.tolist() == [expected, None]
            assert batch.data[0, 0] == expected and batch.known.tolist() == [[True, False]]


@pytest.mark.parametrize("integer_leaf", [False, True])
def test_strict_rejects_mixed_integers_before_arithmetic(integer_leaf):
    if integer_leaf:
        x = Behavior.sampled([0.0], [[0, 0]])
        output = x + 2
        column = [-1, np.uint64(2**64 - 1)]
        reason = "integer out of range for int64"
    else:
        x = Behavior.sampled([0.0], [[0., 0., 0.]])
        output = x > 2**53
        column = Masked(np.array([np.uint64(2**53 + 1), np.int64(-1), 0], dtype=object),
                        [True, True, False])
        reason = "integer not exactly representable as float64"
    program = step_program(output, {"x": x}, schedule="tick", strict_inputs=True)
    with pytest.raises(step.StepInputTypeError, match=reason):
        program.step(program.init(), 0.0, {"x": column})
    batch = Masked(column.data[None], [column.known]) if isinstance(column, Masked) else [column]
    with pytest.raises(step.StepInputTypeError, match=reason):
        program.step_batch(None, 0.0, {"x": batch}, row_ids=[0])


def test_matrix_batch_uses_base_array_rows():
    x = Behavior.sampled([0.0], [[0., 0.]])
    program = step_program({"x": x, "lane": x[1]}, {"x": x}, schedule="tick", strict_inputs=True)
    with pytest.warns(PendingDeprecationWarning):
        matrix = np.matrix([[1., 3.], [2., 4.]])
    _, batch = program.step_batch(None, 0.0, {"x": matrix}, row_ids=[0, 1])
    assert batch["x"].data.tolist() == [[1., 3.], [2., 4.]]
    assert batch["lane"].data.tolist() == [
        program.step(program.init(), 0.0, {"x": row})[1]["lane"] for row in np.asarray(matrix)]


def test_strict_masked_sequence_does_not_convert_unknown_elements():
    class Unknown:
        def __array__(self, *args, **kwargs):
            raise RuntimeError("unknown payload touched")

    x = Behavior.sampled([0.0], [[0., 0.]])
    program = step_program(x > 0, {"x": x}, schedule="tick", strict_inputs=True)
    single, batch = _vector_results(program, Masked([1.5, Unknown()], [True, False]))
    assert single.tolist() == [True, None]
    assert batch.known.tolist() == [[True, False]]
    scalar = Behavior.sampled([0.0], [0.])
    p = step_program(scalar > 0, {"x": scalar}, schedule="tick", strict_inputs=True)
    _, out = p.step_batch(None, 0.0, {"x": Masked([1.5, Unknown()], [True, False])}, row_ids=[0, 1])
    assert out.data.tolist() == [True, False]
    assert out.known.tolist() == [True, False]
    with pytest.raises(step.StepInputTypeError, match="expected sample shape"):
        program.step(program.init(), 0.0, {"x": Masked([1.5, Unknown(), Unknown()], [True, False])})


@pytest.mark.parametrize("wrap", [
    lambda data, fields: fields,
    lambda data, fields: np.ma.array(fields, mask=[False, True]),
    lambda data, fields: Masked(data, np.ma.make_mask_none(data.shape, fields.dtype)),
])
def test_structured_payloads_and_field_masks_report_column_error(wrap):
    x = Behavior.sampled([0.0], [[0., 0.]])
    program = step_program(x, {"x": x}, schedule="tick", strict_inputs=True)
    fields = np.array([(1, 1.), (2, 2.)], dtype=[("i", "i2"), ("f", "f4")])
    for batch in (False, True):
        value = wrap(np.ones_like(fields, dtype=float), fields)
        if batch:
            value = Masked(value.data[None], value.known[None]) if isinstance(value, Masked) else value[None]
        with pytest.raises(step.StepInputTypeError) as error:
            if batch:
                program.step_batch(None, 0.0, {"x": value}, row_ids=[0])
            else:
                program.step(program.init(), 0.0, {"x": value})
        reason = ("one mask per column; pass one Masked or one masked array" if isinstance(value, Masked)
                  else "structured dtypes are not supported")
        assert error.value.invalid == {"x": reason}


@pytest.mark.parametrize("payload_dtype", [np.int8, np.float32, object])
def test_entirely_unknown_column_uses_the_declared_dtype(payload_dtype):
    x = Behavior.sampled([0.0], [[0., 0.]])
    program = step_program(x, {"x": x}, schedule="tick", strict_inputs=True)
    single, batch = _vector_results(program, Masked(np.array([4, 5], dtype=payload_dtype), [False, False]))
    assert single.dtype == batch.data.dtype == np.dtype("float64")
    assert single.data.tolist() == batch.data[0].tolist() == [0., 0.]
    assert single.mask.tolist() == [True, True]
    assert batch.known.tolist() == [[False, False]]


@pytest.mark.parametrize("dtype", [object, float, None])
def test_strict_scalar_missing_placeholder_applies_to_every_leaf(dtype):
    x = Behavior(lambda _: None, dtype=dtype, shape=(2,))
    program = step_program(x, {"x": x}, schedule="tick", strict_inputs=True)
    _, output = program.step(program.init(), 0.0, {"x": Masked(["x", "y"], False)})
    assert output is None
