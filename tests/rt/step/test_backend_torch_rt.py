import operator
import subprocess
import sys
from contextlib import contextmanager, nullcontext

import numpy as np
import pytest

from retriever import Behavior, event_stream
from retriever.flow import always, sequence
from retriever.flow.types import TimedBuffer
from retriever.rt._step._torch import TorchKernels
from retriever.rt.step import (
    FirstTicks, Masked, StepCompileError, StepInputTypeError, StepProgram, step_parity, step_program,
)


@pytest.fixture(params=["cpu", "cuda"])
def tensor_device(request):
    torch = pytest.importorskip("torch")
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    device = torch.device("cuda", torch.cuda.current_device()) if request.param == "cuda" else torch.device("cpu")
    return torch, device


class ForeignArray:
    """Expose only the DLPack protocol; fail if the capsule is requested twice."""

    def __init__(self, tensor):
        self.tensor = tensor
        self.exports = 0

    def __dlpack_device__(self):
        return self.tensor.__dlpack_device__()

    def __dlpack__(self, stream=None):
        self.exports += 1
        assert self.exports == 1
        return self.tensor.__dlpack__(stream=stream)


@pytest.mark.parametrize("batched", [False, True])
def test_strict_inputs_reject_foreign_producers_without_importing(tensor_device, batched):
    torch, device = tensor_device
    x = Behavior.sampled([0.0], [1.0])
    program = step_program(x, {"x": x}, schedule="tick", backend="torch", strict_inputs=True)
    data = torch.tensor([1.0] if batched else 1.0, dtype=torch.float64, device=device)
    foreign = ForeignArray(data)

    def run(value):
        if batched:
            return program.step_batch(None, 0.0, {"x": value}, row_ids=[0])[1]
        return program.step(program.init(), 0.0, {"x": value})[1]

    for value in (foreign, Masked(foreign, True)):
        with pytest.raises(StepInputTypeError, match="unsupported input type ForeignArray"):
            run(value)
    assert foreign.exports == 0
    result = run(Masked(data, torch.ones_like(data, dtype=torch.bool)))
    assert result.data.device == device
    assert result.data.tolist() == ([1.0] if batched else 1.0)


def assert_same_value(result, expected, device, *, relative_eps=0):
    assert result.data.device == result.known.device == device
    data, known = result.data.cpu().numpy(), result.known.cpu().numpy()
    assert known.dtype == np.bool_ and data.shape == known.shape
    if expected is None:
        assert not known.any()
    else:
        expected = np.ma.asarray(expected)
        assert data.dtype == expected.dtype
        np.testing.assert_array_equal(known, ~np.ma.getmaskarray(expected))
        if relative_eps:
            np.testing.assert_allclose(data[known], expected.data[known],
                                       rtol=relative_eps * np.finfo(data.dtype).eps, atol=0)
        else:
            np.testing.assert_array_equal(data[known], expected.data[known])


@pytest.mark.parametrize("explicit", [False, True], ids=["infer", "explicit"])
def test_step_program_torch_ingests_foreign_arrays_and_masks(tensor_device, explicit):
    torch, device = tensor_device
    sample = torch.tensor([1.0, float("nan"), -1.0], device=device, dtype=torch.float64)
    raw = ForeignArray(sample)
    data, known = TorchKernels().ingest(raw)
    assert raw.exports == 1
    assert data.device == sample.device and data.data_ptr() == sample.data_ptr()
    assert known.tolist() == [True, False, True]

    x = Behavior.sampled([0.0], [[0.0, 0.0, 0.0]])
    positive = x > 0.0
    outputs = {"x": x, "positive": positive, "missing": x.is_missing(),
               "logic": (~positive | x.is_set()) & ~x.is_missing(),
               "any": positive.any(), "all": positive.all()}
    args = {"inputs": {"x": x}, "schedule": "tick"}
    program = StepProgram(outputs, **args, backend="torch", device=device if explicit else None)
    reference = step_program(outputs, **args)
    raw = ForeignArray(sample)
    mask = [True, True, False]
    _, actual = program.step(program.init(), 0.0, {"x": Masked(raw, mask)})
    assert raw.exports == 1
    _, expected = reference.step(reference.init(), 0.0, {"x": Masked(sample.cpu().numpy(), mask)})
    for name in outputs:
        assert_same_value(actual[name], expected[name], device)
    assert actual["missing"].data.tolist() == [False, True, True]
    assert actual["any"].data.item() and not actual["all"].known.item()


@pytest.mark.parametrize("schedule", ["own", "tick"])
@pytest.mark.parametrize("origin", [0.0, 1_700_000_000.0], ids=["relative", "epoch"])
def test_step_program_torch_continuous_held_for(tensor_device, schedule, origin):
    torch, device = tensor_device
    # False and NaN interrupt different lanes. A wholly missing row interrupts both.
    times = [origin + dt for dt in (0.0, 0.24, 0.4999995, 0.5000005, 0.75, 1.26, 1.28, 1.79)]
    rows = [[1.0, 1.0], [1.0, 0.0], [1.0, 1.0], [1.0, float("nan")],
            [1.0, 1.0], [1.0, 1.0], None, [1.0, 1.0]]
    x = Behavior.sampled(times, np.zeros((len(times), 2)))
    gate = x > 0.0
    outputs = {"held": gate.held_for(0.5), "early": gate.held_for(0.5, eps=1e-6),
               "elapsed": gate.held_time(), "time": Behavior.time()}
    cpu = step_program(outputs, inputs={"x": x}, schedule=schedule)
    gpu = step_program(outputs, inputs={"x": x}, schedule=schedule, backend="torch")
    a, b = cpu.init(), gpu.init()
    trace, early = [], []
    for t, row in zip(times, rows):
        host = np.array(row) if row is not None else None
        tensor = torch.as_tensor(host, device=device) if host is not None else None
        a, want = cpu.step(a, t, {"x": host})
        b, got = gpu.step(b, t, {"x": tensor})
        for key in outputs:
            assert_same_value(got[key], want[key], device)
        trace.append(got["held"].data.tolist())
        early.append(got["early"].data.tolist())
    assert trace == [[False, False], [False, False], [False, False], [True, False],
                     [True, False], [True, True], [False, False], [False, False]]
    assert early[2] == [True, False] != trace[2]
    assert all(slot[0].dtype == torch.float64 and slot[0].device == device for slot in b.slots)


def test_step_program_torch_keeps_own_schedule_and_state(tensor_device):
    torch, device = tensor_device
    x = Behavior.sampled([0.0, 0.75], [True, True])
    program = step_program(x.held_for(0.5), backend="torch", device=device)
    cpu = step_program(x.held_for(0.5))
    times = [0.0, 0.6, 0.75, 0.8]
    _, expected = cpu.replay(times)
    _, actual = program.replay(times)
    assert expected == [False, False, True, True]
    for result, want in zip(actual, expected):
        assert_same_value(result, want, device)

    state, result = program.step(program.init(), 0.0, {"sampled0": torch.tensor(True, device=device)})
    result.data.fill_(True)
    _, skipped = program.step(state, 0.6, {"sampled0": True})
    assert_same_value(skipped, False, device)


def test_torch_select_scalar_control_masks_only_the_chosen_branch(tensor_device):
    torch, device = tensor_device
    control = Behavior.sampled([0], [True])
    a = Behavior.constant([1.0, np.nan, 3.0])
    b = Behavior.constant([np.nan, 5.0, 6.0])
    program = step_program(Behavior.select(control, a, b), backend="torch", device=device)

    state = program.init()
    for t, (gate, expected) in enumerate([
        (True, np.ma.array([1.0, 0.0, 3.0], mask=[0, 1, 0])),
        (False, np.ma.array([0.0, 5.0, 6.0], mask=[1, 0, 0])),
        (None, np.ma.masked_all(3)),
    ]):
        value = Masked(torch.tensor(gate is not False, device=device), gate is not None)
        state, actual = program.step(state, t, {"sampled0": value})
        assert_same_value(actual, expected, device)


@pytest.mark.parametrize("a", [False, None], ids=["bool", "missing"])
def test_torch_select_array_control_broadcasts_scalar_bool_branches(tensor_device, a):
    _, device = tensor_device
    control = Behavior.constant(np.ma.array([[True, False], [False, True]], mask=[[0, 0], [0, 1]]))
    selected = Behavior.select(control, Behavior.constant(a), Behavior.constant(True))
    program = step_program(selected, backend="torch", device=device)

    _, actual = program.step(program.init(), 0, {})
    expected = np.ma.array([[False, True], [True, False]], mask=[[a is None, False], [False, True]])
    assert_same_value(actual, expected, device)


def test_torch_select_live_batch_broadcasts_within_each_row(tensor_device):
    torch, device = tensor_device
    control = Behavior.sampled([0], [[True, False]])
    a = Behavior.sampled([0], [1.0])
    b = Behavior.sampled([0], [2.0])
    program = step_program(Behavior.select(control, a, b), inputs={"control": control, "a": a, "b": b},
                           schedule="tick", backend="torch", device=device)
    ticks = [
        ([11, 22], [[True, False], [False, True]], [1.0, 2.0], [np.nan, 4.0],
         [[1.0, np.nan], [4.0, 2.0]]),
        ([22, 11], [[True, False], [False, False]], [5.0, np.nan], [6.0, 7.0],
         [[5.0, 6.0], [7.0, 7.0]]),
        ([33, 22], [[False, True], [True, False]], [8.0, np.nan], [9.0, 10.0],
         [[9.0, np.nan], [np.nan, 10.0]]),
    ]

    state = None
    for t, (row_ids, gates, left, right, expected) in enumerate(ticks):
        known = [[True, t != 2], [True, True]]
        state, actual = program.step_batch(state, t, {
            "control": Masked(torch.tensor(gates, device=device), known),
            "a": torch.tensor(left, dtype=torch.float64, device=device),
            "b": torch.tensor(right, dtype=torch.float64, device=device),
        }, row_ids=row_ids)
        assert_same_value(actual, np.ma.masked_invalid(expected), device)


@pytest.mark.parametrize("dtype", ["U8", object], ids=["string", "object"])
@pytest.mark.parametrize("sampled", [False, True], ids=["constant", "sampled"])
def test_torch_select_rejects_non_numeric_branches_at_named_node(dtype, sampled):
    pytest.importorskip("torch")
    values = np.array(["reach", "wait"], dtype=dtype)
    text = Behavior.sampled([0, 1], values) if sampled else Behavior.constant(values)
    selected = Behavior.select(Behavior.constant(False), text, Behavior.constant(0))
    with pytest.raises(StepCompileError, match=r"select at phase.*numeric or bool"):
        step_program({"phase": selected}, backend="torch")


def test_torch_select_rejects_non_numeric_live_branch_at_named_node():
    pytest.importorskip("torch")
    a = Behavior.sampled([0], [None])
    selected = Behavior.select(Behavior.constant(False), a, Behavior.constant(0))
    program = step_program({"phase": selected}, inputs={"a": a}, backend="torch")
    with pytest.raises(StepCompileError, match=r"select at phase.*numeric or bool"):
        program.step(program.init(), 0, {"a": "reach"})


def test_torch_select_matches_eager_samples(tensor_device):
    _, device = tensor_device
    times = list(range(6))
    control = Behavior.sampled(times, [True, False, None, True, False, True])
    a = Behavior.sampled(times, [1.0, None, 3.0, None, 5.0, 6.0])
    b = Behavior.sampled(times, [None, 8.0, 9.0, 10.0, None, 12.0])
    selected = Behavior.select(control, a, b)

    def equal(actual, expected):
        assert_same_value(actual, expected, device)
        return True

    result = step_parity({"selected": selected}, times, equal=equal, backend="torch", device=device)
    assert result.status == "match" and result.compared == len(times)


def test_torch_program_limits_and_lazy_import():
    x = Behavior.sampled([0.0], [True])
    with pytest.raises(ValueError, match="backend must be"):
        step_program(x, backend="other")
    with pytest.raises(ValueError, match="device=.*requires"):
        step_program(x, device="cpu")
    result = subprocess.run([sys.executable, "-B", "-c", """
import sys
sys.path[:0] = PATHS
sys.modules['torch'] = None
from retriever import Behavior
from retriever.rt._step._torch import TorchKernels
from retriever.rt.step import step_program
x = Behavior.constant(True)
assert step_program(x).replay([0.0])[1] == [True]
try:
    step_program(x, backend='torch')
except ImportError as exc:
    assert 'requires PyTorch' in str(exc)
else:
    raise AssertionError('expected a missing dependency error')
""".replace("PATHS", repr(sys.path))], check=False, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_torch_program_rejects_unsupported_nodes():
    pytest.importorskip("torch")
    x = Behavior.sampled([0.0], [1.0])
    with pytest.raises(StepCompileError, match="does not support 'sum' at root"):
        step_program({"root": x.sum()}, backend="torch")


def test_torch_batch_holds_follow_row_identity(tensor_device):
    torch, device = tensor_device
    gate = Behavior.sampled([0.0], [False])
    outputs = {"for": gate.held_for(0.5), "time": gate.held_time()}
    options = dict(inputs={"gate": gate}, schedule="tick")
    batch = step_program(outputs, **options, backend="torch", device=device)
    host = step_program(outputs, **options)
    single = step_program(outputs, **options, backend="torch", device=device)
    ticks = [(0.00, [11, 12, 13], [True, True, True], [False, False, False]),
             (0.25, [13], [True], [False]),
             (0.50, [13, 12, 14], [True, True, True], [True, False, False]),
             (0.75, [14, 15, 13], [True, True, True], [False, False, True]),
             (1.00, [14, 13, 15], [True, None, True], [True, False, False]),
             (1.25, [], [], []),
             (1.50, [14, 13], [True, True], [False, False]),
             (2.00, [13, 14], [True, True], [True, True])]
    state = None
    scalar_states = {}
    for t, ids, values, expected in ticks:
        device_values = torch.tensor([bool(v) for v in values], device=device, dtype=torch.bool)
        known = torch.tensor([v is not None for v in values], device=device, dtype=torch.bool)
        state, out = batch.step_batch(state, t, {"gate": Masked(device_values, known)}, row_ids=ids)
        assert out["for"].data.tolist() == expected
        for result in out.values():
            assert result.data.shape == (len(ids),)
            assert result.data.device == device and result.known.all()
        next_scalar_states = {}
        for i, (row_id, value) in enumerate(zip(ids, values)):
            a, b = scalar_states.get(row_id, (host.init(), single.init()))
            a, cpu_out = host.step(a, t, {"gate": value})
            b, tensor_out = single.step(b, t, {"gate": Masked(device_values[i], known[i])})
            next_scalar_states[row_id] = a, b
            for key in outputs:
                assert_same_value(Masked(out[key].data[i], out[key].known[i]), cpu_out[key], device)
                assert_same_value(tensor_out[key], cpu_out[key], device)
        scalar_states = next_scalar_states


def test_torch_batch_keeps_lanes_separate_for_array_ops(tensor_device):
    torch, device = tensor_device
    times = [0.0]
    vector = Behavior.sampled(times, [[0.0, 0.0]])
    limit = Behavior.sampled(times, [0.0])
    outputs = (vector > limit).all().held_for(0.5)
    batch = step_program(outputs, inputs={"x": vector, "limit": limit}, schedule="tick", backend="torch")
    rows = {"x": torch.tensor([[3, 2], [3, 2]], device=device), "limit": torch.tensor([1, 4], device=device)}
    state, out = batch.step_batch(None, 0.0, rows, row_ids=[0, 1])
    assert_same_value(out, [False, False], device)
    _, out = batch.step_batch(state, 0.5, rows, row_ids=[0, 1])
    assert_same_value(out, [True, False], device)
    with pytest.raises(ValueError, match="duplicate row ID"):
        batch.step_batch(state, 0.5, rows, row_ids=[0, 0])
    with pytest.raises(ValueError, match="leading batch dimension of 1"):
        batch.step_batch(state, 0.75, rows, row_ids=[0])


def test_torch_rejects_unsupported_fold_callbacks_at_named_nodes(tensor_device):
    _, device = tensor_device
    source = event_stream([(0.0, True)])
    options = dict(schedule="tick", backend="torch", device=device)
    with pytest.raises(StepCompileError, match=r"'fold_timed' at count"):
        step_program({"count": source.fold_timed(0, max)}, **options)
    with pytest.raises(StepCompileError, match=r"'fold' at count.*operator.add, max, min, numpy.add,"
                                               r" numpy.maximum, numpy.minimum"):
        step_program({"count": source.fold(0, lambda acc, v: acc + 1)}, **options)


_EVENT_REDUCERS = (operator.add, max, min, np.add, np.maximum, np.minimum)


@pytest.mark.parametrize("reducer", _EVENT_REDUCERS, ids=("add", "max", "min", "np-add", "np-max", "np-min"))
def test_fold_logged_events(tensor_device, reducer):
    torch, device = tensor_device
    initial = np.float32(2)
    events = [(1.0, np.float32(7)), (1.0, np.float32(-3)), (3.0, np.float32(np.nan)),
              (4.0, np.float32(10)), (4.0, np.float32(-5))]
    source = event_stream(events)
    folded = source.fold(initial, reducer)
    host = step_program(folded)
    tensor = step_program(folded, backend="torch", device=device, schedule="tick")
    single = step_program(folded, backend="torch", device=device, schedule="tick")
    host_state, batch_state, single_state = host.init(), None, None
    for t, rows in [(0, [1, 2]), (1, [2, 1, 3]), (2, [3]), (3.5, [4, 3]), (4, []), (5, [1, 4])]:
        host_state, expected = host.step(host_state, t, {})
        offline = folded.at(t)
        if np.isnan(offline):
            assert expected is None
        else:
            assert type(expected) is type(offline) and expected == offline
        with detect_cuda_sync(torch, device):
            batch_state, out = tensor.step_batch(batch_state, t, {}, row_ids=np.asarray(rows, dtype=np.int64))
            single_state, one = single.step_batch(single_state, t, {}, row_ids=(0,))
        assert out.data.shape == (len(rows),) and out.data.dtype == torch.float32
        assert_same_value(Masked(one.data[0], one.known[0]), expected, device)
        for i in range(len(rows)):
            assert_same_value(Masked(out.data[i], out.known[i]), expected, device)


@pytest.mark.parametrize("reducer", (operator.add, np.add, np.maximum, np.minimum))
def test_fold_vector_masks(tensor_device, reducer):
    torch, device = tensor_device
    initial = np.array([1, 2, 3], dtype=np.float32)
    first = np.ma.array([5, -9, np.nan], dtype=np.float32, mask=[True, False, False])
    second = np.array([6, -10, 9], dtype=np.float32)
    folded = event_stream([(1, first), (2, second)]).fold(initial, reducer)
    host = step_program(folded)
    batch = step_program(folded, schedule="tick", backend="torch", device=device)
    one_state, batch_state, host_state = None, None, host.init()
    for t in range(3):
        host_state, expected = host.step(host_state, t, {})
        with detect_cuda_sync(torch, device):
            batch_state, result = batch.step_batch(batch_state, t, {}, row_ids=(1, 2))
            one_state, one = batch.step_batch(one_state, t, {}, row_ids=(0,))
        assert result.data.shape == (2, 3)
        for i in range(2):
            assert_same_value(Masked(result.data[i], result.known[i]), expected, device)
        assert_same_value(Masked(one.data[0], one.known[0]), expected, device)


@pytest.mark.parametrize("reducer", _EVENT_REDUCERS, ids=("add", "max", "min", "np-add", "np-max", "np-min"))
def test_fold_device_resident_event_values(tensor_device, reducer):
    torch, device = tensor_device
    events = [(1, np.float32(-3)), (2, np.float32(4)), (3, np.float32(np.nan))]
    initial = np.float32(2)
    recorded = TimedBuffer((t, torch.as_tensor(v, device=device)) for t, v in events)
    host = step_program(event_stream(events).fold(initial, reducer))
    device_initial = torch.as_tensor(initial, device=device)
    batch = step_program(recorded.fold(device_initial, reducer),
                         schedule="tick", backend="torch", device=device)
    host_state, state, one_state = host.init(), None, None
    for t in range(4):
        host_state, expected = host.step(host_state, t, {})
        with detect_cuda_sync(torch, device):
            state, out = batch.step_batch(state, t, {}, row_ids=(1, 2))
            one_state, one = batch.step_batch(one_state, t, {}, row_ids=(0,))
        for i in range(2):
            assert_same_value(Masked(out.data[i], out.known[i]), expected, device)
        assert_same_value(Masked(one.data[0], one.known[0]), expected, device)


def test_fold_growing_log_and_prefix_replacement(tensor_device):
    torch, device = tensor_device
    log = TimedBuffer()
    folded = log.fold(2, operator.add)
    host = step_program(folded)
    tensor = step_program(folded, backend="torch", device=device)
    host_state, tensor_state = host.init(), tensor.init()
    for t, history, expected in [
        (0, [(1, 2)], 2), (1, [(1, 2), (1, 3), (3, 10)], 7),
        (2, [(1, 2), (1, 3), (3, 10)], 7), (3, [(3, 10)], 12), (4, [], 2),
    ]:
        log[:] = history
        host_state, cpu = host.step(host_state, t, {})
        with detect_cuda_sync(torch, device):
            tensor_state, result = tensor.step(tensor_state, t, {})
        assert cpu == folded.at(t) == expected
        assert_same_value(result, expected, device)


def test_compiled_fold_rejects_decreasing_event_timestamps(tensor_device):
    _, device = tensor_device
    folded = TimedBuffer([(2, 7), (1, 9)]).fold(0, operator.add)
    for program in (step_program(folded), step_program(folded, backend="torch", device=device)):
        state, _ = program.step(program.init(), 0, {})
        with pytest.raises(ValueError, match=r"EventStream\.fold: times must be non-decreasing"):
            program.step(state, 2, {})


@pytest.mark.parametrize("reducer", (max, min))
def test_fold_python_extrema_keep_winner_dtype(tensor_device, reducer):
    _, device = tensor_device
    sign = 1 if reducer is max else -1
    folded = event_stream([(1, np.float64(sign * 2)), (2, np.int16(sign * 3)),
                           (3, np.float32(sign * 3)), (4, np.float32(sign * 4))]).fold(
                               np.int8(sign), reducer)
    host = step_program(folded)
    tensor = step_program(folded, backend="torch", device=device)
    host_state, tensor_state = host.init(), tensor.init()
    for t in range(5):
        host_state, expected = host.step(host_state, t, {})
        tensor_state, result = tensor.step(tensor_state, t, {})
        assert_same_value(result, expected, device)


@pytest.mark.parametrize("reducer", _EVENT_REDUCERS, ids=("add", "max", "min", "np-add", "np-max", "np-min"))
def test_fold_raw_none_is_not_a_numeric_operand(tensor_device, reducer):
    _, device = tensor_device
    folded = event_stream([(1, None)]).fold(2, reducer)
    for program in (step_program(folded), step_program(folded, backend="torch", device=device)):
        state, _ = program.step(program.init(), 0, {})
        with pytest.raises(TypeError):
            program.step(state, 1, {})
    with pytest.raises(TypeError):
        folded.at(1)


@pytest.mark.parametrize("reducer", _EVENT_REDUCERS, ids=("add", "max", "min", "np-add", "np-max", "np-min"))
def test_fold_rising_follows_row_ids(tensor_device, reducer):
    torch, device = tensor_device
    signal = Behavior.sampled([0], [False])
    initial = 4 if reducer is operator.add or reducer is np.add else reducer is min or reducer is np.minimum
    folded = signal.rising().fold(initial, reducer)
    options = dict(inputs={"signal": signal}, schedule="tick")
    host = step_program(folded, **options)
    batch = step_program(folded, **options, backend="torch", device=device)
    rows_by_tick = [(1, 2, 3), (1, 2, 3), (3, 1), (1, 4, 2, 3), (3, 4, 5, 2), (), (3, 4), (4, 3)]
    samples_by_tick = [(True, True, False), (False, None, True), (True, True), (None, True, True, False),
                       (True, True, False, True), (), (True, True), (True, False)]
    state, references = None, {}
    for tick, (ids, samples) in enumerate(zip(rows_by_tick, samples_by_tick)):
        data = torch.tensor([bool(v) for v in samples], dtype=torch.bool, device=device)
        known = torch.tensor([v is not None for v in samples], dtype=torch.bool, device=device)
        with detect_cuda_sync(torch, device):
            state, out = batch.step_batch(state, tick, {"signal": Masked(data, known)}, row_ids=ids)
        assert out.data.shape == (len(ids),)
        next_references = {}
        for i, (row_id, sample) in enumerate(zip(ids, samples)):
            hs, ts = references.get(row_id, (host.init(), None))
            hs, expected = host.step(hs, tick, {"signal": sample})
            ts, one = batch.step_batch(ts, tick, {"signal": Masked(data[i:i + 1], known[i:i + 1])}, row_ids=(row_id,))
            next_references[row_id] = hs, ts
            assert_same_value(Masked(out.data[i], out.known[i]), expected, device)
            assert_same_value(Masked(one.data[0], one.known[0]), expected, device)
        references = next_references


@pytest.mark.parametrize("dtype", (np.float32, np.float64), ids=("float32", "float64"))
def test_fold_add_drift(tensor_device, dtype):
    torch, device = tensor_device
    ticks = 100_000
    folded = event_stream((t, dtype(0.1)) for t in range(ticks)).fold(dtype(0), operator.add)
    host = step_program(folded)
    tensor = step_program(folded, schedule="tick", backend="torch", device=device)
    hs, state, one_state = host.init(), None, None
    expected_trace = np.empty(ticks, dtype=dtype)
    trace = torch.empty((ticks, 3), dtype=torch.float32 if dtype is np.float32 else torch.float64, device=device)
    for t in range(ticks):
        hs, expected = host.step(hs, t, {})
        expected_trace[t] = expected
        with detect_cuda_sync(torch, device) if t < 3 else nullcontext():
            state, out = tensor.step_batch(state, t, {}, row_ids=(1, 2))
            one_state, one = tensor.step_batch(one_state, t, {}, row_ids=(0,))
            trace[t, :2] = out.data
            trace[t, 2:] = one.data
        if t in (0, 999, 9_999, ticks - 1):
            assert_same_value(out, np.full(2, expected, dtype=dtype), device)
            assert_same_value(one, np.full(1, expected, dtype=dtype), device)
    np.testing.assert_array_equal(trace.cpu().numpy(), np.broadcast_to(expected_trace[:, None], trace.shape))
    np.testing.assert_array_equal(expected, folded.at(ticks - 1))
    exact = ticks * float(dtype(0.1))
    assert abs(float(expected) - exact) < (2.0 if dtype is np.float32 else 1e-7)


_TEMPORAL_ROWS = [tuple(range(8)), tuple(range(8)), (7, 5, 2), (5, 2, 7, 8),
                  (9, 2, 7, 8), (7, 5, 2), (), (2, 5, 7), (5, 7, 2)]
_CUDA_ATOL = 1e-12


def assert_temporal_value(result, expected, device):
    assert result.data.device == result.known.device == device
    data, known = result.data.cpu().numpy(), result.known.cpu().numpy()
    if expected is None:
        assert not known.any()
        return
    expected = np.ma.asarray(expected)
    assert data.shape == known.shape == expected.shape
    expected_known = ~np.ma.getmaskarray(expected)
    if expected.dtype.kind in "fc":
        expected_known &= ~np.isnan(expected.data)
    np.testing.assert_array_equal(known, expected_known)
    if expected.ndim == 0:
        # StepProgram exposes stored NumPy scalars as Python numbers.
        expected = expected.astype(data.dtype)
    assert data.dtype == expected.dtype
    if device.type == "cpu" or data.dtype.kind in "biu":
        assert data[known].tobytes() == expected.data[known].tobytes()
    else:
        np.testing.assert_allclose(data[known], expected.data[known], atol=_CUDA_ATOL, rtol=0)


def assert_temporal_batch_parity(tensor_device, outputs, inputs, columns_at, *, origin=0.0):
    torch, device = tensor_device
    options = dict(inputs=inputs, schedule="tick")
    batch = step_program(outputs, **options, backend="torch", device=device)
    reference = step_program(outputs, **options)
    state, row_states = None, {}
    for tick, ids in enumerate(_TEMPORAL_ROWS):
        t = origin + tick * 0.125
        columns = columns_at(tick, np.asarray(ids, dtype=int))
        device_columns = {
            name: None if value is None else Masked(torch.as_tensor(value.data, device=device),
                                                    torch.as_tensor(value.known, device=device))
            for name, value in columns.items()
        }
        if device.type == "cpu":
            state, result = batch.step_batch(state, t, device_columns, row_ids=ids)
        else:
            debug_mode = torch.cuda.get_sync_debug_mode()
            torch.cuda.set_sync_debug_mode("error")
            try:
                state, result = batch.step_batch(state, t, device_columns, row_ids=ids)
            finally:
                torch.cuda.set_sync_debug_mode(debug_mode)
        for value in result.values():
            assert value.data.shape[0] == len(ids)
            assert value.data.device == value.known.device == device
        next_states = {}
        for i, row_id in enumerate(ids):
            row = {name: None if value is None else Masked(value.data[i], value.known[i])
                   for name, value in columns.items()}
            next_states[row_id], want = reference.step(row_states.get(row_id, reference.init()), t, row)
            for key, value in result.items():
                assert_temporal_value(Masked(value.data[i], value.known[i]), want[key], device)
        row_states = next_states


def test_torch_batch_latch_follows_row_identity(tensor_device):
    gate = Behavior.sampled([0.0], [[False, False]])
    reset = Behavior.sampled([0.0], [False]).on(gate)

    def columns_at(tick, ids):
        data = np.stack((ids % 2 == 0, ids % 2 == 1), axis=1).astype(float)
        if tick != 1:
            data[:] = np.nan
        return {"gate": Masked(data, np.broadcast_to((ids != 4)[:, None], data.shape).copy()),
                "reset": Masked(np.full(ids.shape, tick in (1, 5)), ids != 7)}

    after_start = gate & (Behavior.time() > 0.0)
    assert_temporal_batch_parity(tensor_device,
                                 {"latch": gate.latch(), "reset": gate.latch(reset), "clock": after_start.latch()},
                                 {"gate": gate, "reset": reset}, columns_at)


def test_torch_batch_capture_follows_row_identity(tensor_device):
    value = Behavior.sampled([0.0], np.zeros((1, 2), dtype=np.float32))
    outputs = {"capture": value.captured_at(0.1875, eps=0.0625),
               "skip": value.captured_at(0.1875, eps=0.0625, skip_missing=True)}

    def columns_at(tick, ids):
        if tick == 4:
            return {"value": None}
        data = np.stack((ids + 10 * tick, 100 - ids - 10 * tick), axis=1).astype(np.float32)
        known = np.ones(data.shape, dtype=bool)
        if tick == 1:
            data[ids == 2, 0] = -0.0
            data[ids == 5] = np.nan
            known[ids == 2, 1] = False
            known[ids == 4] = False
            known[ids == 7] = False
        return {"value": Masked(data, known)}

    assert_temporal_batch_parity(tensor_device, outputs, {"value": value}, columns_at)


def test_torch_capture_keeps_own_schedule_and_input_snapshot(tensor_device):
    torch, device = tensor_device
    value = Behavior.sampled([0.0, 1.0, 2.0], [[0.0, 0.0]] * 3)
    outputs = {"capture": value.captured_at(0.0), "skip": value.captured_at(0.0, skip_missing=True)}
    program = step_program(outputs, inputs={"value": value}, backend="torch", device=device)
    reference = step_program(outputs, inputs={"value": value})
    a, b = program.init(), reference.init()
    buffer = torch.zeros(2, dtype=torch.float64, device=device)
    for t, row in [(0.0, [np.nan, np.nan]), (0.5, [1.0, 2.0]), (1.0, [3.0, np.nan]),
                   (1.5, [4.0, 5.0]), (2.0, [6.0, 7.0])]:
        buffer.copy_(torch.tensor(row, dtype=buffer.dtype, device=device))
        a, got = program.step(a, t, {"value": buffer})
        b, want = reference.step(b, t, {"value": np.array(row)})
        for key in outputs:
            assert_temporal_value(got[key], want[key], device)


def test_torch_batch_snapshots_keep_wide_unsigned_values(tensor_device):
    torch, _ = tensor_device
    if not hasattr(torch, "uint64"):
        pytest.skip("Requires Torch uint64 tensor support")
    value = Behavior.sampled([0.0], np.zeros((1, 2), dtype=np.uint64))
    outputs = {"capture": value.captured_at(0.125), "freeze": value.frozen_after(0.25)}

    def columns_at(tick, ids):
        data = np.stack((ids + tick, ids + tick + 100), axis=1).astype(np.uint64) + np.uint64(2**63)
        return {"value": Masked(data, np.ones(data.shape, dtype=bool))}

    assert_temporal_batch_parity(tensor_device, outputs, {"value": value}, columns_at)


def test_torch_batch_freeze_follows_row_identity(tensor_device):
    value = Behavior.sampled([0.0], np.zeros((1, 2), dtype=np.float64))
    frozen = value.frozen_after(0.125, origin=0.25)
    outputs = {"frozen": frozen, "all_set": frozen.is_set().all(), "between_ticks": value.frozen_after(0.3)}

    def columns_at(tick, ids):
        data = np.stack((ids + 10 * tick, 100 - ids - 10 * tick), axis=1).astype(float)
        known = np.ones(data.shape, dtype=bool)
        if tick == 3:
            data[ids == 2, 0] = -0.0
            data[ids == 5] = np.nan
            known[ids == 7, 1] = False
        return {"value": Masked(data, known)}

    assert_temporal_batch_parity(tensor_device, outputs, {"value": value}, columns_at)


def test_torch_freeze_checks_own_schedule_and_snapshots(tensor_device):
    torch, device = tensor_device
    value = Behavior.sampled([0.0, 1.0, 2.0], [[0.0, 0.0]] * 3)
    output = value.frozen_after(1.2)
    program = step_program(output, inputs={"value": value}, backend="torch", device=device)
    reference = step_program(output, inputs={"value": value})
    a, b = program.init(), reference.init()
    buffer = torch.zeros(2, dtype=torch.float64, device=device)
    a, _ = program.step(a, 0.0, {"value": buffer})
    b, _ = reference.step(b, 0.0, {"value": np.zeros(2)})
    with pytest.raises(ValueError, match=r"frozen_after .* changes at 1\.0"):
        program.step(a, 2.0, {"value": buffer})
    for t, row in [(1.0, [-0.0, np.nan]), (2.0, [5.0, 6.0]), (3.0, [7.0, 8.0])]:
        buffer.copy_(torch.tensor(row, dtype=buffer.dtype, device=device))
        a, got = program.step(a, t, {"value": buffer})
        b, want = reference.step(b, t, {"value": np.array(row)})
        assert_temporal_value(got, want, device)


def test_torch_batch_accumulation_follows_row_identity(tensor_device):
    gate = Behavior.sampled([0.0], [[False, False]])
    reset = Behavior.sampled([0.0], [False]).on(gate)
    outputs = {"total": gate.accumulated_when(), "reset": gate.accumulated_when(reset)}

    def columns_at(tick, ids):
        data = np.stack((ids >= 0, (ids + tick) % 3 != 0), axis=1).astype(float)
        known = np.ones(data.shape, dtype=bool)
        if tick == 2:
            data[ids == 2, 1] = np.nan
            known[ids == 7, 1] = False
        return {"gate": Masked(data, known),
                "reset": Masked(np.full(ids.shape, tick in (2, 5)), ids != 7)}

    assert_temporal_batch_parity(tensor_device, outputs, {"gate": gate, "reset": reset}, columns_at,
                                 origin=1_700_000_000.0)


def test_torch_accumulation_uses_the_previous_scheduled_tick(tensor_device):
    torch, device = tensor_device
    times = [0.0, 0.125, 0.75, 1.0]
    gate = Behavior.sampled(times, [True, False, True, True])
    reset = Behavior.sampled(times, [False, False, False, True]).on(gate)
    output = gate.accumulated_when(reset)
    program = step_program(output, backend="torch", device=device)
    reference = step_program(output)
    ticks = [0.0, 0.125, 0.5, 0.75, 0.875, 1.0, 1.5]
    _, want = reference.replay(ticks)
    _, got = program.replay(ticks)
    assert want == [0.0, 0.0, 0.0, 0.625, 0.625, 0.25, 0.25]
    for result, expected in zip(got, want):
        assert result.data.dtype == torch.float64
        assert_temporal_value(result, expected, device)


def test_torch_unbatched_hold_does_not_reuse_state_after_shape_change(tensor_device):
    torch, device = tensor_device
    gate = Behavior.sampled([0.0], [True])
    program = step_program(gate.held_for(0.5), inputs={"gate": gate}, schedule="tick", backend="torch")
    first = torch.ones(1, dtype=torch.bool, device=device)
    later = torch.ones(3, dtype=torch.bool, device=device)
    state, _ = program.step(program.init(), 0.0, {"gate": first})
    state, out = program.step(state, 0.5, {"gate": later})
    assert_same_value(out, [False, False, False], device)
    _, out = program.step(state, 1.0, {"gate": later})
    assert_same_value(out, [True, True, True], device)


@pytest.mark.parametrize("id_kind", ["tensor", "numpy"])
def test_torch_batch_refill_normalizes_row_ids(tensor_device, id_kind):
    torch, device = tensor_device
    gate = Behavior.sampled([0.0], [True])
    p = step_program(gate.held_time(), inputs={"gate": gate}, schedule="tick", backend="torch")
    ids = (lambda values: torch.tensor(values, dtype=torch.int64, device=device)) if id_kind == "tensor" else np.array
    on = torch.ones(3, dtype=torch.bool, device=device)
    state, _ = p.step_batch(None, 0.0, {"gate": on}, row_ids=ids([0, 1, 2]))
    state, _ = p.step_batch(state, 0.3, {"gate": on}, row_ids=ids([0, 1, 2]))
    _, out = p.step_batch(state, 0.6, {"gate": on}, row_ids=ids([1, 9, 0]))
    assert_same_value(out, [0.6, 0.0, 0.6], device)
    with pytest.raises(ValueError, match="duplicate row ID"):
        p.step_batch(None, 0.0, {"gate": on}, row_ids=ids([7, 7, 8]))
    with pytest.raises(TypeError, match="integer or string"):
        p.step_batch(None, 0.0, {"gate": on}, row_ids=[0, 1, 2.5])


@pytest.mark.parametrize("id_kind", ["numpy", "cpu-tensor", "same-device-tensor"])
def test_integer_batch_ids_match_python_on_random_ticks(tensor_device, id_kind):
    torch, device = tensor_device
    x = Behavior.sampled([0.0], [0.0])
    value = (x + 1.0) * 2.0
    gate = value > 0
    program = step_program(
        {"hold": gate.held_time(), "latch": gate.latch(), "capture": value.captured_at(0.0),
         "freeze": value.frozen_after(1.5), "total": gate.accumulated_when(), "value": value},
        inputs={"x": x}, backend="torch", schedule="tick", device=device)
    rng = np.random.default_rng(42)
    pool = np.arange(-12, 13)
    fixed = [(1, 2, 4), (1, 2, 4), (4, 2, 1), (0, 2, 3), (2,), (), (2, 0, 1, 4)]
    random_rows = [tuple(rng.choice(pool, int(rng.integers(0, 20)), replace=False)) for _ in range(57)]
    ids_device = device if id_kind == "same-device-tensor" else "cpu"
    fast = slow = None
    for i, rows in enumerate(fixed + random_rows):
        array = np.asarray(rows, dtype=np.int32)
        ids = array if id_kind == "numpy" else torch.as_tensor(array, device=ids_device)
        data = torch.as_tensor(rng.integers(-2, 3, size=len(rows)), device=device)
        fast, actual = program.step_batch(fast, i * 0.25, {"x": data}, row_ids=ids)
        slow, expected = program.step_batch(slow, i * 0.25, {"x": data}, row_ids=rows)
        for key, result in actual.items():
            torch.testing.assert_close(result.data, expected[key].data, atol=0, rtol=0)
            torch.testing.assert_close(result.known, expected[key].known, atol=0, rtol=0)
    duplicate = np.array([1, 1], dtype=np.int32)
    if id_kind != "numpy":
        duplicate = torch.as_tensor(duplicate, device=ids_device)
    with pytest.raises(ValueError, match="duplicate row ID"):
        program.step_batch(fast, 16.0, {"x": data}, row_ids=duplicate)


def test_integer_batch_ids_own_snapshot_and_match_by_value(tensor_device):
    torch, device = tensor_device
    value = Behavior.sampled([0.0], [1.0])
    program = step_program((value > 0).held_time(), inputs={"x": value}, backend="torch",
                           schedule="tick", device=device)
    values = {"x": torch.ones(3, device=device)}
    first = torch.tensor([1, -1, 3], device=device)
    state, _ = program.step_batch(None, 0.0, values, row_ids=first)
    first[0] = 5
    unsigned = np.array([2**64 - 1, 1, 3], dtype=">u8")
    state, out = program.step_batch(state, 0.25, values, row_ids=unsigned)
    assert out.data.tolist() == [0.0, 0.25, 0.25]
    if hasattr(torch, "uint64"):
        ids = torch.from_numpy(unsigned.astype(np.uint64)).to(device)
        state, out = program.step_batch(state, 0.5, values, row_ids=ids)
        assert out.data.tolist() == [0.25, 0.5, 0.5]
    state, out = program.step_batch(state, 0.75, values, row_ids=[3, 2**64 - 1, "row"])
    assert out.data.tolist() == [0.75, 0.5, 0.0]
    signed = torch.tensor([-1, 3, 2], device=device)
    state, out = program.step_batch(state, 1.0, values, row_ids=signed)
    assert out.data.tolist() == [0.0, 1.0, 0.0]
    with pytest.raises(TypeError, match="each row ID"):
        program.step_batch(state, 1.25, values, row_ids=signed.float())
    with pytest.raises(TypeError, match="each row ID"):
        program.step_batch(state, 1.25, values, row_ids=signed.bool())
    with pytest.raises(TypeError, match="each row ID"):
        program.step_batch(state, 1.25, values, row_ids=np.ma.array([1, 2, 3], mask=[0, 1, 0]))
    with pytest.raises(ValueError, match="one-dimensional"):
        program.step_batch(state, 1.25, values, row_ids=signed.unsqueeze(0))


@pytest.mark.parametrize("precision", ["float16", "bfloat16", "float32"])
def test_torch_batch_preserves_vector_scalar_comparison_precision(tensor_device, precision):
    torch, device = tensor_device
    x = Behavior.sampled([0.0], [[0.0, 0.0]])
    checks = {"above": x > 0.1, "below": x < 0.1, "held": (x > 0.1).all().held_for(0.0)}
    options = dict(inputs={"x": x}, schedule="tick")
    p = step_program(checks, **options, backend="torch")
    host = step_program(checks, **options)
    values = torch.tensor([0.1, 0.2], dtype=getattr(torch, precision), device=device)
    # NumPy has no bfloat16 arrays. Compare the exactly widened values against
    # a threshold rounded to bfloat16 before widening as well.
    if precision == "bfloat16":
        rounded = torch.tensor(0.1, dtype=values.dtype).item()
        checks = {"above": x > rounded, "below": x < rounded, "held": (x > rounded).all().held_for(0.0)}
        host = step_program(checks, **options)
        host_values = values.float().cpu().numpy()
    else:
        host_values = values.cpu().numpy()
    _, expected = host.step(host.init(), 0.0, {"x": host_values})
    _, single = p.step(p.init(), 0.0, {"x": values})
    _, batch = p.step_batch(None, 0.0, {"x": values.unsqueeze(0)}, row_ids=[0])
    assert expected["held"] is False
    for key, want in expected.items():
        assert_same_value(single[key], want, device)
        assert_same_value(Masked(batch[key].data[0], batch[key].known[0]), want, device)


@contextmanager
def detect_cuda_sync(torch, device):
    if device.type == "cpu":
        yield
        return
    mode = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")
    try:
        yield
    finally:
        torch.cuda.set_sync_debug_mode(mode)


def assert_dense_row(got, expected):
    data, known = (v.cpu().numpy() for v in got)
    if expected is None:
        assert not known.any()
        return
    expected = np.ma.masked_invalid(np.ma.asarray(expected))
    mask = ~np.ma.getmaskarray(expected)
    np.testing.assert_array_equal(known, mask)
    if expected.ndim:
        assert data.dtype == expected.dtype
    eps = np.finfo(data.dtype).eps if data.dtype.kind == "f" else 0
    np.testing.assert_allclose(data[mask], expected.data[mask], rtol=4 * eps, atol=0)


@pytest.mark.parametrize("dtype", [np.int64, np.uint64])
def test_torch_rejects_lossy_default_at_compile_time(dtype):
    pytest.importorskip("torch")
    samples = np.ma.array([9007199254740993, 0], mask=[False, True], dtype=dtype)
    x = Behavior.sampled([0, 1], samples)
    with pytest.raises(StepCompileError, match=r"default at filled.*sample's dtype.*NumPy backend"):
        step_program({"filled": x.default(0.5)}, {"x": x}, backend="torch", schedule="tick")


def test_torch_rejects_lossy_default_with_array_fill():
    pytest.importorskip("torch")
    x = Behavior.sampled([0], np.array([[1, 2]], dtype=np.int64))
    with pytest.raises(StepCompileError, match=r"default at filled.*int64 to float64"):
        step_program({"filled": x.default(np.array([0.5, 0.5]))}, backend="torch")


@pytest.mark.parametrize("dtype", [np.int64, np.uint64])
def test_torch_rejects_lossy_default_at_first_typed_tick(tensor_device, dtype):
    torch, device = tensor_device
    x = Behavior(lambda _: None, shape=())
    program = step_program({"check": x.default(0.5).is_set()}, {"x": x},
                           backend="torch", device=device, schedule="tick")
    data = torch.as_tensor(np.array([9007199254740993, 0], dtype=dtype), device=device)
    known = torch.tensor([True, False], device=device)
    message = r"default at check/is_set\.0.*sample's dtype.*NumPy backend"
    with pytest.raises(StepCompileError, match=message):
        program.step_batch(None, 0, {"x": Masked(data, known)}, row_ids=[0, 1])
    with pytest.raises(StepCompileError, match=message):
        program.step(program.init(), 0, {"x": data[0]})


@pytest.mark.parametrize("static_dtype", [True, False], ids=["declared", "live"])
@pytest.mark.parametrize("dtype,value,fill,out_dtype", [
    (np.int32, np.iinfo(np.int32).max, 0.5, np.float64),
    (np.float64, 1.25, 0.5, np.float64),
    (np.int64, 9007199254740993, -3, np.int64),
    (np.uint64, 2**63 + 1, 3, np.uint64),
])
def test_torch_default_preserves_numpy_values(tensor_device, static_dtype, dtype, value, fill, out_dtype):
    torch, device = tensor_device
    samples = np.ma.array([value, 0], mask=[False, True], dtype=dtype)
    x = Behavior.sampled([0, 1], samples) if static_dtype else Behavior(lambda _: None, shape=())
    out = x.default(fill)
    reference = step_program(out, {"x": x}, schedule="tick")
    program = step_program(out, {"x": x}, backend="torch", device=device, schedule="tick")
    data = torch.as_tensor(samples.data, device=device)
    known = torch.as_tensor(~samples.mask, device=device)
    with detect_cuda_sync(torch, device):
        _, actual = program.step_batch(None, 0, {"x": Masked(data, known)}, row_ids=[0, 1])
    # Compare scalar values before promotion so a rounded integer cannot pass.
    expected = [reference.step(reference.init(), 0, {"x": sample})[1] for sample in (samples.data[0].item(), None)]
    assert actual.data.cpu().numpy().dtype == out_dtype
    assert actual.data.tolist() == expected
    assert actual.known.tolist() == [True, True]


@pytest.mark.parametrize("dtype,bound", [(np.int64, 2**53), (np.int64, 2**63), (np.uint64, 2**63)])
def test_torch_between_compares_large_scalar_integers_exactly(tensor_device, dtype, bound):
    torch, device = tensor_device
    values = np.asarray([v for v in range(bound - 1, bound + 2) if v <= np.iinfo(dtype).max], dtype=dtype)
    times = list(range(len(values)))
    x = Behavior.sampled(times, values)
    outputs = {"above": x.between(lo=float(bound)), "below": x.between(hi=float(bound))}
    program = step_program(outputs, {"x": x}, schedule="tick", backend="torch", device=device)
    reference = step_program(outputs, {"x": x})
    _, expected = reference.replay(times)
    columns = {"x": torch.as_tensor(values, device=device)}
    with detect_cuda_sync(torch, device):
        _, actual = program.step_batch(None, 0, columns, row_ids=times)
    for i, t in enumerate(times):
        for name in outputs:
            got = Masked(*(v[i] for v in actual[name]))
            assert_dense_row(got, expected[i][name])
            assert_dense_row(got, outputs[name].at(t))


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64, np.int32])
def test_torch_sample_kernels_match_numpy_and_eager(tensor_device, dtype):
    torch, device = tensor_device
    times = [0.25, 0.75, 1.5]
    data = np.arange(54, dtype=dtype).reshape(3, 3, 2, 3)
    if data.dtype.kind == "f":
        data /= 2
    samples = np.ma.array(data, mask=np.zeros(data.shape, dtype=bool))
    samples.mask[1, 2, 0, 1] = True
    if samples.dtype.kind == "f":
        samples.data[0, 1, 1, 2] = np.nan
    bounds = np.array([[4, 8, 12], [3, 12, 8], [9, 4, 6]], dtype=dtype)

    def graph_for(row):
        x = Behavior.sampled(times, samples[:, row])
        bound = Behavior.sampled(times, bounds[:, row])
        outputs = {
            "range": x.between(3, bound, tol=0.125),
            "open": x.between(),
            "axis0": x.norm(0),
            "axis_last": x.norm(-1),
            "flat": x.norm(None),
            "basic": x[-1],
            "reverse": x[::-1, ..., None],
            "advanced": x[np.array([1, 0]), None, [2, -2]],
            "integer_array": x[np.array([[0], [1]])],
            "empty_indices": x[np.array([], dtype=int)],
            "default": x.default(-3),
            "array_fill": x.default(np.array([1, 2, 3], dtype=dtype)),
        }
        return outputs, {"x": x, "bound": bound}

    outputs, inputs = graph_for(0)
    program = step_program(outputs, inputs, schedule="tick", backend="torch", device=device)
    references = [(o, step_program(o, i, schedule="tick")) for o, i in map(graph_for, range(3))]
    states = [reference.init() for _, reference in references]
    batch, singles = None, [None] * 3
    for tick, (t, order) in enumerate(zip(times, ([0, 1, 2], [2, 1, 0], [1, 0, 2]))):
        sample = samples[tick, order]
        columns = {
            "x": Masked(torch.as_tensor(sample.data, device=device),
                        torch.as_tensor(~sample.mask, device=device)),
            "bound": torch.as_tensor(bounds[tick, order], device=device),
        }
        with detect_cuda_sync(torch, device):
            batch, actual = program.step_batch(batch, t, columns, row_ids=order)
        for pos, row in enumerate(order):
            eager, reference = references[row]
            states[row], expected = reference.step(states[row], t, reference.read_inputs(t))
            one = {"x": Masked(*(v[pos:pos + 1] for v in columns["x"])), "bound": columns["bound"][pos:pos + 1]}
            with detect_cuda_sync(torch, device):
                singles[row], actual_one = program.step_batch(singles[row], t, one, row_ids=[row])
            for name in outputs:
                got = Masked(*(v[pos] for v in actual[name]))
                assert_dense_row(got, expected[name])
                assert_dense_row(got, eager[name].at(t))
                assert_dense_row(Masked(*(v[0] for v in actual_one[name])), expected[name])


def test_torch_prev_and_sequence_follow_row_lifetimes(tensor_device):
    torch, device = tensor_device
    times = [0.1, 0.4, 1.0, 1.05, 2.3, 3.2]
    tick_ids = [[41, 42], [42, 41, 43], [43, 42], [], [42, 41], [41, 42]]
    data = {row: (np.arange(12, dtype=np.float32).reshape(6, 2) + row) for row in (41, 42, 43)}
    data[42][1, 1] = np.nan
    stage_values = np.array([[True, True], [True, True], [False, True], [False, False], [True, True], [True, True]])

    def graph_for(ticks, rows, stages):
        x = Behavior.sampled(ticks, rows)
        a, b = (Behavior.sampled(ticks, stages[:, i]) for i in range(2))
        outputs = {"prev": x.prev(), "initialized": x.prev(np.array([-1, -2], dtype=np.int16)),
                   "sequence": sequence(a, b)}
        return outputs, {"x": x, "a": a, "b": b}

    outputs, inputs = graph_for(times, data[41], stage_values)
    program = step_program(outputs, inputs, schedule="tick", backend="torch", device=device)
    batch = None
    histories = {}
    for i, (t, ids) in enumerate(zip(times, tick_ids)):
        histories = {row: [*histories.get(row, []), i] for row in ids}
        columns = {
            "x": torch.as_tensor(np.array([data[row][i] for row in ids], dtype=np.float32).reshape(-1, 2),
                                 device=device),
            "a": torch.full((len(ids),), bool(stage_values[i, 0]), device=device),
            "b": torch.full((len(ids),), bool(stage_values[i, 1]), device=device),
        }
        with detect_cuda_sync(torch, device):
            batch, actual = program.step_batch(batch, t, columns, row_ids=ids)
        for pos, row in enumerate(ids):
            history = histories[row]
            ticks = [times[j] for j in history]
            eager, sources = graph_for(ticks, data[row][history], stage_values[history])
            reference = step_program(eager, sources, schedule="tick")
            _, expected = reference.replay(ticks)
            for name in outputs:
                got = Masked(*(v[pos] for v in actual[name]))
                want = expected[-1][name]
                raw = eager[name].at(t)
                if name == "initialized":
                    want, raw = want.astype(np.float32), raw.astype(np.float32)
                assert_dense_row(got, want)
                assert_dense_row(got, raw)
        for value in actual.values():
            assert len(value.data) == len(value.known) == len(ids)


def test_torch_sample_kernels_accept_wholly_missing_columns(tensor_device):
    torch, device = tensor_device
    times = [1.0, 2.0, 3.0]
    sample = np.array([3.0, 4.0], dtype=np.float32)
    x = Behavior.sampled(times, np.array([sample] * 3))
    outputs = {"range": x.between(0, 5), "norm": x.norm(), "item": x[1:], "default": x.default(2),
               "prev": x.prev()}
    program = step_program(outputs, {"x": x}, schedule="tick", backend="torch", device=device)
    reference = step_program(outputs, {"x": x}, schedule="tick")
    batch, single, host = None, program.init(), reference.init()
    for t, value in zip(times, (None, sample, None)):
        live = None if value is None else torch.as_tensor(value, device=device)
        with detect_cuda_sync(torch, device):
            batch, got = program.step_batch(batch, t, {"x": None if live is None else live[None]}, row_ids=[4])
            single, one = program.step(single, t, {"x": live})
        host, expected = reference.step(host, t, {"x": value})
        for name in outputs:
            assert_dense_row(Masked(*(v[0] for v in got[name])), expected[name])
            assert_dense_row(one[name], expected[name])


@pytest.mark.parametrize("key", [True, [True, False], (slice(None), np.array([False, True]))])
def test_torch_rejects_boolean_getitem_keys(key):
    pytest.importorskip("torch")
    x = Behavior.sampled([0], np.ones((1, 2, 2)))
    with pytest.raises(StepCompileError, match=r"getitem at check/is_set\.0.*NumPy backend supports"):
        step_program({"check": x[key].is_set()}, backend="torch")


def test_torch_rejects_behavior_getitem_keys():
    pytest.importorskip("torch")
    x = Behavior.sampled([0], [[1, 2]])
    dynamic = x[(x > 1).map(lambda v: v)]
    with pytest.raises(StepCompileError, match=r"getitem at select.*NumPy backend supports"):
        step_program({"select": dynamic}, backend="torch")


@pytest.mark.parametrize("initial", [0, np.array([1]), np.array([1.5, 2.5]), np.array([1, 2], dtype=np.int64)])
def test_torch_rejects_prev_initial_with_incompatible_shape_or_dtype(initial):
    pytest.importorskip("torch")
    x = Behavior.sampled([0], np.array([[1, 2]], dtype=np.int16))
    with pytest.raises(StepCompileError, match=r"prev at check/is_set\.0.*sample shape.*casts safely"):
        step_program({"check": x.prev(initial).is_set()}, backend="torch")


def test_step_parity_accepts_torch_backend_and_device(tensor_device):
    _, device = tensor_device
    times = [0, 1, 2]
    x = Behavior.sampled(times, [0.0, 1.0, 2.0])
    outputs = {"previous_inside": x.prev().between(0, 1)}

    def equal(got, want):
        assert got.data.device == device
        assert_dense_row(got, want)
        return True

    host = step_parity(outputs, times, equal=operator.eq)
    actual = step_parity(outputs, times, equal=equal, backend="torch", device=device)
    assert actual == host and actual.status == "match" and actual.compared == 3


@pytest.fixture(params=["numpy", "cpu", "cuda"])
def record_backend(request):
    if request.param == "numpy":
        return "numpy", None, np.asarray, np.asarray, nullcontext
    torch = pytest.importorskip("torch")
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    device = torch.device("cuda", torch.cuda.current_device()) if request.param == "cuda" else torch.device("cpu")
    return ("torch", device, lambda value: torch.as_tensor(value, device=device),
            lambda value: value.cpu().numpy(), lambda: detect_cuda_sync(torch, device))


def test_first_ticks_match_eager_per_row_histories(record_backend):
    backend, device, asarray, to_host, sync = record_backend
    rng = np.random.default_rng(241)
    times = 1000.125 + np.cumsum(rng.integers(1, 20, size=12)) / 32
    orders = [[0, 1, 2, 3], [3, 1, 0, 2], [4, 3, 0], [0, 3, 2], [0, 2, 4], [],
              [3, 0, 1, 4], [4, 1, 3, 0], [2, 4, 0], [0, 2, 4], [0, 2, 4], [4, 2, 0]]
    data = rng.integers(0, 2, size=(len(times), 5, 2)).astype(bool)
    known = rng.random(data.shape) > .2
    known[0, 1] = False
    numeric = rng.normal(size=(len(times), 5))
    numeric[0, 1] = np.nan

    def graph_for(ticks, row_data, row_known, row_numeric):
        a, b = (Behavior.sampled(ticks, np.ma.array(row_data[:, j], mask=~row_known[:, j])) for j in range(2))
        number = Behavior.sampled(ticks, row_numeric)
        return {"always": always(a), "sequence": sequence(a, b), "input": a, "number": number}, {
            "a": a, "b": b, "number": number,
        }

    outputs, sources = graph_for(times, data[:, 0], known[:, 0], numeric[:, 0])
    program = step_program(outputs, sources, backend=backend, schedule="tick", device=device, record_first=True)
    state = None
    histories = {}
    for i, (t, ids) in enumerate(zip(times, orders)):
        histories = {row: [*histories.get(row, []), i] for row in ids}
        columns = {
            name: Masked(asarray(data[i, ids, j]),
                         asarray(known[i, ids, j]))
            for j, name in enumerate(("a", "b"))
        }
        columns["number"] = asarray(numeric[i, ids])
        with sync():
            state, actual = program.step_batch(state, t, columns, row_ids=ids)
            records = program.first_ticks(state)
        assert state.row_ids == tuple(ids)
        for key, rec in records.items():
            assert isinstance(rec, FirstTicks)
            assert to_host(rec.first_unknown).dtype == np.float64 and to_host(rec.known_now).dtype == np.bool_
            assert all(part.shape == (len(ids),) and (device is None or part.device == device) for part in rec if part is not None)
            if rec.first_false is not None:
                assert to_host(rec.first_false).dtype == np.float64
        for name in outputs:
            np.testing.assert_array_equal(to_host(records[name].known_now), to_host(actual[name].known))
        assert records["number"].first_false is None
        for pos, row in enumerate(ids):
            history = histories[row]
            ticks = times[history]
            eager, _ = graph_for(ticks, data[history, row], known[history, row], numeric[history, row])
            for name in outputs:
                samples = [eager[name].at(tick) for tick in ticks]
                first_unknown = next((tick for tick, sample in zip(ticks, samples)
                                      if sample is None or np.ma.is_masked(sample)
                                      or (name == "number" and np.isnan(sample))), np.nan)
                rec = records[name]
                np.testing.assert_equal(rec.first_unknown[pos].item(), first_unknown)
                if name != "number":
                    first_false = next((tick for tick, sample in zip(ticks, samples)
                                        if sample is not None and not np.ma.is_masked(sample)
                                        and not bool(sample)), np.nan)
                    np.testing.assert_equal(rec.first_false[pos].item(), first_false)


def test_record_keys_cover_aliases_and_dependency_positions(record_backend):
    backend, device, asarray, _, _ = record_backend
    times = [1.0, 2.0]
    a = Behavior.sampled(times, [True, False])
    b = Behavior.sampled(times, [False, True])
    shared = b.held_for(0)
    left, right = ~a, ~shared
    edges = a.rising()
    selected = {
        "goal": left & right,
        "watch": shared.on(edges),
        "events": edges.fold(0, operator.add),
        "unrelated": a,
    }
    opts = dict(inputs={"a": a, "b": b}, backend=backend, schedule="tick", device=device, record_first=True)
    first = step_program(selected, **opts)
    keys = first.node_keys()
    assert keys == step_program(selected, **opts).node_keys()
    assert keys["goal/and.0"] == keys["goal/and.1"] == ()
    assert keys["goal/and.1/not.0"] == ("watch/on.0",)
    assert keys["watch/on.1"] == ("watch/on.2", "events/fold.0")
    assert keys["unrelated"] == ("goal/and.0/not.0", "watch/on.1/rising.0", "watch/on.2/rising.0",
                                 "events/fold.0/rising.0")
    edited = step_program({**selected, "unrelated": b > 0}, **opts).node_keys()
    assert edited["goal/and.1/not.0"] == keys["goal/and.1/not.0"]
    assert edited["goal/and.0"] == keys["goal/and.0"]

    by_alias = step_program(selected, **{**opts, "record_first": ["watch/on.0"]})
    assert by_alias.node_keys() == {
        "goal/and.1/not.0": ("watch/on.0",),
        "goal/and.1/not.0/held_for.0": ("watch/on.0/held_for.0",),
    }
    state, _ = by_alias.step_batch(None, 1, {"a": asarray([True]),
                                           "b": asarray([False])}, row_ids=["row"])
    assert by_alias.first_ticks(state).keys() == by_alias.node_keys().keys()

    named = step_program({**selected, "stable": shared}, **opts).node_keys()
    assert named["stable"] == ("goal/and.1/not.0", "watch/on.0")


def test_first_ticks_excludes_array_fold(record_backend):
    backend, device, asarray, _, _ = record_backend
    signal = Behavior.sampled([0.0, 1.0], [False, True])
    folded = signal.rising().fold(np.zeros(3), operator.add)
    outputs = {"goal": (folded > 0).all()}
    options = dict(inputs={"signal": signal}, backend=backend, schedule="tick", device=device)
    fold_key = "goal/all.0/gt.0"

    with pytest.raises(StepCompileError, match=rf"record_first at {fold_key} requires a scalar sample"):
        step_program(outputs, **options, record_first=[fold_key])

    program = step_program(outputs, **options, record_first=True)
    assert fold_key not in program.node_keys()
    state = None
    for t, value in enumerate([False, True]):
        state, _ = program.step_batch(state, t, {"signal": asarray([value])}, row_ids=[0])
        records = program.first_ticks(state)
        assert fold_key not in records
        assert records["goal"].first_false.item() == 0.0
        assert records["goal"].known_now.item()


def test_first_ticks_records_scalar_fold(record_backend):
    backend, device, _, to_host, _ = record_backend
    folded = event_stream([(1.0, 2.0), (2.0, np.nan)]).fold(0.0, operator.add)
    program = step_program({"folded": folded}, backend=backend, schedule="tick", device=device, record_first=True)
    assert program.node_keys() == {"folded": ()}

    state = None
    for t, expected_unknown in [(0.0, np.nan), (1.0, np.nan), (2.0, 2.0), (3.0, 2.0)]:
        state, _ = program.step_batch(state, t, {}, row_ids=[0, 1])
        record = program.first_ticks(state)["folded"]
        assert record.first_false is None
        np.testing.assert_array_equal(to_host(record.first_unknown), [expected_unknown, expected_unknown])
        assert record.known_now.tolist() == [t < 2.0, t < 2.0]


def test_first_ticks_flags_vector_selections_and_leaves_disabled_state_unchanged(record_backend):
    backend, device, asarray, _, _ = record_backend
    x = Behavior.sampled([1.0], [[True, False]])
    outputs = {"vector": x, "scalar": x.any(), "scalar_num": x.norm()}
    opts = dict(backend=backend, schedule="tick", inputs={"x": x}, device=device)
    disabled = step_program(outputs, **opts)
    active = step_program(outputs, **opts, record_first=True)
    scalar_only = step_program(outputs, **opts, record_first=["scalar"])
    assert disabled.node_keys() == {}
    assert active.node_keys() == {"scalar": (), "scalar_num": ()}
    assert scalar_only.node_keys() == {"scalar": ()}
    assert len(disabled.init().slots) == 0 and len(active.init().slots) == 2
    columns = {"x": asarray([[True, False]])}
    state, _ = disabled.step_batch(None, 1, columns, row_ids=[0])
    assert state.step.slots == () and disabled.first_ticks(state) == {}
    with pytest.raises(TypeError, match="BatchState"):
        active.first_ticks(active.init())
    for key in ("vector", "scalar/any.0"):
        with pytest.raises(StepCompileError, match=r"record_first at vector.*\.all\(\).*\.any\(\)"):
            step_program(outputs, **opts, record_first=[key])
    with pytest.raises(StepCompileError, match="unknown record_first node key"):
        step_program(outputs, **opts, record_first=["absent"])
    for name in ("a.b", "a/b"):
        with pytest.raises(ValueError, match="output names"):
            step_program({name: x}, **opts, record_first=True)


@pytest.mark.parametrize("backend", ["numpy", "torch"])
def test_first_ticks_require_tick_mode(backend):
    with pytest.raises(StepCompileError, match='record_first requires .*schedule="tick"'):
        step_program(Behavior.constant(False), backend=backend, schedule="own", record_first=True)


def test_first_ticks_numpy_torch_parity_with_missing_inputs():
    pytest.importorskip("torch")
    x = Behavior.sampled([0.0], [True])
    y = Behavior.sampled([0.0], [False])
    outputs = {"latch": x.latch(reset=y.on(x)), "prior": x.prev(), "x": x, "y": y}
    programs = [step_program(outputs, {"x": x, "y": y}, backend=backend,
                             schedule="tick", record_first=True)
                for backend in ("numpy", "torch")]
    states = [None, None]
    for tick in range(14):
        x_column = None if tick % 3 == 0 else Masked([tick % 2 == 0, False], [True, tick % 4 != 0])
        columns = {"x": x_column, "y": None if tick % 5 == 0 else [False, tick % 3 == 1]}
        ids = np.array([7, 9] if tick % 4 < 2 else [9, 8])
        results = [program.step_batch(state, tick / 2, columns, row_ids=ids)
                   for program, state in zip(programs, states)]
        (states[0], host_out), (states[1], torch_out) = results
        for name, host in host_out.items():
            assert isinstance(host, Masked)
            reference = torch_out[name]
            np.testing.assert_array_equal(host.known, reference.known.cpu())
            np.testing.assert_array_equal(host.data[host.known], reference.data[reference.known].cpu())
        host, reference = (program.first_ticks(state) for program, state in zip(programs, states))
        assert host.keys() == reference.keys()
        for key, record in host.items():
            for actual, expected in zip(record, reference[key]):
                if expected is None:
                    assert actual is None
                else:
                    np.testing.assert_array_equal(actual, expected.cpu())


def assert_arithmetic_parity(tensor_device, outputs, inputs, columns, *, relative_eps=0, normalize=None):
    torch, device = tensor_device
    options = dict(inputs=inputs, schedule="tick")
    host = step_program(outputs, **options)
    program = step_program(outputs, **options, backend="torch", device=device)

    def on_device(value):
        if isinstance(value, Masked):
            return Masked(on_device(value.data), on_device(value.known))
        return torch.as_tensor(value, device=device)

    def row(value, i, *, keepdim=False):
        index = slice(i, i + 1) if keepdim else i
        if isinstance(value, Masked):
            return Masked(value.data[index], value.known[index])
        return value[index]

    first = next(iter(columns.values()))
    rows = len(first.data if isinstance(first, Masked) else first)
    device_columns = {name: on_device(value) for name, value in columns.items()}
    with detect_cuda_sync(torch, device):
        _, batch = program.step_batch(None, 0.0, device_columns, row_ids=range(rows))
    for i in range(rows):
        _, expected = host.step(host.init(), 0.0, {name: row(value, i) for name, value in columns.items()})
        if normalize is not None:
            expected = normalize(expected, i)
        one = {name: row(value, i, keepdim=True) for name, value in device_columns.items()}
        with detect_cuda_sync(torch, device):
            _, single = program.step(program.init(), 0.0,
                                     {name: row(value, i) for name, value in device_columns.items()})
            _, one_batch = program.step_batch(None, 0.0, one, row_ids=[i])
        for key, want in expected.items():
            assert_same_value(single[key], want, device, relative_eps=relative_eps)
            assert_same_value(row(one_batch[key], 0), want, device, relative_eps=relative_eps)
            assert_same_value(row(batch[key], i), want, device, relative_eps=relative_eps)


@pytest.mark.parametrize("dtype", [np.float16, np.float32])
def test_torch_arithmetic_weak_float_constants(tensor_device, dtype):
    x = Behavior.sampled([0.0], np.zeros((1, 2), dtype=dtype))
    shifted, scaled = x - 0.1, x * 10.0
    outputs = {"shifted": shifted, "scaled": scaled, "above": shifted > 0, "threshold": scaled >= 1.0,
               "reflected": 10.0 * x, "added": 0.1 + x, "division": x / 10.0, "negated": -x}
    assert_arithmetic_parity(tensor_device, outputs, {"x": x},
                             {"x": np.array([[0.1, 0.2], [0.2, 0.0]], dtype=dtype)})


def test_torch_arithmetic_bfloat16_weak_float_constants(tensor_device):
    torch, device = tensor_device
    x = Behavior.sampled([0.0], np.zeros((1, 2), dtype=np.float32))
    shifted, scaled = x - 0.1, x * 10.0
    options = dict(inputs={"x": x}, schedule="tick")
    program = step_program({"shifted": shifted, "scaled": scaled, "above": shifted > 0,
                            "threshold": scaled >= 1.0}, **options, backend="torch", device=device)
    values = torch.tensor([0.1, 0.2], dtype=torch.bfloat16)
    rounded = torch.tensor(0.1, dtype=torch.bfloat16).item()
    host = step_program({"shifted": x - rounded, "scaled": x * 10.0}, **options)
    _, expected = host.step(host.init(), 0.0, {"x": values.float().numpy()})
    values = values.to(device)
    _, single = program.step(program.init(), 0.0, {"x": values})
    _, batch = program.step_batch(None, 0.0, {"x": values.unsqueeze(0)}, row_ids=[0])
    for key, want in expected.items():
        assert single[key].data.dtype == batch[key].data.dtype == torch.bfloat16
        rounded_output = torch.from_numpy(want).to(torch.bfloat16).float().numpy()
        for actual in (single[key], Masked(batch[key].data[0], batch[key].known[0])):
            assert_same_value(Masked(actual.data.float(), actual.known), rounded_output, device)
    for key, want in {"above": [False, True], "threshold": [True, True]}.items():
        assert_same_value(single[key], want, device)
        assert_same_value(Masked(batch[key].data[0], batch[key].known[0]), want, device)


@pytest.mark.parametrize("scalar", [False, True], ids=["strong-vector", "weak-row-scalar"])
def test_torch_arithmetic_mixed_dtypes(tensor_device, scalar):
    x = Behavior.sampled([0.0], np.zeros((1, 2), dtype=np.float32))
    y = Behavior.sampled([0.0], np.zeros((1,) if scalar else (1, 2), dtype=np.float64))
    distance = abs(x - y)
    columns = {"x": np.array([[0.1, 0.2], [0.25, 0.1]], dtype=np.float32),
               "y": np.array([0.1, 0.25] if scalar else [[0.1, 0.25], [0.25, 0.1]], dtype=np.float64)}
    assert_arithmetic_parity(tensor_device, {"distance": distance, "close": distance <= 0.05,
                                             "reversed": abs(y - x)}, {"x": x, "y": y}, columns)


@pytest.mark.parametrize("sample_shape", [(), (2,)], ids=["scalar", "vector"])
def test_torch_arithmetic_integer_with_float_constant(tensor_device, sample_shape):
    x = Behavior.sampled([0.0], np.zeros((1, *sample_shape), dtype=np.int32))
    values = np.arange(np.prod((2, *sample_shape)), dtype=np.int32).reshape((2, *sample_shape)) - 1
    assert_arithmetic_parity(tensor_device, {"scaled": -x * 0.5, "shifted": x + 0.1,
                                             "divided": x / 2, "absolute": abs(x)},
                             {"x": x}, {"x": values})


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_torch_arithmetic_masks_nonfinite_per_sample(tensor_device, dtype):
    x = Behavior.sampled([0.0], np.zeros((1, 5), dtype=dtype))
    y = Behavior.sampled([0.0], np.zeros((1, 5)))
    x_data = np.array([[1.0, 0.0, -1.0, 1.0, np.inf], [1.0, 0.0, -1.0, 1.0, np.nan]], dtype=dtype)
    y_data = np.array([[0.0, 0.0, 0.0, 1e-308, np.inf]] * 2)
    known = np.array([[True] * 5, [True, False, True, True, True]])
    columns = {"x": Masked(x_data, known), "y": y_data}
    outputs = {"quotient": x / y, "reversed": 1.0 / y, "difference": x - y,
               "product": x * y, "negated": -x, "absolute": abs(x),
               "from_masked": 1.0 / x, "known": (x / y).is_set()}

    def mask_zero_divisors(expected, row):
        for name, divisor in (("quotient", y_data), ("reversed", y_data), ("from_masked", x_data)):
            expected[name] = np.ma.masked_where(divisor[row] == 0, expected[name])
        expected["known"] = ~np.ma.getmaskarray(expected["quotient"])
        return expected

    assert_arithmetic_parity(tensor_device, outputs, {"x": x, "y": y}, columns,
                             normalize=mask_zero_divisors)


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("shape", [(), (2,)], ids=["scalar", "vector"])
def test_torch_arithmetic_complex_rounding(tensor_device, dtype, shape):
    rng = np.random.default_rng(12)
    x_data = (rng.normal(size=(64, *shape)) + 1j * rng.normal(size=(64, *shape))).astype(dtype)
    y_data = (rng.normal(size=(64, *shape)) + 1j * rng.normal(size=(64, *shape))).astype(dtype)
    x, y = (Behavior.sampled([0.0], data[:1]) for data in (x_data, y_data))
    assert_arithmetic_parity(tensor_device, {"product": x * y, "quotient": x / y, "absolute": abs(x)},
                             {"x": x, "y": y}, {"x": x_data, "y": y_data}, relative_eps=4)


def test_torch_arithmetic_large_scalar_integer_division_rounding(tensor_device):
    _, device = tensor_device
    x_data = np.array([2**62 + 511, 2**62, 7])
    y_data = np.array([2**62 - 256, 2**62, 3])
    x, y = (Behavior.sampled([0.0], data[:1]) for data in (x_data, y_data))
    assert_arithmetic_parity(tensor_device, {"quotient": x / y}, {"x": x, "y": y},
                             {"x": x_data, "y": y_data}, relative_eps=4 if device.type == "cuda" else 0)


@pytest.mark.parametrize("batched", [False, True], ids=["step", "step_batch"])
def test_capture_adopts_dtype_and_shape_after_none(tensor_device, batched):
    torch, device = tensor_device
    value = Behavior.sampled([0.0], np.zeros((1, 3), dtype=np.float64))
    p = step_program(value.captured_at(0.0, skip_missing=True), inputs={"v": value},
                     schedule="tick", backend="torch", device=device)
    data = torch.tensor([2**53 + 1, 7], dtype=torch.int64, device=device)
    with detect_cuda_sync(torch, device):
        if batched:
            state, missing = p.step_batch(None, 0.0, {"v": None}, row_ids=(1,))
            _, captured = p.step_batch(state, 1.0, {"v": data[None]}, row_ids=(1,))
        else:
            state, missing = p.step(p.init(), 0.0, {"v": None})
            _, captured = p.step(state, 1.0, {"v": data})
    assert not missing.known.any().item()
    assert_same_value(captured, np.array([[2**53 + 1, 7]] if batched else [2**53 + 1, 7]), device)


@pytest.mark.parametrize(("dtype", "later_dtype", "first"),
                         [("int32", "float32", 2**24 + 1),
                          ("float32", "float64", 1.5),
                          ("uint64", "int64", 2**63 + 1)])
def test_capture_retains_first_dtype_during_refill(tensor_device, dtype, later_dtype, first):
    torch, device = tensor_device
    if not hasattr(torch, dtype):
        pytest.skip(f"Requires Torch {dtype}")
    value = Behavior.sampled([0.0], np.zeros(1, dtype=dtype))
    p = step_program(value.captured_at(0.0, skip_missing=True), inputs={"v": value},
                     schedule="tick", backend="torch", device=device)
    first_values = torch.as_tensor(np.array([first, 2], dtype=dtype), device=device)
    later_values = torch.as_tensor(np.array([3, 9], dtype=later_dtype), device=device)
    state, _ = p.step_batch(None, 0.0, {"v": first_values}, row_ids=np.array([1, 2]))
    with detect_cuda_sync(torch, device):
        _, out = p.step_batch(state, 1.0, {"v": later_values}, row_ids=np.array([3, 1]))
    assert_same_value(out, np.array([3, first], dtype=dtype), device)


@pytest.mark.parametrize("shape", [(), (2,)], ids=["scalar", "vector"])
@pytest.mark.parametrize("dtype", [np.int64, np.float64])
def test_division_by_zero_marks_unknown(tensor_device, shape, dtype):
    torch, device = tensor_device
    x, y = [Behavior.sampled([0.0], np.ones((1, *shape), dtype=dtype)) for _ in range(2)]
    options = dict(inputs={"x": x, "y": y}, schedule="tick")
    outputs = {"quotient": x / y, "positive": x / y > 0}
    p = step_program(outputs, **options, backend="torch", device=device)
    host = step_program(outputs, **options)
    if not shape:
        with pytest.raises(ZeroDivisionError):
            host.step(host.init(), 0.0, {"x": dtype(4), "y": dtype(0)})
    columns = {"x": torch.as_tensor(np.full((2, *shape), 4, dtype=dtype), device=device),
               "y": torch.as_tensor(np.array([[0, 2], [2, 0]] if shape else [0, 2], dtype=dtype),
                                    device=device)}
    state, _ = p.step_batch(None, 0.0, columns, row_ids=(1, 2))
    with detect_cuda_sync(torch, device):
        _, batch = p.step_batch(state, 1.0, columns, row_ids=(1, 2))
        _, single = p.step(p.init(), 0.0, {k: v[0] for k, v in columns.items()})
    expected = np.ma.array([[0., 2.], [2., 0.]] if shape else [0., 2.],
                           mask=[[True, False], [False, True]] if shape else [True, False])
    assert_same_value(batch["quotient"], expected, device)
    assert_same_value(batch["positive"], expected > 0, device)
    assert_same_value(single["quotient"], expected[0] if shape else None, device)


@pytest.mark.parametrize("declared", [True, False], ids=["compile", "first-tick"])
@pytest.mark.parametrize("dtype,constant", [("int8", 300), ("uint8", -1), ("int64", 2**70)])
def test_weak_integer_constant_overflow(tensor_device, declared, dtype, constant):
    torch, device = tensor_device
    x = (Behavior.sampled([0.0], np.ones((1, 2), dtype=dtype)) if declared
         else Behavior(lambda _t: None))
    options = dict(inputs={"x": x}, schedule="tick")
    message = f"Python integer {constant} out of bounds for {dtype}"
    if declared:
        with pytest.raises(OverflowError, match=message):
            step_program(x + constant, **options, backend="torch", device=device)
    else:
        p = step_program(constant + x, **options, backend="torch", device=device)
        columns = {"x": torch.ones((1, 2), dtype=getattr(torch, dtype), device=device)}
        with detect_cuda_sync(torch, device), pytest.raises(OverflowError, match=message):
            p.step_batch(None, 0.0, columns, row_ids=(1,))


def test_in_range_weak_integer_constant_allows_tensor_wrap(tensor_device):
    torch, device = tensor_device
    x = Behavior.sampled([0.0], np.zeros((1, 2), dtype=np.int8))
    p = step_program(x + 1, inputs={"x": x}, schedule="tick", backend="torch", device=device)
    data = torch.tensor([[126, 127]], dtype=torch.int8, device=device)
    _, out = p.step_batch(None, 0.0, {"x": data}, row_ids=(1,))
    assert_same_value(out, np.array([[127, -128]], dtype=np.int8), device)


@pytest.mark.parametrize("ids", [tuple, np.asarray], ids=["tuple-ids", "numpy-ids"])
def test_warm_capture_and_division_with_host_ids(tensor_device, ids):
    torch, device = tensor_device
    v = Behavior.sampled([0.0], np.zeros(1))
    d = Behavior.sampled([0.0], np.ones(1))
    p = step_program({"cap": v.captured_at(0.0, skip_missing=True), "division": v / d},
                     inputs={"v": v, "d": d}, schedule="tick", backend="torch", device=device)
    columns = {"v": torch.tensor([2**53 + 1, 8], device=device),
               "d": torch.tensor([0, 2], device=device)}
    stable, refilled = ids([1, 2]), ids([3, 1])
    state, _ = p.step_batch(None, 0.0, {**columns, "v": None}, row_ids=stable)
    with detect_cuda_sync(torch, device):
        state, first = p.step_batch(state, 1.0, columns, row_ids=stable)
        _, second = p.step_batch(state, 2.0, columns, row_ids=refilled)
    assert_same_value(first["cap"], np.array([2**53 + 1, 8]), device)
    assert_same_value(second["cap"], np.array([2**53 + 1, 2**53 + 1]), device)
    assert_same_value(second["division"], np.ma.array([0., 4.], mask=[True, False]), device)


def test_complex_arithmetic_keeps_autograd(tensor_device):
    torch, device = tensor_device
    x, y = [Behavior.sampled([0.0], np.zeros((1, 2), dtype=np.complex64)) for _ in range(2)]
    p = step_program({"mul": x * y, "div": x / y, "abs": abs(x)},
                     inputs={"x": x, "y": y}, schedule="tick", backend="torch", device=device)
    a = torch.tensor([2 + 1j, 3 - 1j], dtype=torch.complex64, device=device, requires_grad=True)
    b = torch.tensor([4 - 1j, 3 + 2j], dtype=torch.complex64, device=device, requires_grad=True)
    with detect_cuda_sync(torch, device):
        _, out = p.step_batch(None, 0.0, {"x": a[None], "y": b[None]}, row_ids=(1,))
    for op, expected in {"mul": a * b, "div": a / b, "abs": abs(a)}.items():
        quotient = out[op].data[0].real.sum()
        operands = (a,) if op == "abs" else (a, b)
        actual_grads = torch.autograd.grad(quotient, operands, retain_graph=True)
        expected_grads = torch.autograd.grad(expected.real.sum(), operands)
        for actual, expected_grad in zip(actual_grads, expected_grads):
            torch.testing.assert_close(actual, expected_grad)


def test_torch_arithmetic_held_for_across_refill(tensor_device):
    torch, device = tensor_device
    x = Behavior.sampled([0.0], np.zeros((1, 2), dtype=np.float32))
    target = Behavior.sampled([0.0], np.zeros(1, dtype=np.float64))
    distance = abs(x - target)
    held = (distance <= 0.125).all().on(x).held_for(0.5)
    options = dict(inputs={"x": x, "target": target}, schedule="tick")
    host = step_program(held, **options)
    program = step_program(held, **options, backend="torch", device=device)
    states, batch = {}, None
    ticks = [(0., [2, 5, 7]), (0.25, [2, 7]), (0.5, [7, 5, 2, 9]), (0.75, []), (1., [7, 5])]
    trace = []
    for t, ids in ticks:
        values = np.full((len(ids), 2), [0.125, 0.25], dtype=np.float32)
        targets = np.full(len(ids), 0.125, dtype=np.float64)
        columns = {"x": torch.as_tensor(values, device=device), "target": torch.as_tensor(targets, device=device)}
        row_ids = np.array(ids, dtype=np.int64)
        with detect_cuda_sync(torch, device):
            batch, actual = program.step_batch(batch, t, columns, row_ids=row_ids)
        next_states, expected = {}, []
        for i, row_id in enumerate(ids):
            host_state, one = states.get(row_id, (host.init(), None))
            host_state, want = host.step(host_state, t, {"x": values[i], "target": targets[i]})
            one, one_result = program.step_batch(one, t, {name: v[i:i + 1] for name, v in columns.items()},
                                                 row_ids=[row_id])
            assert_same_value(Masked(one_result.data[0], one_result.known[0]), want, device)
            next_states[row_id] = host_state, one
            expected.append(want)
        assert_same_value(actual, np.asarray(expected, dtype=bool), device)
        states = next_states
        trace.append(expected)
    assert trace == [[False] * 3, [False] * 2, [True, False, True, False], [], [False] * 2]
