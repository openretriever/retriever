import subprocess
import sys
from contextlib import contextmanager

import numpy as np
import pytest

from retriever import Behavior, event_stream
from retriever.rt._step._torch import TorchBackend
from retriever.rt.step import Masked, StepCompileError, StepProgram, step_program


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


def assert_same_value(result, expected, device):
    assert result.data.device == result.known.device == device
    data, known = result.data.cpu().numpy(), result.known.cpu().numpy()
    assert known.dtype == np.bool_ and data.shape == known.shape
    if expected is None:
        assert not known.any()
    else:
        expected = np.ma.asarray(expected)
        assert data.dtype == expected.dtype
        np.testing.assert_array_equal(known, ~np.ma.getmaskarray(expected))
        np.testing.assert_array_equal(data[known], expected.data[known])


@pytest.mark.parametrize("explicit", [False, True], ids=["infer", "explicit"])
def test_step_program_torch_ingests_foreign_arrays_and_masks(tensor_device, explicit):
    torch, device = tensor_device
    sample = torch.tensor([1.0, float("nan"), -1.0], device=device, dtype=torch.float64)
    raw = ForeignArray(sample)
    data, known = TorchBackend().ingest(raw)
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
from retriever.rt._step._torch import TorchBackend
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
    with pytest.raises(StepCompileError, match="does not support 'add' at root"):
        step_program({"root": x + 1}, backend="torch")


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


def test_torch_batch_rejects_fold_timed_callbacks():
    pytest.importorskip("torch")
    expression = event_stream([(0.0, True)]).fold_timed(False, lambda _, t, v: v)
    with pytest.raises(StepCompileError, match="does not support 'fold_timed' at out"):
        step_program(expression, schedule="tick", backend="torch")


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
