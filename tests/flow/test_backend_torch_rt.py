import subprocess
import sys

import numpy as np
import pytest

from retriever import Behavior, event_stream
from retriever.flow.backend_torch import TorchBackend
from retriever.flow.step_program import Masked, StepCompileError, StepProgram, step_program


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
from retriever.flow.backend_torch import TorchBackend
from retriever.flow.step_program import step_program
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


@pytest.mark.parametrize("op", ["latch", "captured_at", "frozen_after", "accumulated_when", "fold_timed"])
def test_torch_batch_rejects_unimplemented_stateful_ops(op):
    pytest.importorskip("torch")
    value = Behavior.sampled([0.0], [False])
    if op == "fold_timed":
        expression = event_stream([(0.0, True)]).fold_timed(False, lambda _, t, v: v)
    else:
        args = (0.0,) if op in ("captured_at", "frozen_after") else ()
        expression = getattr(value, op)(*args)
    with pytest.raises(StepCompileError, match=f"does not support '{op}' at out"):
        step_program(expression, schedule="tick", backend="torch")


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
