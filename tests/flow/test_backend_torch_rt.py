import subprocess
import sys

import numpy as np
import pytest

from retriever import Behavior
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
