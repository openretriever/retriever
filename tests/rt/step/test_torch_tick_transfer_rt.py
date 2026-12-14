import warnings

import numpy as np
import pytest

from retriever import Behavior
from retriever.rt.step import BatchState, step_program


def _program(device):
    value = Behavior.sampled([0.0], [0.0])
    above = value > 0.5
    return step_program({"time": Behavior.time(), "elapsed": above.held_time(), "held": above.held_for(0.5)},
                        inputs={"value": value}, schedule="tick", backend="torch", device=device)


@pytest.mark.parametrize("next_ids", [[1, 2], [2, 3]], ids=["fixed", "refill"])
def test_warm_cuda_ticks_do_not_block_with_host_ids(next_ids):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    program = _program("cuda")
    values = {"value": torch.ones(2, device="cuda")}
    state, _ = program.step_batch(None, 0.0, values, row_ids=[1, 2])
    torch.cuda.synchronize()
    old = torch.cuda.get_sync_debug_mode()
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            torch.cuda.set_sync_debug_mode("warn")
            state, before = program.step_batch(state, 0.25, values, row_ids=[1, 2])
            _, after = program.step_batch(state, 0.5, values, row_ids=next_ids)
    finally:
        torch.cuda.set_sync_debug_mode(old)
    syncs = [w for w in caught if "synchronizing CUDA operation" in str(w.message)]
    assert not syncs, f"{len(syncs)} blocking CUDA operations on two warm ticks"
    assert before["time"].data.tolist() == before["elapsed"].data.tolist() == [0.25, 0.25]
    assert after["time"].data.tolist() == [0.5, 0.5]
    assert after["elapsed"].data.tolist() == [0.5, 0.5 if next_ids == [1, 2] else 0.0]
    assert after["held"].data.tolist() == [True, next_ids == [1, 2]]


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_torch_constant_snapshot_is_shared_across_batch_sizes(device):
    torch = pytest.importorskip("torch")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    original = np.array([1.0, np.nan])
    program = step_program(Behavior.constant(original), schedule="tick", backend="torch", device=device)
    original[:] = 42.0
    state, before = program.step_batch(None, 0.0, {}, row_ids=[7])
    assert before.data[0, 0].item() == 1.0 and before.known.tolist() == [[True, False]]
    before.data.fill_(-1.0)
    before.known.fill_(False)
    _, after = program.step_batch(state, 1.0, {}, row_ids=[7, 8])
    assert after.data[:, 0].tolist() == [1.0, 1.0]
    assert after.known.tolist() == [[True, False], [True, False]]


def test_step_rejects_batch_state():
    program = step_program(Behavior.constant(True))
    with pytest.raises(TypeError, match=r"BatchState.*step_batch\(\)"):
        program.step(BatchState(program.init(), ()), 0.0, {})


def test_step_batch_rejects_single_step_state():
    pytest.importorskip("torch")
    program = _program("cpu")
    with pytest.raises(TypeError, match=r"BatchState or None"):
        program.step_batch(program.init(), 0.0, {}, row_ids=[])
