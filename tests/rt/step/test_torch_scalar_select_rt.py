import pytest

from retriever import Behavior
from retriever.rt.step import StepCompileError, step_program


def test_torch_scalar_control_preserves_selected_scalar():
    pytest.importorskip("torch")
    choose = Behavior.sampled([0.0], [True])
    changed = []
    for selected, other in [(7, [1, 2]), (2**53 + 1, 0.5)]:
        value = Behavior.select(choose, Behavior.constant(selected), Behavior.constant(other))
        try:
            program = step_program({"selection": value}, inputs={"choose": choose},
                                   schedule="tick", backend="torch", device="cpu")
            _, result = program.step(program.init(), 0.0, {"choose": True})
        except (StepCompileError, ValueError) as exc:
            reason = str(exc).lower()
            if "selection" not in reason or not any(
                word in reason for word in ("shape", "broadcast", "dtype", "precision", "lossless")
            ):
                raise
            continue

        sample = result["selection"]
        if sample.known.tolist() is not True or sample.data.tolist() != selected:
            changed.append((selected, sample.data.tolist(), sample.known.tolist()))
    assert not changed, f"changed selected samples (expected, actual, known): {changed}"


@pytest.mark.parametrize("choose_missing", [True, False])
def test_torch_scalar_control_keeps_missing_scalar_shape(choose_missing):
    pytest.importorskip("torch")
    choose = Behavior.sampled([0.0], [True])
    missing, vector = Behavior.constant(None), Behavior.constant([1, 2])
    a, b = (missing, vector) if choose_missing else (vector, missing)
    program = step_program(Behavior.select(choose, a, b), inputs={"choose": choose},
                           schedule="tick", backend="torch", device="cpu")
    state, result = program.step(program.init(), 0.0, {"choose": choose_missing})
    assert result.data.ndim == 0
    assert result.known.tolist() is False
    _, result = program.step(state, 1.0, {"choose": not choose_missing})
    assert result.data.tolist() == [1, 2]
    assert result.known.tolist() == [True, True]


@pytest.mark.parametrize(("a", "b", "reason"), [
    pytest.param(7, [1, 2], "matching branch shapes", id="shape"),
    pytest.param(2**53 + 1, 0.5, "lossless common branch dtype", id="dtype"),
])
def test_torch_batch_rejects_incompatible_scalar_control_branches(a, b, reason):
    pytest.importorskip("torch")
    choose = Behavior.sampled([0.0], [True])
    value = Behavior.select(choose, Behavior.constant(a), Behavior.constant(b))
    program = step_program({"selection": value}, inputs={"choose": choose},
                           schedule="tick", backend="torch", device="cpu")
    with pytest.raises(ValueError, match=f"step_batch: select at selection needs .*{reason}"):
        program.step_batch(None, 0.0, {"choose": [True, False]}, row_ids=[0, 1])
