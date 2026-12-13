import numpy as np
import pytest

from retriever import Behavior
from retriever.rt.step import step_program


def _select_batch(a, b):
    choose = Behavior.sampled([0.0], [True])
    value = Behavior.select(choose, Behavior.constant(a), Behavior.constant(b))
    program = step_program(value, inputs={"choose": choose}, schedule="tick")
    return program.step_batch(None, 0.0, {"choose": [True, False]}, row_ids=[0, 1])[1]


@pytest.mark.parametrize(("a", "b"), [
    pytest.param(2**53 + 1, 0.5, id="int-float"),
    pytest.param(np.array([2**63 + 1], dtype=np.uint64),
                 np.array([-1], dtype=np.int64), id="signed-unsigned"),
])
def test_numpy_batch_rejects_lossy_integer_promotion(a, b):
    with pytest.raises(ValueError, match=r"^step_batch: output precision: "):
        _select_batch(a, b)


@pytest.mark.parametrize(("a", "b", "dtype", "values"), [
    pytest.param(1.25, 0.5, np.float64, [1.25, 0.5], id="float-only"),
    pytest.param(2**53, 0.5, np.float64, [float(2**53), 0.5], id="exact-int-float"),
    pytest.param(np.array([2**63], dtype=np.uint64), np.array([-1], dtype=np.int64),
                 np.float64, [[float(2**63)], [-1.0]], id="exact-signed-unsigned"),
    pytest.param(np.array([17], dtype=np.int32), np.array([-4], dtype=np.int64),
                 np.int64, [[17], [-4]], id="widen-signed"),
])
def test_numpy_batch_keeps_exact_promotions(a, b, dtype, values):
    result = _select_batch(a, b)
    assert result.data.dtype == dtype
    assert result.data.tolist() == values
    assert result.known.all()
