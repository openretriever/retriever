import pytest

np = pytest.importorskip("numpy")

from retriever.sim import Binding, elapsed


@pytest.mark.parametrize("dtype", [int, float, object])
def test_masked_tick_and_row_cannot_use_hidden_values(dtype):
    masked = np.ma.array([1], dtype=dtype, mask=[True])
    with pytest.raises(ValueError, match="masked"):
        elapsed(masked)
    with pytest.raises(ValueError, match="masked"):
        Binding.from_series([0.0, 1.0], {}, frame_rows=masked)


@pytest.mark.parametrize("dtype", [int, float, object])
def test_unmasked_arrays_keep_their_coordinates(dtype):
    ordinary = np.ma.array([1, 2], dtype=dtype, mask=[False, False])
    np.testing.assert_array_equal(elapsed(ordinary), [1.0, 2.0])
    binding = Binding.from_series([0.0, 1.0, 2.0], {}, frame_rows=ordinary)
    np.testing.assert_array_equal(binding.frame_rows, [1, 2])
