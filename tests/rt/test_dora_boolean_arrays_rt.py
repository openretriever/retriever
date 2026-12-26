# SPDX-License-Identifier: Apache-2.0
"""Boolean arrays arrive on the Dora backend with their values, shape and type."""

import numpy as np
import pytest

pa = pytest.importorskip("pyarrow")
pytest.importorskip("dora")

from retriever.rt.backend.dora.serde import deserialize_arrow, serialize_arrow  # noqa: E402

MASKS = {
    "matrix": np.array([[True, False, True], [False, False, True]]),
    "no axis": np.array(True),
    "empty": np.zeros((0, 4), dtype=bool),
    "nine values": np.arange(9) % 2 == 0,
    "every second column": (np.arange(24).reshape(4, 6) % 5 == 0)[:, ::2],
    "transposed": (np.arange(12).reshape(3, 4) % 5 == 0).T,
}


def received(arrow, metadata):
    """Read a message after Dora has changed an empty list in the metadata into text."""
    return deserialize_arrow(arrow, {k: "[]" if v == [] else v for k, v in metadata.items()})


@pytest.mark.parametrize("mask", MASKS.values(), ids=MASKS)
def test_a_boolean_array_arrives_unchanged(mask):
    result = received(*serialize_arrow(mask))
    assert result.dtype == bool and result.shape == mask.shape
    np.testing.assert_array_equal(result, mask)


@pytest.mark.parametrize("mask", MASKS.values(), ids=MASKS)
def test_a_boolean_tensor_arrives_unchanged(mask):
    torch = pytest.importorskip("torch")
    tensor = torch.from_numpy(mask.copy())
    result = received(*serialize_arrow(tensor))
    assert result.dtype == torch.bool and result.shape == tensor.shape
    assert torch.equal(result, tensor)


def test_a_slice_of_a_boolean_message_keeps_its_offset():
    values = np.arange(20) % 3 == 0
    part = pa.array(values).slice(5, 9)
    result = deserialize_arrow(part, {"_type": "ndarray", "_shape": [9], "_dtype": "bool"})
    np.testing.assert_array_equal(result, values[5:14])


def test_a_number_array_is_still_read_without_a_copy():
    arrow, metadata = serialize_arrow(np.arange(1000.0))
    result = deserialize_arrow(arrow, metadata)
    assert np.shares_memory(result, arrow.to_numpy())


@pytest.mark.parametrize("value", [2.5, 3, [2.5], [[1, 2], [3, 4]], []])
def test_a_number_tensor_keeps_its_shape(value):
    torch = pytest.importorskip("torch")
    tensor = torch.tensor(value)
    result = received(*serialize_arrow(tensor))
    assert result.dtype == tensor.dtype and result.shape == tensor.shape
    assert torch.equal(result, tensor)
    result += 1  # The consumer owns the tensor.


@pytest.mark.parametrize("dtype", [bool, float])
def test_a_masked_array_is_still_refused(dtype):
    values = np.ma.array(np.ones(3, dtype), mask=[False, True, False])
    with pytest.raises(pa.ArrowInvalid):
        received(*serialize_arrow(values))


def test_a_number_without_an_axis_arrives_as_an_array():
    result = received(*serialize_arrow(np.array(2.5)))
    assert result.shape == () and result == 2.5
