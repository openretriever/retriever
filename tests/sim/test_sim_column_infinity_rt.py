import pytest

np = pytest.importorskip("numpy")

from retriever.sim import Binding
from retriever.storage import Storage


def test_dense_columns_and_arrays_preserve_infinity_but_mask_nan():
    times = [0.0, 1.0, 2.0]
    values = np.array([np.inf, -np.inf, np.nan])
    column = Storage.from_numpy(times, {"x": values}).column("x")
    for entry in (values, column):
        leaf = Binding.from_series(times, {"device/d/x": entry}).device("d").x
        assert [leaf.at(t) for t in times] == [np.inf, -np.inf, None]


@pytest.mark.parametrize("read_only", [False, True])
def test_binding_keeps_callers_mask_unchanged(read_only):
    mask = np.array([False, True, False])
    if read_only:
        mask.flags.writeable = False
    raw = np.ma.array([float("nan"), 7.0, np.inf], mask=mask, copy=False)
    assert raw.mask.flags.writeable == (not read_only)
    binding = Binding.from_series([0, 1, 2], {"joint/arm/q": raw})
    leaf = binding.joint("arm").q
    assert [leaf.at(t) for t in (0, 1, 2)] == [None, None, np.inf]
    assert raw.mask.tolist() == [False, True, False]
