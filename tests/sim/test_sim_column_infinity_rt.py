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
