# SPDX-License-Identifier: Apache-2.0
"""Keep numerical diagnostics separate from the exact decision contract."""

import numpy as np
import pytest

from retriever.temporal import evaluate_batch, input_signal


@pytest.mark.parametrize("divisor", [25.0, 0.8, -25.0])
def test_device_scalar_division_uses_ieee_quotient(monkeypatch, divisor):
    torch = pytest.importorskip("torch")
    original = torch.divide
    seen = []

    def checked_divide(x, y):
        assert isinstance(y, torch.Tensor)
        assert x.device == y.device and x.dtype == y.dtype == torch.float64
        seen.append(y)
        return original(x, y)

    monkeypatch.setattr(torch, "divide", checked_divide)
    x = np.array([[0.0, 0.66, -0.66, 0.3, -0.3, 1.0, -1.0]])
    assert np.any(x / divisor != x * (1.0 / divisor))
    x[0, 0] = np.nan
    t = np.arange(x.shape[1], dtype=np.float64)
    rules = {"quotient": input_signal("x") / divisor}
    ref = evaluate_batch(rules, {"x": x}, t)
    actual = evaluate_batch(rules, {"x": torch.from_numpy(x)}, t).to_host()
    assert len(seen) == 2
    np.testing.assert_array_equal(actual.values["quotient"], x / divisor)
    for field in ("truth", "values_lo", "values_hi", "verdicts"):
        np.testing.assert_array_equal(
            getattr(actual, field)["quotient"], getattr(ref, field)["quotient"]
        )
