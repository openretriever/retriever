# SPDX-License-Identifier: Apache-2.0
"""Exercise the extension boundary solely through public entry points."""

import numpy as np
import pytest

from retriever.temporal import evaluate_batch, input_signal, prepare_clock, until
from retriever.temporal.backends import (
    ArrayBackend,
    ArrayOps,
    register_backend,
    unregister_backend,
)


class Tagged(np.ndarray):
    """The mock has its own resident type and uses NumPy arithmetic."""


class Ops(ArrayOps):
    calls = set()

    def stage(self, x, dtype=None):
        self.calls.add("stage")
        return super().stage(x, dtype).view(Tagged)

    def prefix(self, x, minimum):
        self.calls.add("prefix")
        return super().prefix(x, minimum)

    def stack(self, parts, axis=-1):
        return super().stack(parts, axis).view(Tagged)

    def full(self, shape, value, dtype=None):
        return super().full(shape, value, dtype).view(Tagged)

    def where(self, cond, yes, no):
        return super().where(cond, yes, no).view(Tagged)


class Probe:
    def matches(self, value):
        return isinstance(value, Tagged)

    def bind(self, device):
        if device not in (None, "cpu"):
            raise ValueError("CPU only")
        return Ops()

    def to_host(self, value):
        Ops.calls.add("report")
        return np.asarray(value)


@pytest.fixture
def probe():
    provider = Probe()
    assert isinstance(provider, ArrayBackend)
    Ops.calls.clear()
    register_backend("probe", provider)
    try:
        yield provider
    finally:
        unregister_backend("probe")


def test_resident_and_explicit_paths_share_temporal_operators(probe):
    x = input_signal("x")
    q = input_signal("release", dtype=bool)
    rules = {
        "safe": x.window_min(0.5) >= 0,
        "release": until(x > 0, q, within=0.5),
        "dwell": (x > 0).held_for(0.25),
    }
    t = np.arange(6) / 4
    data = {
        "x": np.array([[1, 1, 1, 1, 1, 1], [1, np.nan, 1, -1, 0, 2]]),
        "release": np.array([[0, 0, 1, 0, 0, 0], [0, 1, 0, 0, 1, 1]], bool),
    }
    expected = evaluate_batch(rules, data, t)
    tagged = {k: v.view(Tagged) for k, v in data.items()}
    clock = prepare_clock(t, backend="probe")
    assert isinstance(clock._times, Tagged)
    for signals, times, kwargs in (
        (tagged, clock, {}),
        (data, t, {"backend": "probe"}),
        (data, t, {"device": "probe:cpu"}),
    ):
        Ops.calls.clear()
        result = evaluate_batch(rules, signals, times, **kwargs)
        assert result.backend == "probe" and "report" not in Ops.calls
        host = result.to_host()
        for name in rules:
            for field in ("truth", "values_lo", "values_hi", "verdicts"):
                np.testing.assert_array_equal(
                    getattr(host, field)[name], getattr(expected, field)[name]
                )
        assert {"prefix", "report"} <= Ops.calls
        assert signals is tagged or "stage" in Ops.calls


def test_registry_fails_closed(probe):
    for bad in ("probe", "numpy", "jax", "torch", "cuda", "", "a:b", "Bad"):
        with pytest.raises(ValueError):
            register_backend(bad, probe)
    for bad in (None, Probe, object()):
        with pytest.raises(TypeError):
            register_backend("bad", bad)
    with pytest.raises(ValueError):
        unregister_backend("numpy")
    with pytest.raises(ValueError, match="CPU only"):
        prepare_clock([0, 1], device="cuda", backend="probe")
    with pytest.raises(ValueError, match="disagree"):
        prepare_clock([0, 1], device="numpy", backend="probe")
    with pytest.raises(TypeError, match="match"):
        ArrayOps.infer([np.ones(1).view(Tagged)], backend="numpy")
    with pytest.raises(TypeError, match="unknown"):
        ArrayOps.target(backend="typo")
    register_backend("ambiguous", probe)
    try:
        with pytest.raises(TypeError, match="more than one"):
            ArrayOps.infer([np.ones(1).view(Tagged)])
    finally:
        unregister_backend("ambiguous")
