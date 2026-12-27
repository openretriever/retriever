# SPDX-License-Identifier: Apache-2.0
"""A signal needs one reading for each time. Only a scalar holds at every time."""

import numpy as np
import pytest

import retriever.temporal as rt
from retriever import Behavior

TIMES = np.arange(4.0)
BACKENDS = ["numpy", "torch", "jax"]


def resident(backend, values):
    """Give the samples as an array of the backend."""
    if backend == "torch":
        return pytest.importorskip("torch").tensor(values)
    if backend == "jax":
        return pytest.importorskip("jax.numpy").asarray(values)
    return np.asarray(values)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("values", [[1.0], [[1.0]], [[1.0], [1.0]], [1.0, 1.0]])
def test_a_short_recording_is_refused(backend, values):
    x = rt.input_signal("x")
    bound = Behavior.sampled(TIMES, [1.0] * 4)
    values = resident(backend, values)
    for rule, key in ((x.ne(0), "x"), (bound.ne(0), bound)):
        for check in (rt.always(rule), rt.eventually(rule), rule):
            with pytest.raises(ValueError, match=r"signal.* [12] reading.* 4 times"):
                rt.evaluate_batch(check, {key: values}, TIMES)


@pytest.mark.parametrize(
    "values", [[1.0], [[1.0]], [[7]], [[None]], np.ma.array([[1.0]], mask=True)]
)
def test_a_short_host_container_is_refused(values):
    rule = rt.always(rt.input_signal("x").ne(0))
    with pytest.raises(ValueError, match="1 reading"):
        rt.evaluate_batch(rule, {"x": values}, TIMES)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("active", [[True], [[True]], [[True], [False]]])
def test_a_short_active_mask_is_refused(backend, active):
    rule = rt.always(rt.input_signal("x").ne(0))
    signals = {"x": resident(backend, np.ones((2, 4)))}
    with pytest.raises(ValueError, match=r"active.* 1 reading.* 4 times"):
        rt.evaluate_batch(rule, signals, TIMES, active=resident(backend, active))


def test_a_single_reading_does_not_fill_an_empty_trace():
    rule = rt.always(rt.input_signal("x").ne(0))
    with pytest.raises(ValueError, match="1 reading"):
        rt.evaluate_batch(rule, {"x": [[1.0]]}, [])


@pytest.mark.parametrize("backend", BACKENDS)
def test_scalars_and_shared_rows_still_apply_to_every_lane(backend):
    x, limit = rt.input_signal("x"), rt.input_signal("limit")
    rule = rt.always(x < limit)
    rows = resident(backend, [[0.0, 1.0, 2.0, 3.0], [0.0, 1.0, 2.0, 9.0]])
    for value in (4.0, resident(backend, 4.0), resident(backend, [4.0] * 4)):
        result = rt.evaluate_batch(rule, {"x": rows, "limit": value}, TIMES).to_host()
        assert result.truth["rule"][:, -1].tolist() == [1, 0]
    result = rt.evaluate_batch(rule, {"x": rows, "limit": 4.0}, TIMES, active=True)
    assert result.to_host().truth["rule"][:, -1].tolist() == [1, 0]


@pytest.mark.parametrize("backend", BACKENDS)
def test_one_reading_at_one_time_is_a_whole_trace(backend):
    rule = rt.always(rt.input_signal("x").ne(0))
    rows = resident(backend, [[1.0], [0.0]])
    result = rt.evaluate_batch(rule, {"x": rows}, [0.0]).to_host()
    assert result.truth["rule"].tolist() == [[1], [0]]
