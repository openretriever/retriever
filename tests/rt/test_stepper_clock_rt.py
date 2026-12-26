# SPDX-License-Identifier: Apache-2.0
"""step(dt=...) keeps its place on the clock however many steps it takes."""

import math

import pytest

from retriever.flow import Flow, Pipeline, Rate, io
from retriever.rt import stepper as stepper_module

EPOCH = 1.7e9


@io
class Value:
    value: int = 0


class Source(Flow[None, Value]):
    def step(self, _):
        return Value(value=1)


def close(now, exact):
    """The one rounding of dt itself and the one of the clock are allowed."""
    return abs(now - exact) <= 2 * math.ulp(exact)


@pytest.fixture
def pipe(monkeypatch):
    monkeypatch.setattr(stepper_module.time, "time", lambda: EPOCH)
    with Pipeline() as p:
        (Source() @ Rate(1)).named("source")
    return p


@pytest.mark.parametrize("hz", [7, 30, 50, 100, 1000])
@pytest.mark.parametrize("start", [None, 0.0, 1000.0, EPOCH + 0.123])
def test_many_steps_stay_on_the_grid(pipe, start, hz):
    if start is not None:
        pipe.step(now=start)
    origin = EPOCH if start is None else start
    for k in range(1, 5001):
        assert close(pipe.step(dt=1 / hz).now, origin + k / hz)


def test_steps_of_different_length_add_up(pipe):
    pipe.step(now=EPOCH)
    for k in range(1000):
        pipe.step(dt=0.01)
        assert close(pipe.step(dt=0.02).now, EPOCH + 3 * (k + 1) / 100)


def test_a_very_short_step_advances(pipe):
    times = [pipe.step(dt=1e-7).now for _ in range(1000)]
    assert close(times[-1], EPOCH + 1e-4)
    assert times == sorted(times)


def test_an_explicit_time_starts_a_new_count(pipe):
    pipe.step(now=EPOCH)
    for _ in range(100):
        pipe.step(dt=0.1)
    assert pipe.step(now=5.0).now == 5.0
    assert pipe.step(dt=0.1).now == 5.1
    assert pipe.step(now=2.0).now == 2.0
    assert pipe.step(dt=0.1).now == 2.1


def test_reset_starts_the_count_again(pipe):
    first = [pipe.step(dt=0.1).now for _ in range(20)]
    pipe.reset()
    assert [pipe.step(dt=0.1).now for _ in range(20)] == first


def test_a_step_without_arguments_sets_the_origin(pipe, monkeypatch):
    pipe.step(dt=0.1)
    monkeypatch.setattr(stepper_module.time, "time", lambda: EPOCH + 50)
    assert pipe.step().now == EPOCH + 50
    assert pipe.step(dt=0.1).now == EPOCH + 50.1


@pytest.mark.parametrize("start", [0.0, EPOCH])
def test_the_error_does_not_grow_over_hours(pipe, start):
    pipe.step(now=start)
    stepper = pipe._stepper
    for _ in range(3_600_000):
        now = stepper._compute_now(now=None, dt=0.001)
    assert close(now, start + 3600)
