# SPDX-License-Identifier: Apache-2.0
"""running_max and running_min compare ints and floats by their exact values."""

import math
import random

import numpy as np
import pytest

from retriever import Behavior
from retriever.rt.step import step_program

BIG = 2**53
INF = math.inf


def typed(values):
    """Keep int and float apart. A NumPy scalar counts as its Python value."""
    values = [v.item() if isinstance(v, np.generic) else v for v in values]
    return [(type(v), v) for v in values]


def running(method, samples):
    """Return the direct samples. The compiled steps must give the same values and types."""
    times = [float(i) for i in range(len(samples))]
    rule = getattr(Behavior.sampled(times, samples), method)()
    direct = [rule.at(t) for t in times]
    for strict in (False, True):
        stepped = step_program({"out": rule}, strict_inputs=strict).replay(times)[1]
        assert typed(row["out"] for row in stepped) == typed(direct)
    return direct


@pytest.mark.parametrize(
    "samples,expected",
    [
        ([BIG + 1, float(BIG)], [BIG + 1, BIG + 1]),
        ([float(BIG), BIG + 1], [BIG, BIG + 1]),
        ([BIG + 1, None, float(BIG), float(BIG + 2)], [BIG + 1] * 3 + [BIG + 2]),
        ([2**70 + 1, 2.0**70], [2**70 + 1] * 2),
        ([10**400, 1.5], [10**400] * 2),
        ([np.int64(BIG + 1), np.float64(BIG)], [BIG + 1] * 2),
        ([1.5, INF, BIG + 1], [1.5, INF, INF]),
        ([float("nan"), BIG + 1, 0.5], [None, BIG + 1, BIG + 1]),
    ],
)
def test_large_ints_keep_their_value_next_to_floats(samples, expected):
    assert running("running_max", samples) == expected
    flipped = [None if v is None else -v for v in samples]
    assert running("running_min", flipped) == [
        None if v is None else -v for v in expected
    ]


def test_an_int_that_a_float_holds_still_becomes_a_float():
    for samples, expected in (
        ([2, 2.5, 1], [2, 2.5, 2.5]),
        ([2.5, 3], [2.5, 3.0]),
        ([3, 2.5], [3, 3.0]),
        ([1.5, 2**60], [1.5, 2.0**60]),
    ):
        assert typed(running("running_max", samples)) == typed(expected)


def test_an_int_above_64_bits_stays_an_int():
    for samples in ([0.5, 2**64], [2.0**64, 2**70], [2**64, 0.5]):
        for sign, method in ((1, "running_max"), (-1, "running_min")):
            rule = getattr(Behavior.sampled([0, 1], [sign * v for v in samples]), method)()
            expected = [(int, sign * (max(v for v in samples if type(v) is int) + 1))]
            assert typed([(rule + sign).at(1)]) == expected
            assert typed([step_program(rule + sign).replay([0, 1])[1][1]]) == expected


def test_mixed_streams_match_an_exact_reference_and_never_move_back():
    rng = random.Random(11)
    for _ in range(40):
        ints = [rng.choice([-1, 1]) * (BIG + rng.randint(-4, 4)) for _ in range(12)]
        samples = [float(v) if rng.random() < 0.5 else v for v in ints]
        # Python compares an int with a float exactly.
        highs = [max(samples[: i + 1]) for i in range(len(samples))]
        lows = [min(samples[: i + 1]) for i in range(len(samples))]
        assert running("running_max", samples) == highs == sorted(highs)
        assert running("running_min", samples) == lows == sorted(lows, reverse=True)
