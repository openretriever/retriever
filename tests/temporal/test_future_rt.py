# SPDX-License-Identifier: Apache-2.0
import tracemalloc

import numpy as np
import pytest

from retriever.temporal import always, input_signal, until
from retriever.temporal import evaluate_batch as evaluate


def test_strict_guard_and_finite_trace():
    v = {"p": [[False, True, False, True]], "q": [[True, False, True, False]]}
    rules = {
        "now": until("p", "q"),
        "next": until("p", "q", (1, 1)),
        "impossible": until("p", "q", (5, 7)),
    }
    out = evaluate(rules, v, [0, 1, 2, 3])
    assert out.truth["now"].tolist() == [[1, 1, 1, 0]]
    assert out.truth["next"].tolist() == [[0, 1, 0, 0]]
    assert out.truth["impossible"].tolist() == [[0, 0, 0, 0]]


def test_nested_truth_at_exact_zero_and_missing_guard():
    p, q = input_signal("p"), input_signal("q")
    p, q = p >= 0, q >= 0
    inner = until(p, q, 0)
    combined = until(~inner, q, (1, 1))
    t = [0, 1, 2]
    v = {"p": [np.nan, 0, 1], "q": [0, 1, 2]}
    out = evaluate({"inner": ~inner, "outer": combined, "wrapped": always(inner)}, v, t)
    assert out.truth["inner"].tolist() == [[0, 0, 0]]
    assert out.truth["outer"].tolist() == [[0, 0, 0]]
    assert out.truth["wrapped"].tolist() == [[1, 1, 1]]
    assert evaluate(until(p, q, (1, 1)), v, t).truth["rule"].tolist() == [[-1, 1, 0]]
    with pytest.raises(RuntimeError, match="finished recording.*evaluate_batch"):
        inner.at(0)


@pytest.mark.parametrize(
    "duration",
    [
        -0.1,
        float("inf"),
        float("nan"),
        True,
        (0,),
        (None, 1),
        (1, 0),
        (0, -1),
        [1, 2, 3],
    ],
)
def test_reject_bad_duration(duration):
    wrong_type = duration is True or duration == (None, 1)
    with pytest.raises(TypeError if wrong_type else ValueError):
        until("x", "y", duration)


def test_all_small_block_widths_and_offsets():
    rng = np.random.default_rng(6711)
    n = 19
    v = {"x": rng.random((3, n)) < 0.8, "y": rng.random((3, n)) < 0.2}
    for delay in range(0, n + 2, 2):
        for width in range(1, n + 2):
            end = delay + width - 1
            got = evaluate(until("x", "y", (delay, end)), v, np.arange(n)).truth[
                "rule"
            ]
            expected = np.zeros_like(got)
            for j in range(n):
                for u in range(j + delay, min(n, j + end + 1)):
                    expected[:, j] |= v["x"][:, j:u].all(axis=1) & v["y"][:, u]
            np.testing.assert_array_equal(got, expected)


def test_linear_memory_with_horizon_sized_windows():
    def peak(n):
        t = np.arange(n)
        data = {k: np.ones((8, n), bool) for k in "xy"}
        rule = until(until("x", "y", (n // 7, n // 2)), "x", n // 3)
        tracemalloc.start()
        try:
            out = evaluate(rule, data, t)
            assert out.truth["rule"].shape == (8, n)
            return tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()

    small, large = peak(1000), peak(10000)
    assert large < 14 * small
    assert large < 256 * 8 * 10000
