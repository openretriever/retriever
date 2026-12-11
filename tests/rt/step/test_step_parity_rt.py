from operator import eq

import numpy as np
import pytest

from retriever.flow.types import Behavior
from retriever.rt.step import step_parity


def test_step_parity_counts_matches_and_uses_the_supplied_oracle():
    signal = Behavior.sampled([0, 1, 2], [False, None, True])
    outputs = {"signal": signal, "inverted": ~signal}
    result = step_parity(outputs, iter([0, 1, 2]), equal=lambda a, b: type(a) is type(b) and a == b)
    assert (result.status, result.ticks, result.compared) == ("match", 3, 6)
    assert not result.mismatches
    assert result.refused is None
    result = step_parity(outputs, [0, 1, 2], equal=lambda a, b: a == b and a is not None)
    assert (result.status, result.ticks, result.compared) == ("mismatch", 3, 6)
    assert result.mismatches == {"signal": 1, "inverted": 1}
    assert result.first_mismatch == {"signal": (1.0, None, None), "inverted": (1.0, None, None)}


def test_step_parity_collapses_tied_ticks_and_uses_the_last_recorded_value():
    signal = Behavior.sampled([0, 0, 1], [False, True, False]).latch()
    result = step_parity({"x": signal}, [0, 0, 1], equal=eq)
    assert (result.status, result.ticks, result.compared, result.refused) == ("match", 2, 2, None)


def test_step_parity_keeps_the_first_actual_and_expected_samples():
    signal = Behavior.sampled([0, 2], [10, 20]).prev()
    result = step_parity({"x": signal}, [0, 1, 2], equal=eq, schedule="tick")
    assert result.status == "mismatch"
    assert result.first_mismatch == {"x": (1.0, 10, None)}


@pytest.mark.parametrize("ticks", [[0, -1], [0, np.nan], [0, np.inf]])
def test_step_parity_refuses_invalid_ticks(ticks):
    result = step_parity({"x": Behavior.constant(1)}, ticks, equal=eq)
    assert result.status == "incomplete" and result.reason
    assert result.refused == "ticks"
    assert result.ticks == result.compared == 1


def test_step_parity_is_incomplete_without_ticks():
    result = step_parity({"x": Behavior.constant(1)}, [], equal=eq)
    assert (result.status, result.ticks, result.compared) == ("incomplete", 0, 0)
    assert result.reason and result.refused is None


def test_step_parity_reports_unsupported_and_skipped_schedule_ticks():
    unsupported = step_parity({"x": Behavior(lambda t: t)}, [0], equal=lambda a, b: a == b)
    assert unsupported.status == "incomplete" and "cannot compile" in unsupported.reason
    assert unsupported.refused == "compile"
    assert unsupported.compared == 0
    memory = Behavior.sampled([0, 1, 2], [False, True, False]).latch()
    refused = step_parity({"x": memory}, [0, 2], equal=lambda a, b: a == b)
    assert refused.status == "incomplete" and "passes over time" in refused.reason
    assert refused.refused == "step"
    assert refused.compared == 1


def test_step_parity_propagates_invalid_schedule_option():
    with pytest.raises(ValueError, match="schedule must be"):
        step_parity({"x": Behavior.constant(1)}, [0], equal=eq, schedule="bogus")
