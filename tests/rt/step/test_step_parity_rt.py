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
    result = step_parity(outputs, [0, 1, 2], equal=lambda a, b: a == b and a is not None)
    assert (result.status, result.ticks, result.compared) == ("mismatch", 3, 6)
    assert result.mismatches == {"signal": 1, "inverted": 1}
    assert result.first_mismatch == {"signal": 1.0, "inverted": 1.0}


@pytest.mark.parametrize("ticks", [[], [0, 0, 1], [0, -1], [0, np.nan], [0, np.inf]])
def test_step_parity_refuses_zero_invalid_and_duplicate_ticks(ticks):
    result = step_parity({"x": Behavior.constant(1)}, ticks, equal=lambda a, b: a == b)
    assert result.status == "incomplete" and result.reason
    assert result.ticks == result.compared == min(len(ticks), 1)


def test_step_parity_reports_unsupported_and_skipped_schedule_ticks():
    unsupported = step_parity({"x": Behavior(lambda t: t)}, [0], equal=lambda a, b: a == b)
    assert unsupported.status == "incomplete" and "cannot compile" in unsupported.reason
    assert unsupported.compared == 0
    memory = Behavior.sampled([0, 1, 2], [False, True, False]).latch()
    refused = step_parity({"x": memory}, [0, 2], equal=lambda a, b: a == b)
    assert refused.status == "incomplete" and "passes over time" in refused.reason
    assert refused.compared == 1
