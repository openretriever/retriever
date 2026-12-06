"""retriever.stream(..., kind="behavior"): the factory for Behaviors; Behavior is
the class name of the value-over-time kind of Stream."""

from __future__ import annotations

import pytest

np = pytest.importorskip("numpy")

import retriever  # noqa: E402
from retriever import Behavior, EventStream  # noqa: E402
from retriever.flow.types import TimedBuffer  # noqa: E402


def behavior(value, **kwargs):
    return retriever.stream(value, kind="behavior", **kwargs)


def test_behavior_is_the_class_name():
    import retriever.rt as rt
    import retriever.flow.types as flow_types

    assert Behavior.__name__ == "Behavior"
    assert Behavior.__qualname__ == "Behavior"
    for module in (retriever, rt, flow_types):
        assert module.Behavior is Behavior
    assert flow_types.StreamExpr.__name__ == "StreamExpr"
    assert {"Stream", "stream", "Behavior", "EventStream"} <= set(retriever.__all__)
    assert {"Stream", "Behavior", "EventStream"} <= set(rt.__all__)
    assert isinstance(behavior(1.0), retriever.Behavior)


def test_public_stream_names_are_exact():
    import retriever.rt as rt

    expected = {"Stream", "stream", "behavior", "event_stream", "Behavior", "EventStream"}
    assert expected <= set(retriever.__all__)
    stream_like = {n for n in retriever.__all__ if n.lower() in {"stream", "behavior", "event_stream", "eventstream", "streamexpr"}}
    assert stream_like == expected
    assert {"Stream", "Behavior", "EventStream"} <= set(rt.__all__)


def test_repr_and_errors_say_behavior():
    s = behavior(1.0)
    assert repr(s).startswith("Behavior(")
    with pytest.raises(TypeError, match="A Behavior has no single truth value"):
        bool(s)
    with pytest.raises(ValueError, match=r"Behavior\.prev needs a sampling schedule"):
        s.prev()


def test_behavior_is_returned_unchanged():
    b = Behavior.time()
    assert behavior(b) is b


def test_event_stream_gives_the_held_value():
    buf = TimedBuffer([(0.0, 18.0), (1.0, 21.0)])
    held = behavior(buf)
    assert held.expr.op == "hold"
    assert held.at(-1.0) is None
    assert held.at(0.5) == 18.0
    assert held.at(2.0) == 21.0
    assert behavior(buf, initial=0.0).at(-1.0) == 0.0
    lazy = behavior(EventStream(lambda: TimedBuffer([(1.0, "a")])), initial="none")
    assert lazy.at(0.0) == "none"
    assert lazy.at(1.0) == "a"


def test_times_gives_a_sampled_series():
    s = behavior([1, 2, 3], times=[0.0, 1.0, 2.0])
    assert s.expr.op == "sampled"
    assert s.at(1.5) == 2
    assert s.at(-1.0) is None
    assert behavior(np.array([1.0, 2.0]), times=[0.0, 1.0], initial=0.0).at(-1.0) == 0.0
    assert list(s.schedule()) == [0.0, 1.0, 2.0]


def test_callable_gives_a_function_of_time():
    s = behavior(lambda t: 2 * t)
    assert s.at(3.0) == 6.0
    assert s.expr is None


@pytest.mark.parametrize("value", [3, 2.5, True, "idle", [1, 2], np.array([1.0, 2.0])])
def test_other_values_give_a_constant(value):
    s = behavior(value)
    assert s.expr.op == "constant"
    assert s.at(0.0) is value
    assert s.at(99.0) is value
    assert s.schedule is None


@pytest.mark.parametrize(
    "value",
    [Behavior.constant(1.0), TimedBuffer([(0.0, 1)]), lambda t: t],
    ids=["behavior", "event_stream", "callable"],
)
def test_times_with_behavior_stream_or_callable_raises(value):
    with pytest.raises(TypeError, match="times="):
        behavior(value, times=[0.0])


@pytest.mark.parametrize(
    "value",
    [Behavior.constant(1.0), lambda t: t, 5.0],
    ids=["behavior", "callable", "constant"],
)
def test_initial_without_effect_raises(value):
    with pytest.raises(TypeError, match="initial="):
        behavior(value, initial=0.0)
