"""Storage leaves record their column in ``expr``; ``sources(stream)`` lists the columns a stream reads."""

from __future__ import annotations

import pytest

np = pytest.importorskip("numpy")

from retriever.flow.step_program import step_program  # noqa: E402
from retriever.flow.types import Behavior, EventStream  # noqa: E402
from retriever.storage import Storage, sources  # noqa: E402

BACKENDS = ("numpy", "python")
T = np.array([0.0, 0.5, 1.0, 1.5])


def _store(backend="numpy"):
    return Storage.from_numpy(T, {
        "speed": np.array([0.0, 0.2, np.nan, 0.1]),
        "gripper.closed": np.array([False, True, True, False]),
        "pose": np.tile([1.0, 2.0, 3.0, 0.0, 0.0, 0.0, 1.0], (4, 1)),
        "count": np.array([1, 2, 3, 4]),
    }, backend=backend)


@pytest.mark.parametrize("backend", BACKENDS)
def test_behavior_records_its_column_and_keeps_values_and_metadata(backend):
    store = _store(backend)
    speed = store.behavior("speed")
    assert speed.expr.op == "sampled" and speed.expr.params["source"] == "speed"
    assert "index" not in speed.expr.params
    assert [speed.at(t) for t in T] == [0.0, 0.2, None, 0.1]              # NaN is still missing
    assert (speed.dtype, speed.shape) == (np.dtype(float), ())
    assert (speed.expr.dtype, speed.expr.shape) == (speed.dtype, speed.shape)
    plain = Behavior.sampled(store.times, np.ma.masked_invalid(store.column("speed").numpy()))
    assert [plain.held_for(0.4).at(t) for t in T] == [speed.held_for(0.4).at(t) for t in T]
    assert store.behavior("gripper.closed").expr.params["source"] == "gripper.closed"


def test_indexed_column_records_its_index():
    pos = _store().column("pose")[..., :3].behavior()
    assert pos.expr.params["source"] == "pose"
    assert pos.expr.params["index"] == (Ellipsis, slice(None, 3))
    assert pos.at(0.0).tolist() == [1.0, 2.0, 3.0] and pos.shape == (3,)
    chained = _store().column("pose")[:5][..., 1].behavior()
    assert sources(chained) == ("pose",)
    assert chained.expr.params["index"] == ((slice(None, 5),), (Ellipsis, 1))
    assert chained.shape == () and chained.at(0.0) == 2.0


@pytest.mark.parametrize("backend", BACKENDS)
def test_events_are_a_leaf_that_names_its_column(backend):
    ev = _store(backend).events("count")
    assert isinstance(ev, EventStream)
    assert ev.expr.op == "events" and ev.expr.operands == () and ev.expr.params["source"] == "count"
    assert ev.between(0.5, 1.5).expr.params["source"] == "count"
    assert ev.events() == [(0.0, 1), (0.5, 2), (1.0, 3), (1.5, 4)]          # the events are unchanged
    assert _store(backend).column("pose")[..., 2].events().expr.params["index"] == (Ellipsis, 2)


def test_sources_walks_operands_and_held_event_streams_in_first_seen_order():
    store = _store()
    speed, closed = store.behavior("speed"), store.behavior("gripper.closed")
    clock = Behavior.sampled(T, np.zeros(len(T)))
    check = ((speed > 0.1) & closed).on(clock) | (speed < 0.0)
    assert sources(check) == ("speed", "gripper.closed")                    # each column once
    assert sources(store.events("count").hold(0) > 2) == ("count",)
    assert sources(store.column("pose")[..., :3].behavior().norm()) == ("pose",)
    assert sources(Behavior.constant(1.0) + 2.0) == ()
    assert sources(speed.map(lambda v: v)) == ()                             # an opaque function hides its inputs
    assert sources(Behavior.stack([closed, speed > 0]).all().held_for(0.5)) == ("gripper.closed", "speed")


def test_sources_reads_any_leaf_that_records_a_source():
    leaf = Behavior.sampled(T, np.ones(len(T)))
    tagged = Behavior(leaf.sample, schedule=leaf.schedule,
                      expr=leaf.expr._replace(params={**leaf.expr.params, "source": "external/x"}))
    assert sources(tagged * 2.0 + _store().behavior("speed")) == ("external/x", "speed")


def test_step_program_names_storage_inputs_by_column_and_keeps_held_events_as_inputs():
    store = _store()
    speed, count = store.behavior("speed"), store.events("count").hold(0)
    out = {"fast": (speed > 0.1).held_time(), "many": count >= 3}
    prog = step_program(out)
    assert set(prog.inputs) == {"speed", "count"}
    _, outs = prog.replay(T)
    assert [o["fast"] for o in outs] == [out["fast"].at(t) for t in T]
    assert [o["many"] for o in outs] == [out["many"].at(t) for t in T]
