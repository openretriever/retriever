import pytest

np = pytest.importorskip("numpy")

from retriever.flow.evaluation import evaluate, graph, step_parity
from retriever.flow.types import Behavior
from retriever.storage import Storage, sources


def test_evaluate_keeps_caller_order_and_does_not_coerce():
    reads = []

    def behavior(name, value):
        def sample(t):
            reads.append((name, t))
            return value

        return Behavior(sample)

    rows = evaluate({"unknown": behavior("unknown", None), "false": behavior("false", False)}, [2, 1, 1])
    assert not reads
    assert list(rows) == [(t, {"unknown": None, "false": False}) for t in (2, 1, 1)]
    assert reads == [(name, t) for t in (2, 1, 1) for name in ("unknown", "false")]


def test_graph_preserves_identity_and_stream_parameters_without_sampling():
    first = Storage.from_pylists([0], {"sensor": [0]})
    second = Storage.from_pylists([0], {"sensor": [1]})
    a, b = first.behavior("sensor"), second.behavior("sensor")
    held = first.events("sensor").hold()
    opaque = Behavior(lambda t: pytest.fail("graph must not sample"))
    outputs = {"sum": a + b, "shared": a, "held": held, "opaque": opaque}
    g = graph(outputs)
    assert g == graph(outputs)
    assert len([node for node in g.nodes if node.source == "sensor"]) == 3
    operands = [edge for edge in g.edges if edge.consumer_id == g.roots["sum"]]
    assert [edge.slot for edge in operands] == [0, 1]
    assert operands[0].operand_id == g.roots["shared"] != operands[1].operand_id
    assert any(edge.consumer_id == g.roots["held"] and edge.slot == "stream" for edge in g.edges)
    assert g.nodes[g.roots["opaque"]].opaque
    assert sources(held) == ("sensor",)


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


def test_adapter_storage_paths_mix_with_external_sparse_samples():
    from retriever.sim import Binding, Sparse

    store = Storage.from_pylists([0, 1, 2], {"raw": [False, None, True]})
    sim = Binding.from_storage(store, paths={"raw": "device/d/state.ready"}, sep="/",
                               extra_series={"joint/j/q": Sparse([1], [3])}, frame_rows=[1])
    ready = sim.device("d")["state.ready"]
    assert sources(ready) == ("device/d/state.ready", "raw")
    assert [ready.at(t) for t in sim.rows] == [False, None, True]
    assert [sim.joint("j").q.at(t) for t in sim.rows] == [None, 3, None]


def test_graph_includes_event_clock_without_sampling_it():
    store = Storage.from_pylists([0, 1], {"reading": [0, 1], "tick": [True, False]})
    clock = store.events("tick")
    scheduled = store.behavior("reading").on(clock)
    borrowed = Behavior.constant(2).on(scheduled)
    opaque = Behavior(lambda _: 0, schedule=scheduled.schedule)
    streams = {"scheduled": scheduled, "borrowed": borrowed, "opaque": opaque, "clock": clock}
    result = graph(streams)
    for name in ("scheduled", "borrowed", "opaque"):
        edges = [edge for edge in result.edges if edge.consumer_id == result.roots[name]
                 and edge.slot == "schedule"]
        assert [edge.operand_id for edge in edges] == [result.roots["clock"]]
    assert set(sources(scheduled)) == {"reading", "tick"}
    assert sources(borrowed) == sources(opaque) == ("tick",)


def test_graph_marks_opaque_host_schedules_without_calling_them():
    def host_clock():
        pytest.fail("graph must not call a host schedule")

    value = Behavior.constant(1)
    found = graph({"host": value.on(host_clock), "fixed": value.on([0, 1])})
    assert found.nodes[found.roots["host"]].opaque
    assert not found.nodes[found.roots["fixed"]].opaque
