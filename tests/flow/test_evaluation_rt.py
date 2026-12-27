import pytest

np = pytest.importorskip("numpy")

from retriever.flow.evaluation import evaluate, graph
from retriever.flow.types import Behavior
from retriever.rt.step import step_program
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


def test_graph_node_kinds():
    storage = Storage.from_pylists([0, 1], {"x": [0, 1]})
    x = storage.behavior("x")
    outputs = {
        "source": x, "constant": Behavior.constant(1), "pointwise": x + 1,
        "memory": x.prev(), "frozen": x.frozen_after(1.0),
        "opaque": Behavior(lambda t: pytest.fail("graph must not sample")),
    }
    result = graph(outputs)
    assert {name: result.nodes[i].kind for name, i in result.roots.items()} == {
        name: name for name in outputs
    }
    assert result.nodes[-1].opaque
    applied = graph({"apply": x.apply(abs)})
    assert applied.nodes[0].kind == "pointwise" and applied.nodes[0].opaque


def test_graph_edge_roles():
    value = Behavior.sampled([0, 1], [[0, 1], [2, 3]])
    gate = Behavior.sampled([0, 1], [True, False]).on(value)
    mask = value > 0
    index = Behavior.sampled([0, 1], [0, 1]).on(value)
    outputs = {
        "upper_only": value.between(hi=3),
        "clip": value.clip(1, 2),
        "latch": gate.latch(reset=~gate),
        "accumulated": gate.accumulated_when(reset=~gate),
        "default": value.default(-1),
        "static_index": value[0],
        "dynamic_mask": value[mask],
        "dynamic_index": value[index],
        "last": value.last_when(gate),
        "select": Behavior.select(gate, value, -1),
        "hold": gate.rising().hold(),
        "capture": value.captured_at(0.0),
        "freeze": value.frozen_after(0.0),
        "sum": value + value,
        "stack": Behavior.stack([value, value]),
        "on": value.on(gate.rising()),
    }
    result = graph(outputs)
    assert {
        name: [(e.slot, e.role) for e in result.edges if e.consumer_id == i]
        for name, i in result.roots.items()
    } == {
        "upper_only": [(0, "value"), (1, "hi")],
        "clip": [(0, "value"), (1, "lo"), (2, "hi")],
        "latch": [(0, "value"), (1, "reset")],
        "accumulated": [(0, "value"), (1, "reset")],
        "default": [(0, "value"), (1, "fill")],
        "static_index": [(0, "value")],
        "dynamic_mask": [(0, "value"), (1, "mask")],
        "dynamic_index": [(0, "value"), (1, "index")],
        "last": [(0, "value"), (1, "gate")],
        "select": [(0, "control"), (1, "true"), (2, "false")],
        "hold": [("stream", "stream"), ("schedule", "schedule")],
        "capture": [(0, "value")],
        "freeze": [(0, "value")],
        "sum": [(0, "operand"), (1, "operand")],
        "stack": [(0, "operand"), (1, "operand")],
        "on": [(0, "value"), ("schedule", "schedule")],
    }


def test_graph_uses_key_role_when_index_dtype_is_undeclared():
    value = Behavior.sampled([0, 1], [[0, 1], [2, 3]])
    key = Behavior(lambda t: np.array([False, True]))
    assert key.dtype is None
    indexed = value[key]
    np.testing.assert_array_equal(indexed.at(0), [1])
    result = graph({"indexed": indexed})
    assert [(e.slot, e.role) for e in result.edges if e.consumer_id == result.roots["indexed"]] == [
        (0, "value"), (1, "key"),
    ]


def test_graph_and_step_program_classify_held_data_events_as_a_source():
    events = Storage.from_pylists([0, 1], {"reading": [2, 4]}).events("reading")
    held = events.hold()
    result = graph({"held": held, "events": events})
    assert result.nodes[result.roots["held"]].kind == "source"
    assert result.nodes[result.roots["events"]].kind == "source"
    assert any(e.consumer_id == result.roots["held"] and e.operand_id == result.roots["events"]
               and e.role == "stream" for e in result.edges)

    program = step_program({"held": held}, schedule="tick")
    assert program.inputs.keys() == {"reading"}
    assert program.inputs["reading"] is held
    _, out = program.step(program.init(), 0.0, {"reading": 9})
    assert out == {"held": 9}


def test_graph_params_keep_values_and_exclude_stream_edges():
    source = Behavior.sampled([0., 1.], [False, True])
    rising = source.rising()
    captured = source.captured_at(.5, eps=.001, skip_missing=True)
    result = graph({"captured": captured, "held": rising.hold(False), "scheduled": source.on(rising)})
    node = result.nodes[result.roots["captured"]]
    assert node.kind == "memory"
    assert {key: node.params[key] for key in ("T", "eps", "skip_missing")} == {
        "T": .5, "eps": .001, "skip_missing": True,
    }
    assert result.nodes[result.roots["held"]].params["initial"] is False
    for name, key in (("held", "stream"), ("scheduled", "schedule")):
        node = result.nodes[result.roots[name]]
        assert key not in node.params
        assert any(edge.consumer_id == node.id and edge.slot == key for edge in result.edges)


def test_graph_node_params_are_a_read_only_snapshot():
    from retriever.flow._behavior_values import StreamExpr

    params = {"label": "original"}
    source = Behavior(lambda t: pytest.fail("graph must not sample"), expr=StreamExpr("input", (), params))
    node = graph({"source": source}).nodes[0]
    params["label"] = "changed later"
    assert node.params == {"label": "original"}
    with pytest.raises(TypeError):
        node.params["label"] = "changed through the graph"


def test_graph_nodes_with_array_params_are_hashable():
    value = np.array([1, 2])
    first = Behavior.constant(value)
    rebuilt = Behavior.constant(value.copy())
    node = graph({"out": first}).nodes[0]
    assert node.params["value"] is first.expr.params["value"]
    assert hash(node) == hash(graph({"out": rebuilt}).nodes[0])


def test_rebuilt_graph_with_array_params_compares_by_value_dtype_and_shape():
    from retriever.flow._behavior_values import StreamExpr

    def outputs(value):
        return {"out": Behavior(lambda t: value, expr=StreamExpr("input", (), {"payload": value}))}

    value = np.array([1, 2], dtype=np.int32)
    result = graph(outputs(value))
    assert result == graph(outputs(value.copy()))
    assert result != graph(outputs(np.array([1, 3], dtype=np.int32)))
    assert result != graph(outputs(value.astype(np.int64)))
    assert result != graph(outputs(value.reshape(1, 2)))


def test_graph_params_compare_scalar_and_array_nans():
    for value in (float("nan"), np.array([1., np.nan])):
        stream = Behavior.constant(value)
        result = graph({"out": stream})
        assert result == graph({"out": stream})
        independent = np.array(value) if isinstance(value, np.ndarray) else float("nan")
        assert result == graph({"out": Behavior.constant(independent)})


@pytest.mark.parametrize("value", [
    np.array([1., np.nan]),
    np.float32(np.nan),
    [float("nan")],
    {"nested": ([np.float32(np.nan)], {"value": float("nan")})},
], ids=["array", "float32", "list", "nested"])
def test_graph_node_params_survive_pickle_and_deepcopy(value):
    import copy
    import pickle

    node = graph({"out": Behavior.constant(value)}).nodes[0]
    restored = pickle.loads(pickle.dumps(node))
    assert restored == node
    assert restored.params["value"] is not node.params["value"]

    copied = copy.deepcopy(node)
    assert copied == node
    if isinstance(value, np.ndarray):
        assert copied.params["value"] is not node.params["value"]


def test_graph_parameter_equality_falls_back_to_identity():
    from retriever.flow._behavior_values import StreamExpr

    class OpaqueParam:
        def __eq__(self, other):
            raise ValueError("comparison is unavailable")

    def build(value):
        return graph({"out": Behavior(lambda t: value, expr=StreamExpr("input", (), {"payload": value}))})

    param = OpaqueParam()
    assert build(param) == build(param)
    assert build(param) != build(OpaqueParam())


@pytest.mark.parametrize("case", ["ordered-dict", "mask", "scalar-dtype"])
def test_graph_parameter_equality_keeps_value_distinctions(case):
    from collections import OrderedDict

    if case == "ordered-dict":
        left, right = OrderedDict([("a", 1), ("b", 2)]), OrderedDict([("b", 2), ("a", 1)])
    elif case == "mask":
        left = [np.ma.array([1], mask=[True])]
        right = [np.ma.array([1], mask=[False])]
    else:
        left, right = {"x": np.float32(np.nan)}, {"x": np.float64(np.nan)}
    assert graph({"g": Behavior.constant(left)}) != graph({"g": Behavior.constant(right)})


def test_graph_compares_only_unmasked_array_values():
    def node(value):
        return graph({"g": Behavior.constant([value])}).nodes[0]

    masked = node(np.ma.array([91., 1., np.nan], mask=[True, False, False]))
    equal = node(np.ma.array([29., 1., np.nan], mask=[True, False, False]))
    assert masked == equal
    assert hash(masked) == hash(equal)
    assert masked != node(np.ma.array([91., 2., np.nan], mask=[True, False, False]))
    assert masked != node(np.array([91., 1., np.nan]))


def test_graph_params_keep_a_fixed_schedule():
    b = Behavior.constant(1)
    result = graph({"f": b.on([0, 1])})
    schedule = result.nodes[result.roots["f"]].params["schedule"]
    assert schedule() == (0., 1.)


def test_graph_kinds_cover_all_step_ops():
    import operator

    from retriever.flow._op_kinds import _FOLDS, _FROZEN, _POINTWISE, _TEMPORAL_FOLDS
    from retriever.rt.step import StepCompileError
    from retriever.temporal import always, eventually, since

    x = Behavior.sampled([0], [1])
    b = x > 0
    v = Behavior.constant(np.array([1, 2])).on(x)
    rising = b.rising()
    by_kind = {
        "source": (x, Behavior.time()),
        "constant": (Behavior.constant(2),),
        "pointwise": (
            x + 1, x - 1, x * 2, x / 2, x < 1, x <= 1, b, x >= 0, x.eq(1), x.ne(0),
            x.maximum(1), x.minimum(1), -x, abs(x), b & b, b | b, ~b, x.between(0, 2),
            x.is_set(), x.is_missing(), v.sum(), v.max(), v.min(), v.mean(), v.norm(),
            v.all(), v.any(), x.clip(0, 1), x.default(0), Behavior.select(b, x, 0),
            v.single(), Behavior.stack([x, x]), v[0], x.apply(abs), x.on(x),
        ),
        "memory": (
            b.held_time(), b.held_for(1.0), b.accumulated_when(), b.latch(), x.prev(),
            x.captured_at(0.0), x.last_when(b), x.running_max(), x.running_min(),
            x.scan(0, lambda acc, t, dt, value: acc), rising, rising.hold(),
            rising.fold(0, operator.add),
        ),
        "frozen": (x.frozen_after(1.0),),
    }
    outputs = {stream.expr.op: stream for streams in by_kind.values() for stream in streams}
    program = step_program(outputs, schedule="tick")
    result = graph(outputs)
    rejected = (
        x.margin_above(0), x.margin_below(0), x.window_min(1), x.window_max(1),
        eventually(b), always(x, within=1), since(b, b), x.sustained_for(1),
    )
    for stream in rejected:
        with pytest.raises(StepCompileError, match=stream.expr.op):
            step_program(stream, schedule="tick")
    rejected_ops = {stream.expr.op for stream in rejected}
    assert _TEMPORAL_FOLDS <= rejected_ops
    assert {node.op for node in program._nodes} | rejected_ops == (_POINTWISE | _FOLDS | _TEMPORAL_FOLDS | {
        "input", "time", "constant", "fold", _FROZEN,
    })
    assert {
        name: result.nodes[i].kind for name, i in result.roots.items()
    } == {stream.expr.op: kind for kind, streams in by_kind.items() for stream in streams}


def test_graph_ordered_mapping_round_trips_and_container_types():
    import copy
    import pickle
    from collections import OrderedDict

    def constant(value):
        return graph({"g": Behavior.constant(value)})

    node = constant(OrderedDict(x=np.array([1., np.nan]))).nodes[0]
    restored = pickle.loads(pickle.dumps(node))
    cloned = copy.deepcopy(node)
    assert node == restored == cloned
    assert hash(node) == hash(restored) == hash(cloned)

    a = constant(OrderedDict(a=1, b=2))
    b = constant(dict(a=1, b=2))
    c = constant(OrderedDict(b=2, a=1))
    assert (a == b, b == c, a == c) == (False, False, False)
    assert constant(dict(b=2, a=1)) == b
    assert constant([1]) != constant((1,))


def test_graph_ordered_mapping_with_shared_nan_key_matches_deepcopy():
    from collections import OrderedDict
    from copy import deepcopy

    value = OrderedDict([(float("nan"), 1)])
    cloned = deepcopy(value)
    assert next(iter(value)) is next(iter(cloned))
    original_graph = graph({"g": Behavior.constant(value)})
    assert original_graph == graph({"g": Behavior.constant(cloned)})
    assert original_graph.nodes[0] == deepcopy(original_graph.nodes[0])
