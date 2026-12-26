import pytest

from retriever.flow import Flow, Latest, Pipeline, Prev, Rate, Trigger, io
from retriever.registry.pipeline import PipelineRegistry


@io
class CameraFrame:
    rgb: int
    pose: int
    goal: str


@io
class Motion:
    target: int


class Camera(Flow[None, CameraFrame]):
    def __init__(self, rgb):
        super().__init__()
        self.rgb = rgb

    def init_config(self):
        return {"rgb": self.rgb}

    def step(self, _):
        return CameraFrame(rgb=self.rgb, pose=1, goal="reach")


class Bind(Flow[CameraFrame, Motion]):
    def reset(self):
        self.arrivals = 0

    def step(self, frame):
        assert frame.goal == "reach"
        self.arrivals += 1
        return Motion(target=frame.rgb + frame.pose + self.arrivals)


class Control(Flow[Motion, Motion]):
    def step(self, motion):
        return Motion(target=motion.target)


def motion_group():
    inner = Pipeline("binding")
    with inner:
        (Bind() @ Trigger("rgb")).named("bind")

    middle = Pipeline("planning")
    with middle:
        (
            inner.as_flow(
                input_ports={"image": "bind.rgb", "pose": "bind.pose", "goal": "bind.goal"},
                output_ports=("bind.target",),
            )
            @ Trigger("image")
        ).named("binding")
    return middle


def task_pipeline(*, composite, collision=False):
    outer = Pipeline("paired")
    with outer:
        for name, camera_hz, rgb in [("left", 1, 100), ("right", 2, 200)]:
            camera = (Camera(rgb) @ Rate(hz=camera_hz)).named(f"{name}_camera")
            control = (Control() @ Rate(hz=16)).named(f"{name}_control")
            if composite:
                plan = (
                    motion_group().as_flow(
                        input_ports={
                            "rgb": "binding.image",
                            "pose": "binding.pose",
                            "goal": "binding.goal",
                        },
                        output_ports={"command": "binding.target"},
                    )
                    @ Rate(hz=3)
                ).named(name)
                camera.then(plan, sync=Latest()).then(
                    control, map={"command": "target"}, sync=Latest()
                )
            else:
                bind = (Bind() @ Trigger("rgb")).named(f"{name}_bind")
                camera.then(bind, sync=Latest()).then(control, sync=Latest())
        if collision:
            # An authored sibling can overlap the prefix a wrapper would use.
            (Camera(0) @ Rate(hz=1)).named("left__binding__bind")
    return outer


def test_composite_steps_match_flat_at_two_independent_camera_rates():
    flat = task_pipeline(composite=False)
    nested = task_pipeline(composite=True)
    try:
        expected = flat.run_logical(2.0)
        actual = nested.run_logical(2.0)
        assert len(actual) == len(expected) == 32
        for step, control in zip(actual, expected, strict=True):
            assert step.now == control.now
            assert control.children == {}
            for name, every in [("left", 16), ("right", 8)]:
                sink = f"{name}_control"
                assert step.outputs[sink] == control.outputs[sink]
                assert step.outputs[sink].target == (100 if name == "left" else 200) + 2 + (
                    round(step.now * 16) // every
                )
                planning = step.children[name]
                assert planning.now == step.now
                assert planning.executed == ["binding"]
                binding = planning.children["binding"]
                assert binding.now == step.now
                fires = f"{name}_bind" in control.executed
                assert binding.executed == (["bind"] if fires else [])
                assert step.outputs[name]._has_signal("command") == fires
                assert binding.children == {}

        nested.reset()
        fresh = nested.run_logical(1 / 16)
        assert fresh[0].outputs["left_control"].target == 102
        assert fresh[0].outputs["right_control"].target == 202
    finally:
        nested.close_stepper()
        flat.close_stepper()


@pytest.mark.parametrize("collision", [False, True])
def test_nested_lowering_rewires_leaf_ports_and_keeps_group_ids_unique(collision):
    pipe = task_pipeline(composite=True, collision=collision)
    ir = pipe.validate()
    authored = pipe.validate(lower_composite_flows=False)
    assert {"left", "right"} <= {node.id for node in authored.nodes}
    assert not {"left", "right"} & {node.id for node in ir.nodes}

    expected_edges = set()
    for name in ("left", "right"):
        leaf = f"{name}__binding__bind"
        if collision and name == "left":
            leaf += "__2"
        node = ir.get_node(leaf)
        assert node.type == "Bind"
        groups = node.config["viz"]["pipeline_groups"]
        assert [group["group_id"] for group in groups] == [
            f"__pipeline_group__{name}",
            f"__pipeline_group__{name}__binding",
        ]
        assert all(group["lowered_node_id"] == leaf for group in groups)
        expected_edges.update(
            (f"{name}_camera", port, leaf, port) for port in ("rgb", "pose", "goal")
        )
        expected_edges.add((leaf, "target", f"{name}_control", "target"))
    assert {
        (edge.source.node, edge.source.port, edge.destination.node, edge.destination.port)
        for edge in ir.edges
    } == expected_edges


def test_nested_recurrent_flow_uses_its_inner_rate_and_previous_tick():
    class Increment(Flow[Motion, Motion]):
        def step(self, motion):
            return Motion(target=motion.target + 1)

    leaf = Pipeline("memory", cycles="strict")
    with leaf:
        (Increment() @ Rate(hz=8)).named("increment")
    region = Pipeline("recurrent", cycles="strict")
    with region:
        (leaf.as_flow(
            input_ports=("increment.target",),
            output_ports=("increment.target",),
        ) @ Rate(hz=3)).named("memory")

    with Pipeline("loop", cycles="strict") as loop:
        model = (
            region.as_flow(input_ports=("memory.target",), output_ports=("memory.target",))
            @ Rate(hz=3)
        ).named("model")
        act = (Control() @ Rate(hz=16)).named("act")
        model.then(act, sync=Latest()).then(model, sync=Prev(initial=0))

    try:
        result = loop.run_logical(0.25)
    finally:
        loop.close_stepper()
    assert [row.outputs["act"].target for row in result] == [1, 1, 2, 2]
    assert [
        row.children["model"].children["memory"].executed for row in result
    ] == [["increment"], [], ["increment"], []]


def test_registered_surfaces_use_authored_composite_ports():
    registry = PipelineRegistry()
    registry.register(
        "planning",
        motion_group,
        surface_policy="explicit",
        input_ports={"rgb": "binding.image", "pose": "binding.pose", "goal": "binding.goal"},
        output_ports={"motion": "binding.target"},
    )

    surface = registry.build_surface("planning")
    assert [(p.external_name, p.node_id, p.port) for p in surface.inputs] == [
        ("rgb", "binding", "image"),
        ("pose", "binding", "pose"),
        ("goal", "binding", "goal"),
    ]
    flow = registry.build_flow("planning")
    assert surface == flow.surface
    try:
        assert flow.step(flow.input_type(rgb=4, pose=1, goal="reach")).motion == 6
        assert not flow.step(None)._has_signal("motion")
    finally:
        flow.finalize()
    assert [node.id for node in registry.build_ir("planning").nodes] == ["binding__bind"]


@pytest.mark.parametrize(
    "selectors, error",
    [
        ({"class": "bind.rgb"}, "Invalid external pipeline port name"),
        ({"_internal": "bind.rgb"}, "Invalid external pipeline port name"),
        ({"frame": "bind.unknown"}, "did not match"),
        ({"frame": "bind.rgb", "other": "bind.rgb"}, "only one external name"),
        (("bind.rgb", "bind.rgb"), "only one external name"),
    ],
)
def test_as_flow_rejects_invalid_input_bindings(selectors, error):
    pipe = Pipeline("binding")
    with pipe:
        (Bind() @ Trigger("rgb")).named("bind")
    with pytest.raises(ValueError, match=error):
        pipe.as_flow(input_ports=selectors, output_ports=("bind.target",))
