---
title: "Composable Pipelines"
---

# Composable Pipelines

Reusable robot subsystems often need two surfaces: a live graph that downstream users can inspect and modify, and a single-stage wrapper that fits inside a larger graph.

## 1. Export A Live Pipeline Factory

Use this when downstream code wants to inspect, replace, or rewire internal Flows.

```python
from retriever import hub
from retriever.flow import Rate

pipe = hub.use("your-org/lidar-slam:BuildSlamPipeline")()
frontend = pipe.select_flow("frontend")
pipe.replace(frontend, ReplayFrontend() @ Rate(hz=10))
```

## 2. Export A Pipeline-Flow Factory

Use this when downstream code wants to treat the whole sub-pipeline as one reusable stage.

```python
from retriever import hub
from retriever.flow import Latest, Rate

slam_stage = hub.use("your-org/lidar-slam:BuildSlamPipelineFlow")() @ Rate(hz=10)
camera.then(slam_stage, sync=Latest())
```

Important boundary:

- direct `flow.step(...)` on this wrapper is local/in-process
- the wrapper itself is not the backend artifact
- when nested inside a larger `Pipeline`, Retriever lowers the wrapper into flat IR so multiprocessing and dora backends can execute the inner nodes normally

Timing of a nested wrapper:

- the inner Flows keep their own clocks; the clock attached to the wrapper (`@ Rate(hz=10)` above) does not gate them, on any backend
- in `Pipeline.step()`, the wrapper passes the current input samples on every step. A sample can change when a window expires. Only an arriving event can activate an inner Trigger clock.
- a port with both an internal and an external source requires `Latest()` on both connections when using `Pipeline.step()`. The flattened backend combines the original streams before sampling.
- on a shared one-slot `Latest()` input, a future event can evict the visible sample in the flat graph before its timestamp becomes visible, while the stepped wrapper keeps the internal sample until the future arrival is visible.
- with `Latest(buffer_size=2)` on both connections, the flat buffer can retain a visible sample alongside one future event. It samples the newest visible value. Enough future events can still fill the buffer and evict the visible sample.
- equal timestamps on a shared input resolve by delivery order, which can differ across backends.
- `Hold(debounce=...)` with a positive debounce requires an inner consumer that samples each arrival on that port. A Rate clock or a Trigger on the same port works.
- for a future-stamped input using `Latest()`, a stepped wrapper keeps the arrival pending until the timestamp is visible. A flat Trigger consumes the arrival when it first runs. If that step precedes the timestamp, it sees no signal and needs another arrival to run again.
- with `Hold()` or `Linear()`, both flat and wrapped Trigger flows keep a future arrival pending and run on the first step at or after its timestamp. This also applies when an unstamped injection takes the previous step time and the next step rewinds.
- the wrapper emits only outputs that an inner Flow produced in that step
- an output with no new value carries no event; use `sync=Latest()` downstream to keep the previous value

## Compose a local pipeline

Use `Pipeline.as_flow()` to compose an authored graph in the same program.
A mapping names each external port and selects its internal `node_id.port`.
An iterable of selectors keeps the inferred port names.

```python
from retriever.flow import Flow, Latest, Pipeline, Rate, Trigger, io


@io
class Value:
    value: int


class Increment(Flow[Value, Value]):
    def step(self, x):
        return Value(value=x.value + 1)


with Pipeline("arithmetic") as inner:
    (Increment() @ Trigger("value")).named("increment")

with Pipeline("program") as outer:
    stage = (
        inner.as_flow(
            input_ports={"value": "increment.value"},
            output_ports={"value": "increment.value"},
        )
        @ Trigger("value")
    ).named("stage")
    sink = (Increment() @ Rate(hz=16)).named("sink")
    stage.then(sink, sync=Latest())

try:
    outer.inject_input(stage, "value", 4, timestamp=0)
    first = outer.step(now=0, honor_rates=True)
    idle = outer.step(now=1 / 16, honor_rates=True)
    assert first.children["stage"].executed == ["increment"]
    assert idle.children["stage"].executed == []
    assert first.outputs["sink"].value == idle.outputs["sink"].value == 6
finally:
    outer.close_stepper()
```

Build a fresh inner pipeline for each independent instance. Its flows own
their state and their clocks. A wrapper can expose ports from other wrappers.
`Pipeline.step()` reports each wrapper's inner execution in `StepResult.children`.
`Pipeline.validate()` lowers the groups to leaf nodes and keeps their hierarchy
in the IR visualization metadata.

## Surface Grammar

Explicit pipeline surfaces use:

```text
flow_id.port
```

Resolution order:

1. exact flow id / node id
2. unique flow class name fallback

Recommendation:

- name internal handles with `.named("camera")`, `.named("frontend")`, `.named("planner")`
- use stable ids in `input_ports=[...]` and `output_ports=[...]`

```python
source = (Camera() @ Rate(hz=10)).named("camera")
frontend = (Frontend() @ Rate(hz=10)).named("frontend")
```

Then publish the stable surface:

```python
@register_pipeline(
    "slam_stage",
    surface_policy="explicit",
    input_ports=["frontend.threshold"],
    output_ports=["camera.image", "frontend.pose"],
)
def build_slam_stage():
    ...
```

## Visualizing Composition

`Pipeline.visualize(...)` and `IR.visualize(...)` preserve wrapped-pipeline context for `build_pipeline_flow(...)` stages. In HTML and ASCII views, a nested pipeline stage is rendered as a grouped pipeline box around the lowered inner Flows, with:

- the wrapped pipeline name
- surfaced input/output bindings
- a summary of the internal Flow graph

Run the core composition demo:

```bash
pixi run demo-composable-pipelines
pixi run docs-tutorial-composable-html
```
