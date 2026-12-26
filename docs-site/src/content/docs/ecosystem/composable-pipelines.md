---
title: Composable Pipelines
---
A pipeline is built by a function, so it distributes like one. A Hub module can export a builder that returns a live `Pipeline` (for downstream code to inspect and rewire) or a builder wrapped as a single Flow stage (to drop inside a larger graph). Both surfaces come from the same registered pipeline.

Prove the mechanics locally first — this runs in the core checkout:

```bash
retriever run composable-pipelines
```

```text
=== Extend Declared Pipeline ===
internal flows: ['counter', 'policy']
policy output after replacement: ProcOut(value=104)

=== Compose Pipeline As Flow ===
[outer] value=5 aux=99
wrapped stage output: Tutorial_Composable_CounterOutput(aux=99, value=5)
```

## 1. Register a pipeline with an explicit surface

`register_pipeline` records a builder under a name and declares the external ports downstream code is allowed to touch. Name internal flows with `.named(...)` so those ports have stable ids.

```python
import retriever
from retriever.flow import Flow, Pipeline, Rate, Latest

@retriever.registry.register_pipeline(
    "tutorial.composable_counter",
    surface_policy="explicit",
    input_ports=["policy.bias"],
    output_ports=["counter.aux", "policy.value"],
    overwrite=True,
)
def build_composable_counter() -> Pipeline:
    pipe = Pipeline("tutorial.composable_counter")
    with pipe:
        counter = (Counter() @ Rate(hz=10)).named("counter")
        policy = (BiasPolicy() @ Rate(hz=10)).named("policy")
        counter.then(policy, map={"value": "value"}, sync=Latest())
    return pipe
```

## 2. Extend a live pipeline

Call the builder to get a real `Pipeline`, then reach in by id and rewire it. This is what a downstream consumer does after `hub.use`-ing the builder:

```python
pipe = build_composable_counter()
print("internal flows:", sorted(pipe.get_flow_dict().keys()))   # ['counter', 'policy']

pipe.replace(pipe.select_flow("policy"), OverridePolicy(delta=100) @ Rate(hz=10))
pipe.inject_input("policy", "bias", 3, timestamp=0.0)
result = pipe.step(now=0.0)
print(result.outputs["policy"])   # ProcOut(value=104)
pipe.close_stepper()
```

## 3. Reuse the whole pipeline as one Flow stage

`retriever.registry.build_pipeline_flow(name)` returns the registered pipeline as a Flow you can name, rate, and wire like any other node:

```python
outer = Pipeline("outer.composable_counter")
with outer:
    bias_source = BiasSource(bias=4) @ Rate(hz=10)
    stage = (retriever.registry.build_pipeline_flow("tutorial.composable_counter") @ Rate(hz=10)).named("stage")
    sink = DecisionPrinter() @ Rate(hz=10)
    bias_source.then(stage, sync=Latest())
    stage.then(sink, sync=Latest())

result = outer.step(now=0.0)   # -> [outer] value=5 aux=99
```

Nesting boundary:

- `stage.step(...)` in isolation is local and in-process.
- The wrapper is not itself the backend artifact.
- Inside a larger `Pipeline`, Retriever lowers the wrapper into flat IR, so the multiprocessing and dora backends execute the inner nodes directly.
- In `Pipeline.step()`, inner flows keep their own clocks. They receive the current input samples on each step. Only an arriving event can activate an inner Trigger clock, and the wrapper emits only outputs produced in that step.
- A port with both an internal and an external source requires `Latest()` on both connections in `Pipeline.step()`. The flattened backend combines the original streams before sampling.
- On a shared one-slot `Latest()` input, a future event can evict the visible sample in the flat graph before its timestamp becomes visible, while the stepped wrapper keeps the internal sample until the future arrival is visible.
- With `Latest(buffer_size=2)` on both connections, the flat buffer can retain a visible sample alongside one future event. It samples the newest visible value. Enough future events can still fill the buffer and evict the visible sample.
- Equal timestamps on a shared input resolve by delivery order, which can differ across backends.
- `Hold(debounce=...)` with a positive debounce requires an inner consumer that samples each arrival on that port. A Rate clock or a Trigger on the same port works.
- For a future-stamped input using `Latest()`, a stepped wrapper keeps the arrival pending until the timestamp is visible. A flat Trigger consumes the arrival when it first runs. If that step precedes the timestamp, it sees no signal and needs another arrival to run again.
- With `Hold()` or `Linear()`, both flat and wrapped Trigger flows keep a future arrival pending and run on the first step at or after its timestamp. This also applies when an unstamped injection takes the previous step time and the next step rewinds.
- A wrapper output with no new value carries no event. Use `sync=Latest()` downstream to keep the previous value.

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

## Distributing a builder over Hub

Export the two builders from your module's manifest ([Publishing](/ecosystem/publishing/)):

```toml
[tool.retriever.module.exports]
BuildSlamPipeline     = "lidar_slam.pipeline:build_slam_pipeline"
BuildSlamPipelineFlow = "lidar_slam.pipeline:build_slam_pipeline_flow"
```

Then a consumer reuses either surface exactly as above — a live graph to extend, or a stage to nest:

```python
from retriever import hub
from retriever.flow import Latest, Rate

pipe = hub.use("your-org/lidar-slam:BuildSlamPipeline")()
pipe.replace(pipe.select_flow("frontend"), ReplayFrontend() @ Rate(hz=10))

slam_stage = hub.use("your-org/lidar-slam:BuildSlamPipelineFlow")() @ Rate(hz=10)
camera.then(slam_stage, sync=Latest())
```

## Surface grammar

Explicit ports are `flow_id.port`. Selectors resolve by exact flow/node id first, then fall back to a unique flow class name. Prefer stable `.named(...)` handles and declare them in `input_ports=[...]` / `output_ports=[...]` so the public surface does not drift with internal renames.

`Pipeline.visualize(...)` and `IR.visualize(...)` keep wrapped-pipeline context: a nested `build_pipeline_flow(...)` stage renders as a grouped box around its lowered inner flows, with the pipeline name and surfaced port bindings. Render the tutorial graph with `retriever run graph-composable`.

For applied composition, see the [GoldenRetriever Hub quickstart](https://golden.retriever.build/examples/golden-hub-proof/) and the GoldenRetriever examples.
