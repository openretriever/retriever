# tutorial

This directory is the runnable source tree for Retriever tutorials.

If you are learning Retriever, start with `docs/tutorials/index.md`.
This README is a source map, not the main learning front door.

## Structured Entrance / Namespace Map

`import retriever` exposes 25 core authoring primitives at the top level and lazy namespace access to every package layer:

- **25 core primitives (`from retriever import ...`)**:
  - Flow & timing: `Flow`, `TemporalFlow`, `Rate`, `Clock`, `Trigger`, `Hybrid`, `Tick`
  - Sync & history adapters: `Latest`, `Prev`, `Hold`, `Window`, `Events`
  - Streams & behaviors: `Stream`, `Behavior`, `EventStream`, `stream`, `behavior`, `event_stream`
  - Pipeline & schema: `Pipeline`, `PipelineBuilder`, `io`, `compose`, `select`, `RecordConfig`, `VizConfig`
- **Lazy package namespaces (`retriever.<namespace>`)**:
  - `flow` (authoring, `Pipeline`, `retriever.flow.pipeline.*` helpers)
  - `rt` (runtime and backend execution)
  - `sim` (closed-loop simulator workflows)
  - `storage` (tabular/tensor dataset storage)
  - `recording` (MCAP, Rerun, and recorded-run artifacts)
  - `registry` (`register_*`, `get_*`, `list_*`, `find_*`, `build_*`)
  - `types` (shared payload and contract definitions)
  - `config` (process-wide defaults: `init`, `set_global_config`)
  - `hub` (module/package hub helpers)
- **Optional extras (`pip install "retriever-core[extra]"`)**: `demo`, `recording`, `arrow`, `dora`, `vision`, `jax`, `otel`, `web`, `mcp`, `docs`, `dev`.

## Recommended Short Path

Run these first:

- `a_flow_fundamentals/01_basic_flow.py`
- `a_flow_fundamentals/03_adapter_connection.py`
- `b_ir_and_execution/04_rt_execution.py`
- `c_debug_and_replay/01_debug_stepper.py`
- `c_debug_and_replay/04_record_replay_perception.py`
- `g_operations_interfaces/06_composable_pipelines.py`

## Track Map

- `a_flow_fundamentals/`: authoring, clocks, adapters, ergonomics
- `b_ir_and_execution/`: IR inspection, execution graphs, backends
- `c_debug_and_replay/`: stepper, traces, `.rrd` / `.mcap`, replay
- `d_closed_loop_state_feedback/`: stateful flows, feedback, authority, replanning
- `e_resource_and_sync/`: synchronization, fan-in/fan-out, event joins
- `f_policy_backends/`: backend swapping behind one graph contract
- `g_operations_interfaces/`: registries, composition, typed boundaries
- `h_release_readiness/`: manifests, evidence, dataset export contracts
- [`i_stream_programs/`](i_stream_programs/README.md): stream values, live stepping, replay, Torch batches, and rules over time

## Notes

- Track numbering is local to each folder.
- Keep non-hardware and mock-safe paths first when teaching new users.
- Expected outputs live under `expected_outputs/`.
