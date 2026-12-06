---
title: "Runtime/Core API (Refactored)"
---

# Runtime/Core API (Refactored)

<!--
NOTE: This file was historically a large “complete API reference” for an older codebase.
The refactored runtime has a smaller public surface, so this page is now a curated map
of the current runtime/core API.
-->

This page lists the **current runtime/core** API entry points and where they live.

Canonical workflow:

`Pipeline / TemporalFlow → Pipeline.validate() → IR → (optional) Pipeline.build_execution() → execute_ir()`



---

## 1) Public authoring surface (`retriever.flow`)

Import path:

```py
from retriever.flow import (
    Flow, Pipeline, PipelineBuilder, TemporalFlow,
    io,
    Rate, Tick, Trigger, Hybrid,
    Latest, Hold, Window, Events,
    EdgeConfig,
    handle_service, call_service,
)
```

Key concepts:
- `Flow[I, O]`: user-defined node logic (`step/reset/finalize`, with `run` and `init` as compatibility aliases)
- `@io` classes: typed ports (each field is a port; use `@io` directly, not with `@dataclass`)
- `flow @ clock`: produces a `TemporalFlow` (node instance with execution config)
- `Pipeline`: explicit graph builder (recommended)
- `PipelineBuilder`: lower-level validation builder
- adapters (`Latest/Hold/Window/Events`): sampling policy for per-port buffers
- clocks (`Rate/Tick/Trigger/Hybrid`): scheduling + field sampling

Guide: `docs/guide_flow.md`.

---

## 2) Default-pipeline convenience API (Optional)

Import path:
```python
import retriever  # Global namespace
```

This is a notebook/REPL convenience layer, not the primary shared-example surface.
Use it when you want a temporary thread-local graph without naming a `Pipeline`.

- `retriever.connect(src, dst, map=None, sync=None)`: connects two `TemporalFlow`s on the thread-local default pipeline
- `retriever.default_pipeline()`: returns the current thread-local pipeline, creating one lazily if needed
- `retriever.clear_default_pipeline()`: drops the current thread-local handle
- `retriever.reset_default_pipeline()`: eagerly creates a fresh empty default pipeline
- `retriever.run(...)`: runs the thread-local default pipeline
- `retriever.step(dt=0.1)`: manually steps the default pipeline in-process
- `retriever.reset()`: resets the default pipeline state

For scripts and shared examples, prefer explicit `Pipeline(...)` plus `pipe.run(...)`,
`pipe.step(...)`, and `pipe.reset_stepper()`.

If you need a clean slate before wiring new notebook cells, prefer `retriever.reset_default_pipeline()`.
If you only want to drop the current thread-local handle and let Retriever recreate it later, use `retriever.clear_default_pipeline()`.

---

## 3) IR boundary (`retriever.ir`)

Import path:

```py
from retriever.ir import IR, ExecutionGraph
```

- `Pipeline.validate() -> IR`: converts an authored graph into backend-agnostic IR.
- `Pipeline.build_execution() -> ExecutionGraph`: creates a physical execution plan (partitioning + placement hints).

Guide: `docs/guide_execution.md`.

---

## 4) Runtime execution (`retriever.rt`)

Import path:

```py
from retriever.rt import execute_ir
```

- `execute_ir(ir_or_graph, backend=..., duration=..., blocking=...)`: runs an `IR` or an `ExecutionGraph` on a backend.

Backends:
- `multiprocessing`: (default)
- `dora`: High-performance, zero-copy (Rust)
- `in-process`: Debugging/recording (deterministic)

Architecture: `docs/architecture.md`.

---

## 5) Debugging / stepping (Pipeline surface)

Preferred entry points:

- `Pipeline.step(now=..., dt=...)` — one in-process debug step
- `Pipeline.reset_stepper()` / `Pipeline.close_stepper()`
- explicit stepper recording: `Pipeline.record(...)` / `Pipeline.replay(...)`
- `pipe.run(backend="in-process", record="file.mcap")` remains available when
  you want a wall-clock-bounded in-process run that also persists artifacts

Implementation lives in:
- `retriever/rt/stepper.py`

Guide: `docs/guides/debugging.md`.

---

## 6) Pipelines registry + plugins (`retriever.registry.pipeline`)

Import path:

```py
from retriever.registry.pipeline import (
    register_pipeline,
    list_pipelines,
    build_ir,
)
```

This enables external packages to register pipelines via entry points:
- group: `retriever.plugins`

Use `build_ir(...)` as the explicit execution-adjacent registry surface.
`run_pipeline(...)` still exists for compatibility, but it is not the primary
surface taught in these docs.

See: `docs/architecture.md` (“Registry + plugins”).

---

## 7) Streams as values (`retriever`, `retriever.rt`, `retriever.flow.types`)

Import paths:

```py
from retriever import Behavior, EventStream, Stream, behavior, event_stream, stream
from retriever.rt import Behavior, EventStream, Stream
from retriever.flow.types import StreamExpr, TimedBuffer
```

- `stream(value, *, times=None, initial=None, kind="auto", dtype=None, shape=None)`, `behavior(...)`, and `event_stream(...)`: constructors for `Behavior` and `EventStream` with static `dtype` / `shape` metadata.
- `Behavior` supports pointwise arithmetic/comparison/three-valued boolean operators, indexing/masking, reductions (`all`, `any`, `sum`, `max`, `min`, `mean`, `norm`), `between`, `clip`, `maximum`, `minimum`, `stack`, `single`, `is_set`, `is_missing`, `default`, sampling schedules (`.on(...)`), `scan`, memory folds (`prev`, `frozen_after`, `captured_at`, `last_when`, `running_max`, `running_min`, `latch`, `accumulated_when`, `held_time`, `held_for`, `rising`), and `apply` (which records a `StreamExpr` and treats `NaN` as missing; `Behavior.map` passes raw values including `NaN` and returns an opaque node).
- **Breaking behavior:** `Behavior` `==`/`!=`/`<`/`<=`/`>`/`>=` build stream expressions rather than `bool`; `Behavior` hashes by object identity; `bool(b)` and `iter(b)` raise `TypeError` on `Behavior`, and `bool(ev)` raises `TypeError` on a lazy `EventStream` (use `ev.events()`).

Guide: `docs/guide_streams.md`.

---

## 8) Per-step stream evaluation (`retriever.flow.step_program`)

Import path:

```py
from retriever.flow.step_program import (
    Masked,
    StepCompileError,
    StepFlow,
    StepInput,
    StepOutput,
    StepProgram,
    StepState,
    step_program,
)
```

- `step_program(outputs, inputs=None, *, schedule="own") -> StepProgram`: compiles a `Stream` expression graph into a pure causal state machine (`init()`, `step(state, t, columns, fires=None)`, `replay(times, state=None)`, `read_inputs(t)`).
- `StepCompileError` (subclass of `TypeError`): raised when a node cannot be compiled (for example an opaque node not in `inputs=`, missing schedule on a memory node, non-constant `default` fill, `frozen_after` depending on `Behavior.time()`, or an expression-graph cycle).
- `StepFlow`: `Flow[StepInput, StepOutput]` wrapper over a `StepProgram` (`reset()` / `step()`).
- `Masked(data, known)`: explicit masked value passed into `StepProgram.step(...)`.

---

## 9) Columnar storage (`retriever.storage`)

Import path:

```py
from retriever.storage import (
    ARROW_INSTALL_HINT,
    BACKENDS,
    BACKEND_ENV,
    Column,
    ColumnMeta,
    EventTable,
    Storage,
    column_to_numpy,
    numpy_to_column,
    recorded_run_metadata,
    resolve_backend,
    sources,
)
```

- `Storage`: immutable columns sharing one sorted time axis (`Storage.open`, `from_numpy`, `from_pylists`, `from_arrow`, `save`, `share`, zero-copy views `select`, `rows`, `between`, plus `.behavior(name)` and `.events(name)`).
- `Column` / `ColumnMeta`: per-column view supporting sample-axis indexing (`col[..., :3]`), `.numpy()`, `.arrow()`, `.tolist()`, `.row_mask()`, `__dlpack__`, `.behavior()`, and `.events()`.
- `EventTable`: lazy columnar `EventStream` backing `Storage.events(name)` with zero-copy `.between(t0, t1)`.
- `sources(stream) -> tuple[str, ...]`: walks `StreamExpr` operands and parameter streams to list read source names.
- Backends: `"arrow"` (requires `pip install "retriever-core[arrow]"` for `pyarrow>=18` and `numpy`), `"numpy"`, and `"python"` (no numpy/pyarrow required); selected via `backend=` or `RETRIEVER_STORAGE_BACKEND`.

---

## 10) Simulator stream bindings & helpers (`retriever.sim`)

Requires `numpy` at import time (zero simulator runtime dependencies in `retriever-core`).

Import path:

```py
from retriever.sim import (
    Binding,
    Constant,
    EventLog,
    Group,
    InputNotAvailable,
    LogEvent,
    Reference,
    Sparse,
    UnknownName,
    ang,
    elapsed,
    from_frame,
    frozen_after_reset,
    lin,
    pos,
    previous_sample,
    quat,
    quat_to_matrix,
    rate_ticks,
    reference,
    rotation_angle,
    sources,
    tilt,
    to_frame,
)
from retriever.sim.events import (
    ABSENT,
    AGREE,
    BLOCKED,
    DIFFER,
    FAIL,
    MISSING_DERIVED,
    MISSING_REFERENCE,
    KindSummary,
    Pair,
    Rule,
    align,
    overall,
    pair_events,
    payload_diff,
    summarize,
)
```

- `Binding(times, series, on="rows", *, frame_rows=None, unavailable=(), event_order=None, reset_time=None, sep="/", default_clock="rows", tick_rate=None, keyless=())`: binds simulator series or `Storage` columns (`Binding.from_series`, `Binding.from_storage`) to named `Behavior` and `EventLog` leaves (`device`, `object`, `body`, `group`, `joint`, `contact`, `observer`, `value`), with `clock(*, period, ...)`, `events(*, devices=None, kinds=None, optional=False)`, `has_device`, `add_clock`, `ticks`, `reference(*, after, ...)`, `previous_sample`, `frozen_after_reset`, `at_reset`, `scheduled`, and `reads_frames`.
- `Group`: accessor view returned by `sim.device(...)`, `sim.body(...)`, etc., exposing `.keys`, `[key]` / `.key`, `items(key, names, field=None, default=None)`, and time-sorted `events(kind, optional=False) -> EventLog`.
- `EventLog`: `TimedBuffer` subclass carrying `.source`. Its merged log item type is `LogEvent` (distinct from the sync adapter `retriever.Events`).
- `Sparse(rows, values)` / `Constant(value)` / `UnknownName` / `InputNotAvailable` / `reads_sparse` (`retriever.sim.binding`).
- `pos`, `quat`, `lin`, `ang`: slice pose 7-vectors `(px, py, pz, qx, qy, qz, qw)` and velocity 6-vectors `(vx, vy, vz, wx, wy, wz)`.
- `retriever.sim.clock`: `Reference(value, ready)`, `rate_ticks(times, *, period, tol=None, after=None, on=None)`, `elapsed(ticks, origin=0.0, *, hz=None)`, `reference(value, ticks, *, after, origin=0.0, eps=0.0, hz=None)`, `previous_sample(value, ticks)`, `frozen_after_reset(value, seconds, *, origin=0.0, ticks=None, kept=None, hz=None)`.
- `retriever.sim.pose`: `quat_to_matrix(q)`, `to_frame(points, pose)`, `from_frame(points, pose)`, `rotation_angle(a, b)`, `tilt(q)` (requires `(4,)` scalar-last quaternions, raises `ValueError` otherwise; fills `MaskedArray` with `NaN`; zero/non-finite/masked quaternions yield `NaN`, which becomes `None` in stream comparisons).
- `retriever.sim.events`: `Rule`, `Pair`, `KindSummary`, `align`, `pair_events`, `summarize`, `overall`, `payload_diff`, and status constants (`AGREE`, `DIFFER`, `MISSING_DERIVED`, `MISSING_REFERENCE`, `FAIL`, `BLOCKED`, `ABSENT`).

Guide: `docs/guide_sim.md`.
