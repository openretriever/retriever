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
from retriever.flow.pipeline import (
    clear_default_pipeline,
    connect,
    default_pipeline,
    reset,
    reset_default_pipeline,
    run,
    step,
)
```

This is a notebook/REPL convenience layer, not the primary shared-example surface.
Use it when you want a temporary thread-local graph without naming a `Pipeline`.

- `connect(src, dst, map=None, sync=None)`: connects two `TemporalFlow`s in the active `with Pipeline():` block, or on the thread-local default pipeline when no block is active
- `default_pipeline()`: returns the current thread-local pipeline, creating one lazily if needed
- `clear_default_pipeline()`: drops the current thread-local handle
- `reset_default_pipeline()`: eagerly creates a fresh empty default pipeline
- `run(...)`: runs the thread-local default pipeline
- `step(dt=0.1)`: manually steps the default pipeline in-process
- `reset()`: resets the default pipeline state

Only `connect` uses an active `with Pipeline():` block. `run`, `step` and `reset` always act on the thread-local default pipeline, even inside such a block; call `pipe.run(...)`, `pipe.step(...)` or `pipe.reset_stepper()` on a named pipeline instead.

For scripts and shared examples, prefer explicit `Pipeline(...)` plus `pipe.run(...)`,
`pipe.step(...)`, and `pipe.reset_stepper()`.

If you need a clean slate before wiring new notebook cells, prefer `reset_default_pipeline()`.
If you only want to drop the current thread-local handle and let Retriever recreate it later, use `clear_default_pipeline()`.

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

- `Pipeline.step(*, now=None, dt=None, honor_rates=False, record=None) -> StepResult` runs one in-process step. By default a manual step runs every periodic flow once per call, whatever its rate. With `honor_rates=True`, a manual step that crosses one or more ticks of a periodic flow runs that flow once at the supplied time. Use `run_logical()` to execute every tick. `record` starts recording until `close_stepper()`.
  Registering, replacing, removing, or renaming a flow while recording raises `ValueError`.
- `Pipeline.run_logical(until, *, start=0.0, stop=None, record=None) -> list[StepResult]` runs on the combined Rate clock in `[start, until)`. It returns all results through the first tick for which `stop(result)` is true, inclusive.
- `Pipeline.record(arg1, arg2=None, *, steps, dt=None, sleep_s=0.0, name="stream", visualize=False)` records manual steps. Pass a session path or a `RecordConfig` as `arg1`. For a legacy pickle stream, pass a handle followed by the output path.
- `RecordConfig(path, mirrors=(), visualize=False, format=None, auto_open=False, mcap_lossless=False)` infers the primary format from its suffix when `format=None`. A `.recorded-run` destination can be a new path or an existing empty directory. Recorded runs store tick-aligned simulator and controller rows.
  A recording supports at most one `.rrd` destination across the primary and mirrors.
  An existing MCAP or RRD destination is replaced when its writer opens. It stays
  replaced if startup or a later step fails. Failed startup removes the new
  recording destinations it claimed.
- `detect_recording_format(path)` from `retriever.recording` recognizes `.mcap`, `.rrd`, and `.recorded-run` suffixes regardless of whether the target exists.
- `PipelineStepper.step(*, now=None, dt=None, honor_rates=False) -> StepResult` exposes the same clock scheduling in the underlying in-process stepper.
- `Pipeline.reset_stepper()` / `Pipeline.close_stepper()` reset or close the interactive stepper. `Pipeline.replay(...)` replays a recorded stream.
- `pipe.run(backend="in-process", record="file.mcap")` runs for a wall-clock duration and persists the recording.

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
- `EventStream.fold(initial, fn)` calls `fn(acc, value)`. `EventStream.fold_timed(initial, fn)` calls `fn(acc, t, value)`, where `t` is the event timestamp. Both produce an incremental `Behavior` and process equal timestamps in logged order. Decreasing event timestamps raise `ValueError`.
- **Breaking behavior:** `Behavior` `==`/`!=`/`<`/`<=`/`>`/`>=` build stream expressions rather than `bool`; `Behavior` hashes by object identity; `bool(b)` and `iter(b)` raise `TypeError` on `Behavior`, and `bool(ev)` raises `TypeError` on a lazy `EventStream` (use `ev.events()`).

Guide: `docs/guide_streams.md`.

### `always(expr: Behavior) -> Behavior`

Conjunction of all scheduled observations so far (missing before the first).

A false observation latches failure. A missing observation leaves the
verdict unknown until a failure proves it false.
`within=d` limits it to the last `d` seconds.

```python
from retriever import Behavior
from retriever.temporal import always

times = [0, 1, 2, 3]
positive = Behavior.sampled(times, [1.0, float("nan"), 0.0, 1.0]) > 0
verdict = always(positive)
assert [verdict.at(t) for t in [-1, *times]] == [None, True, None, False, False]
```

### `sequence(*stages: Behavior) -> Behavior`

Latch completion of ordered stages, at most one stage per sample.

Stages are level predicates on the same schedule. Missing observations
never advance a stage; a completed stage remains complete.

```python
from retriever import Behavior
from retriever.temporal import sequence

times = [0, 1, 2, 3]
ready = Behavior.sampled(times, [True, False, False, False])
done = Behavior.sampled(times, [True, None, True, False])
complete = sequence(ready, done)
assert [complete.at(t) for t in times] == [False, False, True, True]
```

---

## 8) Per-step stream evaluation (`retriever.rt.step`)

Import path:

```py
from retriever.flow import StepFlow, StepInput, StepOutput
from retriever.rt.step import (
    BatchState,
    FirstTicks,
    Masked,
    StepCompileError,
    StepInputError,
    StepInputTypeError,
    StepParity,
    StepProgram,
    StepState,
    step_parity,
    step_program,
)
```

- `step_program(outputs, inputs=None, *, schedule="own", backend="numpy", device=None, record_first=False, refusal_observers=(), strict_inputs=False) -> StepProgram`: compiles a `Stream` expression graph into a pure causal state machine (`init()`, `step(state, t, columns, fires=None)`, `replay(times, state=None)`, `read_inputs(t)`). `device=` requires `backend="torch"`; otherwise the default uses NumPy.
- `StepProgram.step_batch(state, t, columns, *, row_ids) -> tuple[BatchState, Any]`: advances a NumPy or Torch program compiled with `schedule="tick"`. Pass `state=None` on the first tick and the returned `BatchState` on subsequent ticks. Each input and output has a leading row axis. Pass a sequence of integer or string IDs or a one-dimensional integer NumPy array. Torch also accepts a one-dimensional integer tensor. Duplicate IDs raise `ValueError`. State follows the ID across moves or resizes. To refill a slot, pass a new ID and its input values in the same call. The new ID starts fresh. An ID absent for even one tick loses its state.
- `StepProgram.refuse(state, t, columns) -> StepState` advances observation state without advancing admitted time. A refusal observer covers all memory its declared Behavior reads. A refused row updates that memory exactly as an ordinary step with the refused columns missing. Memory outside that closure is unchanged. Reducers receive the existing accumulator and must return their result without mutating it. A same-time retry uses the refused row's committed state, with pre-refusal state for any memory that read a strict-invalid column. Value operands determine per-time caching. Memory that depends only on time or the event log updates once per time, and a same-time retry reuses its cached output. Declared schedules count toward observer eligibility and the refusal closure. For example, `.on(start.rising())` can supply the input-backed rising-edge memory that makes an observer eligible. Declare `refusal_observers` with `schedule="tick"`. A call with no observers raises `ValueError`.
- `StepProgram.schedule_mode` is the read-only schedule selected at compile time.
- `StepInputError(missing, t)` lists the absent column names in `missing`. Catch it as `KeyError` or `ValueError`.
- `StepInputTypeError(invalid, t)` reports invalid columns from `step()` or `step_batch()` with `strict_inputs=True`. Catch it as `TypeError`. Its `invalid` dict maps each invalid column name to one reason. Missing required names raise `StepInputError` first.
- `BatchState(step, row_ids)` stores batch step state in the producing tick's row-ID order.
- `StepCompileError` (subclass of `TypeError`): raised when a node cannot be compiled (for example an opaque node not in `inputs=`, missing schedule on a memory node, non-constant `default` fill, `frozen_after` depending on `Behavior.time()`, or an expression-graph cycle).
- `StepFlow`: `Flow[StepInput, StepOutput]` wrapper over a `StepProgram` (`reset()` / `step()`). It raises if an own schedule with finite memory ticks is exhausted.
- `Masked(data, known)`: explicit mask for `step()` or `step_batch()`. The batch API returns each output as `Masked`, with NumPy arrays or Torch tensors on the selected device. Torch also uses `Masked` for single-step outputs and raises on unsupported expressions.
- `step_parity(..., equal=..., backend="numpy", device=None) -> StepParity` compares a compiled program with eager samples once per distinct tick. Decreasing or nonfinite ticks are refused. Invalid compiler options raise `ValueError`. With `backend="torch"`, the equality callback receives a `Masked` tensor pair as the compiled sample.
- `StepParity(status, ticks, compared, mismatches, first_mismatch, reason, refused)` reports completed ticks and output comparisons, mismatch counts by output name, and the first `(t, actual, expected)` for each mismatching output. `status` is `"match"`, `"mismatch"`, or `"incomplete"`. An incomplete result includes a reason. `refused` is `"compile"`, `"step"`, or `"ticks"` for a refusal and `None` otherwise.

With `strict_inputs=True`, each tick checks leaves whose dtype is a known boolean, integer, or floating dtype. Boolean leaves accept boolean values, integer leaves accept signed or unsigned integers, and floating leaves accept finite real integers and floats. Strict mode admits a value only if it is exactly representable in the input's declared dtype. The sample shape must match exactly, with one leading row axis in a batch. Pass `None` for a missing input. In a single step, `Masked(x, known=False)` marks the sample as missing. For numeric and boolean leaves, lists and tuples can nest only up to the leaf rank, and plain array payloads can have any shape. In a batch, a masked column still needs its row axis. On numeric and boolean leaves, the runtime checks only known elements in `Masked` and NumPy masked arrays. It preserves the shape and mask and fills unknown elements with zero of the declared dtype before evaluation. Pass one masked array or `Masked` for the whole column when it contains missing elements. A known NaN or infinity is invalid for a floating leaf. Numeric and boolean leaves reject structured inputs and field masks. Leaves with unknown dtype use default admission. Examples include an empty list or event stream with no `dtype=` and an empty array series with an incompatible initial value. Their shape is not checked either, even with `shape=`. Pass a supported `dtype=` to enable checking. Other leaf dtypes also accept this single-step missing placeholder and use the default rules for other values. For example, a NumPy string leaf yields `None` for `Masked(x, known=False)`. A rejected tick leaves the state available for retry or for `refuse()`. Under `strict_inputs`, `refuse()` records a column that fails the strict check as missing instead of raising.

Strict input checks use the dtype and shape of the discovered source leaf or the stream passed in `inputs=`.
With automatic discovery, let `h` be a source leaf.

```python
behavior(h, dtype=bool)         # Checks the leaf against bool
behavior(h.on([]), dtype=bool)  # Input checks ignore the view declaration
```

Strict mode checks input values; values returned by callbacks such as apply() are not checked.
For numeric and boolean leaves, strict mode accepts exact built-in `bool`, `int`, `float`, `list`, `tuple`, and `range` values, NumPy scalars, NumPy arrays and masked arrays, supported buffers, exact `Masked` wrappers, and tensors on the Torch backend. Supported buffers include `bytes`, `bytearray`, `memoryview`, `array.array`, and `ctypes` values that expose a supported buffer.

Torch `getitem` requires a result shape fixed at compile time. Keys can use constant integers, slices, `Ellipsis`, `None`, tuples of these indices, and constant integer index arrays. Boolean masks, Behavior-valued keys and other keys with data-dependent result shapes raise `StepCompileError` with the node key. The NumPy backend supports these forms. Both indexing and `norm(axis)` address the axes within each row's sample.

Torch `default(fill)` requires the NumPy-promoted dtype to represent every value of the sample dtype exactly. A floating-point fill can promote int32 to float64 exactly. For int64 or uint64 samples, use a fill of the sample's dtype or the NumPy backend. A lossy promotion raises `StepCompileError` with the node key at compile time, or at the first tick that supplies a previously unknown sample dtype.

Torch `prev(initial=None)` yields an unknown value until the first sample. A non-None initializer must match the sample shape exactly and have a dtype that safely casts to the sample dtype. Use scalar initializers for scalar samples. Invalid initializers raise `StepCompileError`. In a batch, each new or returning row starts from its initializer.

In Torch, `captured_at` stores one dtype and shape per slot. Later row captures cast to that dtype. With `skip_missing=True`, a column passed as `None` leaves the slot unset. Keep the dtype and shape consistent across wholly masked tensor ticks.

The NumPy backend can run custom binary callbacks through `fold`. Torch lowers `fold` with `operator.add`, `max`, `min`, `numpy.add`, `numpy.maximum`, and `numpy.minimum`. `fold_timed` supports direct sampling with `.at(t)`. Unsupported fold nodes raise `StepCompileError` with the node key.

Torch masks division by zero element by element. NumPy `step()` raises `ZeroDivisionError` for scalar pairs. A weak Python integer constant outside an integer array operand's dtype range raises `OverflowError`. Runtime tensor integer arithmetic wraps on overflow. For finite, well-scaled complex arithmetic on CPU and CUDA and integer scalar division on CUDA, compare against NumPy with a relative tolerance of four machine epsilons at the result precision.

### First-tick records for live batches

- `record_first=True` records each row-scalar node with sample shape `()`. A collection of output names or node keys records the selected nodes and their subtrees. An explicitly selected boolean array raises `StepCompileError`. Use `.all()` or `.any()` to reduce its sample axes. Recording requires `schedule="tick"`. The default adds zero state slots or device kernels.
- `StepProgram.first_ticks(state) -> dict[str, FirstTicks]` reads records as NumPy arrays or device tensors of shape `[B]`, in the producing call's `state.row_ids` order. `first_false` and `first_unknown` contain the step time `t` as float64, with NaN for “never.” `first_false` is `None` for a non-boolean node. `known_now` is False for a row whose node was unknown at the producing tick. Treat the arrays as immutable. A plain `StepState` raises `TypeError`.
- `FirstTicks(first_false, first_unknown, known_now)` stores the corresponding arrays or tensors for one recorded node.
- `StepProgram.node_keys() -> dict[str, tuple[str, ...]]` maps each recorded node's canonical key to every other route to that node, in declared output order. A sole route gives an empty tuple. For example, `goal/and.1/not.0/held_for.0` follows dependency 1 of `and`, then dependency 0 of `not`, then dependency 0 of `held_for`. Order includes operand, stream, and schedule dependencies. A shared node uses its first route unless it is a named output, which uses the bare output name. Output names cannot contain `/` or `.` with recording enabled.

Keys are stable for a fixed outputs mapping. Edits outside a node's subtree preserve its key when its route is unchanged. Inserting a sibling before a node shifts the positional segment. Make a check its own output to label it with a stable bare key.

---

## 9) Columnar storage (`retriever.storage`)

Import path:

```py
from retriever.storage import (
    ARROW_INSTALL_HINT,
    ArrowTrace,
    BACKENDS,
    BACKEND_ENV,
    Column,
    ColumnMeta,
    EventTable,
    RecordReceipt,
    RowRecorder,
    Storage,
    column_to_numpy,
    numpy_to_column,
    open_arrow_trace,
    recorded_run_metadata,
    resolve_backend,
    sources,
)
```

- `Storage`: immutable columns sharing one sorted time axis (`Storage.open`, `from_numpy`, `from_pylists`, `from_arrow`, `save`, `share`, zero-copy views `select`, `rows`, `between`, plus `.behavior(name)` and `.events(name)`).
- `Storage.from_records(records, *, time="time_s", sep=".", metadata=None, backend=None) -> Storage` reads parsed row mappings with string keys and a nonmissing timestamp. It flattens nested mappings and keeps columns in first-seen order. Missing keys become masked values.
- `RowRecorder(dir, *, time="time_s", keep_last_s=None, compression="zstd", metadata=None)` buffers rows for a new path or empty directory. `keep_last_s` bounds the retained time window. `compression=None` writes uncompressed Arrow IPC. `metadata` adds string metadata to the row table. A process crash before close loses buffered data.
- `RowRecorder.append(row)` buffers a row with a finite, nondecreasing time. The row must be a `Mapping`.
- `RowRecorder.event(item)` attaches a payload to the most recent row.
- `RowRecorder.close() -> RecordReceipt` saves `rows.arrow` and an `events.arrow` sidecar when events are present. Event columns are `row` (zero-based index of the retained row), `time`, and `item`. A key that is not a string is stored as its `repr` text, and a column name that another key path already has gets a trailing `_`. A column with no common Arrow type is stored as JSON text, and each part of a value that JSON cannot hold is stored as its `repr` text (its type name when `repr` fails). `repr` can shorten a large value. JSON object keys are text, so the keys `1` and `"1"` of one dict read back as one key. A `RuntimeWarning` names these columns after the recording is saved. The warning also names each column that rounds an int because the column also holds floats, and each empty mapping, which adds no column and reads back as missing. Text above 2 GB in one column is saved in several record batches. `Storage.open` cannot join them, but `pyarrow.ipc.open_file` reads them.
- `RecordReceipt(path, rows, events)` reports the recording directory and persisted row and event counts.
- `Column` / `ColumnMeta`: per-column view supporting sample-axis indexing (`col[..., :3]`), `.numpy()`, `.arrow()`, `.tolist()`, `.row_mask()`, `__dlpack__`, `.behavior()`, and `.events()`.
- `EventTable`: lazy columnar `EventStream` backing `Storage.events(name)` with zero-copy `.between(t0, t1)`.
- `numpy_to_column(values, *, rows_null=None, encoding=None)` infers native Arrow `list<string>` for one-dimensional object arrays of string-list rows when at least one item is a string. Pass `encoding="string_list"` when all lists are empty or contain only null items, or when all rows are null. Empty lists, null rows, and null items retain their meaning through re-encoding.
- `open_arrow_trace(path, /, *, mmap=True, columns=None) -> ArrowTrace` opens a recording directory or `rows.arrow`. The result holds `rows: Storage` and `events: Storage | None`. `columns` selects row columns. When present, the event table keeps its full file order and its row indices refer to the original rows.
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
    SimAdapter,
    SimEffects,
    SimFlow,
    SimSample,
    SimSource,
    Sparse,
    UnknownName,
    ang,
    elapsed,
    frozen_after_reset,
    lin,
    pos,
    previous_sample,
    quat,
    rate_ticks,
    reference,
    sources,
)
from retriever.sim.events import (
    ABSENT,
    AGREE,
    DIFFER,
    MISSING_DERIVED,
    MISSING_REFERENCE,
    KindSummary,
    Pair,
    Rule,
    align,
    pair_events,
    payload_diff,
    summarize,
)
```

- `Binding(times, series, on="rows", *, frame_rows=None, unavailable=(), event_order=None, reset_time=None, sep="/", default_clock="rows", tick_rate=None, keyless=())`: binds simulator series or `Storage` columns (`Binding.from_series`, `Binding.from_storage`) to named `Behavior` and `EventLog` leaves (`device`, `object`, `body`, `group`, `joint`, `contact`, `observer`, `value`), with `clock(*, period, ...)`, `events(*, devices=None, kinds=None, optional=False)`, `has_device`, `add_clock`, `ticks`, `reference(*, after, ...)`, `previous_sample`, `frozen_after_reset`, `at_reset`, `scheduled`, and `reads_frames`.
- `Binding.from_storage(...)` accepts `paths=` to map selected column names to binding paths, `extra_series=` to add series alongside the selected columns, and `sep=` to set the path separator (default `"."`).
- `Group`: accessor view returned by `binding.device(...)` and `binding.body(...)`, among other `Binding` methods, exposing `.keys`, `[key]` / `.key`, `items(key, names, field=None, default=None)`, and time-sorted `events(kind, optional=False) -> EventLog`.
- `EventLog`: `TimedBuffer` subclass carrying `.source`. Its merged log item type is `LogEvent` (distinct from the sync adapter `retriever.Events`).
- `Sparse(rows, values)` / `Constant(value)` / `UnknownName` / `InputNotAvailable` / `reads_sparse` (`retriever.sim.binding`).
- `pos`, `quat`, `lin`, `ang`: slice pose 7-vectors `(px, py, pz, qx, qy, qz, qw)` and velocity 6-vectors `(vx, vy, vz, wx, wy, wz)`.
- `retriever.sim.clock`: `Reference(value, ready)`, `rate_ticks(times, *, period, tol=None, after=None, on=None)`, `elapsed(ticks, origin=0.0, *, hz=None)`, `reference(value, ticks, *, after, origin=0.0, eps=0.0, hz=None)`, `previous_sample(value, ticks)`, `frozen_after_reset(value, seconds, *, origin=0.0, ticks=None, kept=None, hz=None)`.
- `window_start(like, *, period=None, ticks=None, origin=0.0) -> Behavior[bool]` from `retriever.sim.clock` marks the first sample on `like` in each right-closed window. Supply exactly one of `period` or `ticks`.
- `SimSample(epoch, tick, time, values)` is a committed simulator snapshot.
- `SimEffects(epoch, observed_tick, observed_time, apply_tick, writes)` carries ordered effects targeting a tick in the observation's epoch.
- `SimSource.sample() -> SimSample` returns a snapshot without advancing.
- `SimAdapter.advance()` advances one adapter interval. An adapter implements `SimSource` and may run multiple physics substeps in one interval.
- `SimAdapter.apply(effects)` applies effects before the next interval.
- `SimFlow(adapter, act=None, *, optional=())` samples on the first tick and then applies effects, advances, and samples. `act(previous_sample, command)` receives the held command or `None`. Interval checks use logical time.
- `SimFlow.check_inputs(*programs)` checks the first sample for the programs' required input paths. Absent optional paths are filled with `None`.
- `SimFlow.reset()` clears the flow's clock state. Reset the simulator separately.
- `SimFlow.step(cmd) -> StepInput` returns the current sample time and columns.
- `retriever.sim.events`: `Rule`, `Pair`, `KindSummary`, `align`, `pair_events`, `summarize`, `payload_diff`, the missing-field marker `ABSENT`, and pair statuses `AGREE`, `DIFFER`, `MISSING_DERIVED`, and `MISSING_REFERENCE`.

Guide: `docs/guide_sim.md`.

---

## 11) Stream evaluation (`retriever.flow.evaluation`)

- `evaluate(outputs, times, /)` yields `(time, samples)` pairs in the supplied time order. Each sample dictionary maps output names to values from `Behavior.at(time)`.
- `graph(outputs, /) -> StreamGraph` reads recorded dependencies without sampling.
- `StreamGraph(roots, nodes, edges)` holds the output-to-node-ID map, node tuple, and dependency tuple.
- `StreamNode(id, op, dtype, shape, source, opaque, kind, params={})` describes the operation and category. `opaque` flags partially known dependencies. `params` is a read-only mapping of non-edge parameters whose values are shared with the expression.
- `StreamEdge(operand_id, consumer_id, slot, role)` identifies a dependency by operand index or parameter name in `slot`. Operand roles are `value`, `operand`, `lo`, `hi`, `reset`, `fill`, `gate`, `control`, `true`, `false`, `mask`, `index`, and `key`. Stream-valued parameters use their names as roles. An explicit stream schedule uses `"schedule"` as both its slot and role.

Use [step_parity()](#8-per-step-stream-evaluation-retrieverrtstep) from `retriever.rt.step` to compare compiled results with eager samples.

```py
from operator import eq

from retriever import Behavior
from retriever.flow.evaluation import evaluate, graph
from retriever.rt.step import step_parity

times = [0.0, 1.0]
values = Behavior.sampled(times, [2, 4])
outputs = {"doubled": values * 2}

for time, samples in evaluate(outputs, times):
    print(f"{time:.1f} {samples['doubled']}")

dependencies = graph(outputs)
assert any(edge.consumer_id == dependencies.roots["doubled"] for edge in dependencies.edges)

result = step_parity(outputs, times, equal=eq)
print(result.status, result.compared)
```

```text
0.0 4
1.0 8
match 2
```

---

## 12) Three-valued truth and rules over time (`retriever.types`, `retriever.temporal`, `retriever.verify`)

- `retriever.types.TriBool`: `TRUE`, `FALSE` or `UNKNOWN`, with `&`, `|`, `~`, `>>`, `from_pair`, `to_pair`, `from_optional` and `to_optional`. `bool(UNKNOWN)` raises `TypeError`.
- `retriever.temporal`, live and in a batch: `always`, `eventually`, `once_within`, `implies`, `since`, `sustained_until`, `held_for`, `sequence`, `in_order`.
- `retriever.temporal`, for finished recordings: `until`, `first`, `first_before`, `input_signal`, `evaluate_batch`, `prepare_clock`, `TemporalBatchResult`, `TruthArray`. Array libraries: `retriever.temporal.backends`.
- `retriever.verify`: `Checks`, `CheckSuite`, `CheckReport`, `Violation`, `StageAutomaton`, `Transition`, `compile_spec_table`, `packs`, `adapters`.

```py
import retriever.verify as rv

checks = rv.Checks("bounds")
checks.require("ok", checks.signal("x").between(0.0, 2.0))
report = checks.suite().evaluate({"x": [[1.0, 1.5], [1.0, 3.0]]}, [0.0, 0.5])
assert report.lane_verdicts == (True, False)
```

Guides: `docs/guide_rules.md`, `docs/guide_verify.md` and `docs/design_temporal_verify.md`.
