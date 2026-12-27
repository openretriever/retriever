# Changelog

Minor releases (0.x.0) may include breaking changes; each release lists them
under "Changed" or "Breaking changes".

## [Unreleased]

### Added

- `TriBool` in `retriever.types`: true, false or unknown.
- `retriever.temporal`: the home of rules over time. `always` and `sequence` also stay in
  `retriever.flow`. New are `eventually`, `implies` (also `p >> q`), `since`, `in_order`,
  `once_within` and `sustained_until`, and for finished recordings `until`, `first` and
  `first_before`. The new rules take flags and raise `TypeError` for a number.
- `retriever.temporal.evaluate_batch`: check rules on recorded traces with NumPy, PyTorch
  or JAX. It calculates in 64-bit floats, so JAX needs `jax_enable_x64`. The times are
  timestamps, or an unchanged result of `prepare_clock()`.
- `retriever.verify`: named checks, ordered stages and trace adapters. A limit of a stage
  or a pack must be one `int` or `float`. An adapter refuses a PyTorch or JAX array in a
  step record.
- Margins on `Behavior`: `margin_above`, `margin_below`, `band_margin`, `window_min`,
  `window_max` and `sustained_for`.
  Except for a window of flags, the result is missing if a reading in it is missing.
- In a batch, a signal holds numbers, or flags if it is declared with `dtype=bool`.
  Flags in a number signal, numbers in a flag signal, and arrays and lists of `int8`,
  `int16` or unsigned integers in a number signal raise `TypeError`. For flags that are
  stored as 0 and 1, declare a number signal `x` and write `x != 0`. A number of another
  type than `bool`, `int`, `float` or a NumPy type of at most 64 bits, such as
  `longdouble`, `bfloat16` or `Fraction`, raises `TypeError` too. So does a PyTorch or
  JAX array inside a list.
- A limit, a constant and the initial value of `prev` in a batch are one `bool`, `int`,
  `float`, `np.bool_`, `np.int64` or `np.float64`. An array, a list or another type
  raises `TypeError`. A live rule can take an array as a limit, but a batch cannot. Pass
  a signal if the limit differs by lane or time. In a batch, `Behavior.sampled` takes
  one number for each time and refuses rows.
- In a batch, the duration and the `eps` of `held_for`, the tolerance of `between` and an
  endpoint of `until` must be one `int` or `float`. A flag, an array, a list and
  `np.int64` raise `TypeError` there. A window, such as `sustained_for`, converts its
  duration and `eps` with `float()`, as a live rule does.
- In a batch, an integer with a size of `2**53` or more raises `ValueError`, except as
  the duration or `eps` of a window. An infinite limit raises it too, and so does a
  duration, a tolerance or a time that is not finite or is nearer to zero than `1e-200`.
  Such an integer or time in a PyTorch or JAX array can give an unknown verdict instead.
- In a batch, an integer result of `2**53` or more, as in `x * x + 1 > x * x`, is unknown,
  because a float may round it. On JAX, a nonzero number nearer to zero than `2.2e-308`
  can be unknown, because JAX replaces it by zero.
- With missing readings, a batch verdict is unknown if a possible reading in place of a
  gap could reverse it, or if the live rule gives another verdict on the same row.
  `is_set()` and `is_missing()` test a signal in a batch, and raise `TypeError` on a
  calculated value.
- In a batch, `active=False` marks the padding of a shorter recording. If a rule contains
  `until`, passing any `active` mask raises `ValueError`, because `until` would look past
  the end of that recording. Omit the mask, and check recordings of each length in their
  own call.
- `Binding.signal` in `retriever.sim`: one recorded series as a `Behavior`.
- `always` takes `within=` and `eps=` for a trailing window.
- A live rule counts each nonzero number as true in `&`, `|`, `~`, `latch`, `held_for`,
  `sequence` and `always`. The batch evaluator raises `TypeError` for a number there.

### Breaking changes

- `Behavior.sampled` and `stream(values, times=...)` raise `ValueError` if `times`
  holds a masked element. They used the hidden number as the sample time before.
- The recorded expression of `always(x)` is one `always` node with the operand `x`.
  It was a tree of `&`, `|`, `~`, `latch` and `is_missing`. The values and the compiled
  steps are the same. Code that reads `expr.op` or `expr.operands` of it must change,
  also if it names a part of the tree in `step_program(..., inputs=...)`. `graph()`
  shows the one node.
- `behavior >> other` is `implies(behavior, other)`. It called `other.__rrshift__`
  before, or raised `TypeError` if `other` has no such method.

### Fixed

- `running_max` and `running_min` compare a scalar 64-bit int with a scalar float by
  exact value. An int that a float cannot hold, such as `2**53 + 1`, stays an int.
  Step programs compare in the same way.

## [0.2.0] — Unreleased

### Added

- `Pipeline.as_flow(input_ports=..., output_ports=...)` exposes a pipeline as
  one typed `Flow` whose ports are `node_id.port` selectors; inner flows keep
  their own clocks. `StepResult.children` holds the inner step result of each
  composite node that ran. Binding one inner input twice raises `ValueError` (#71).

- Add `step_program(..., strict_inputs=True)` to check each tick's sample shapes
  and exact representation for leaves with a known boolean, integer, or
  floating dtype in NumPy and Torch. Leaves with unknown dtype use default
  admission, for example an empty list or event stream with no `dtype=`, or an
  empty array series with an incompatible initial value. Their shape is not
  checked either, even with `shape=`. Pass a supported `dtype=` to enable
  checking. Known floating values must be finite. For these leaves, the runtime
  preserves input masks and fills unknown elements with zero of the declared
  dtype. All leaf dtypes accept the single-step missing placeholder.
  Numeric and boolean leaves accept exact built-in `bool`, `int`, `float`, `list`,
  `tuple`, and `range` types, NumPy scalars, supported NumPy arrays and buffers,
  exact `Masked` wrappers, and tensors on the Torch backend. Subclasses of `int`,
  `float`, `list`, and `tuple` are rejected.
  `StepInputTypeError` reports all invalid columns before a tick advances.

  Strict input checks use the dtype and shape of the discovered source leaf or the stream passed in `inputs=`.
  With automatic discovery, let `h` be a source leaf.

  ```python
  behavior(h, dtype=bool)         # Checks the leaf against bool
  behavior(h.on([]), dtype=bool)  # Input checks ignore the view declaration
  ```

- Arrow storage supports native `list<string>` columns from one-dimensional
  object arrays of list, tuple, or one-dimensional NumPy rows with at least one
  string item. Empty lists, null rows, and null items are supported. Tuple rows
  read back as lists. The Arrow type survives re-encoding when all visible
  rows are empty or null.
- `Storage.from_records()` builds columns from parsed row mappings with
  flattened keys, first-seen column order, and masks for missing values.
- `retriever.sim.clock.window_start(like, *, period=None, ticks=None, origin=0.0)`
  marks the first fast sample in each slow clock window for reductions such as
  a resettable latch.
- Add `SimAdapter` and `SimFlow` for closed simulator loops using existing
  Pipeline clocks and feedback edges. `SimFlow` checks the adapter interval
  during logical steps. `StepProgram.schedule_mode` reports the compiled
  schedule, and `StepFlow` detects exhausted finite memory schedules.
- Record simulator and controller ticks as an Arrow recorded run with
  `RowRecorder` or Pipeline `record=`. `Pipeline.run_logical(..., stop=...)`
  can end the run after a result satisfies the stop condition.
- Add `StepProgram.refuse()` and `step_program(..., refusal_observers=...)` for
  updating observation state. A refusal observer covers all memory its declared
  Behavior reads. A refused row updates that memory exactly as an ordinary step
  with the refused columns missing. Memory outside that closure is unchanged.
  Reducers receive the existing accumulator and must
  return their result without mutating it. One benchmark corpus of 158 traces
  motivated the refusal API. Observers require `schedule="tick"` and batch
  refusal is unsupported. Refusal times must increase strictly, and a
  step can retry at the latest refusal time using the refused row's committed
  state. The retry restores the pre-refusal slot, including its update time,
  for each memory node that read a strict-invalid column. Memory that depends
  only on time or the event log updates once per time. Per-sample accumulators
  that read inputs count the retried row again when they reuse the committed slot.
  `StepInputError` reports
  every missing required key and can be caught as either `KeyError` or
  `ValueError`.
- Ship `py.typed` in the distribution and document `retriever.flow.always()`
  and `retriever.flow.sequence()` with runnable examples.
- **Streams as values (`Stream`, `Behavior`, `EventStream`)** for defining semantic state and rules over time:
  - Top-level exports on `retriever`: `Stream`, `Behavior`, `EventStream`, `stream`, `behavior`, and `event_stream` (`Stream`, `Behavior`, and `EventStream` are also exported on `retriever.rt`, with full classes and `TimedBuffer`/`StreamExpr` in `retriever.flow.types`).
  - Pointwise operators (`+`, `-`, `*`, `/`, unary `-`, `abs`, `<`, `<=`, `>`, `>=`, `==`, `!=`, `.eq()`, `.ne()`, three-valued `&`, `|`, `~`), dynamic masking and indexing (`b[key]`), reductions (`all`, `any`, `sum`, `max`, `min`, `mean`, `norm`), `between`, `clip`, `maximum`, `minimum`, `stack`, `single`, `is_set`, `is_missing`, and `default`.
  - Sampling schedules (`.schedule`, `.on()`), incremental time-aware folds (`EventStream.fold_timed`, `Behavior.scan`), memory methods (`prev`, `frozen_after`, `captured_at`, `last_when`, `running_max`, `running_min`, `latch`, `accumulated_when`, `held_time`, `held_for`, `rising`), `Behavior.apply`, static `dtype`/`shape` metadata (weak scalars matching NumPy 2 / NEP 50), and inspectable expression nodes (`StreamExpr` on `.expr`).
  - `Behavior.select()` records a `select` expression and compiles on the NumPy
    and Torch backends. Torch requires numeric or boolean branches.
- **Per-step stream compilation**: `retriever.rt.step` exports `step_program()`, `StepProgram`, `StepState`, `BatchState`, `FirstTicks`, `Masked`, and `StepCompileError` (a subclass of `TypeError`). The compiler evaluates `Stream` expression graphs causally one step at a time (`step()` and `replay()`), with cycle detection and NumPy host callbacks (`apply`, `scan`). `retriever.flow` provides `StepFlow`, `StepInput`, and `StepOutput`.
- **NumPy or Torch step evaluation**: `step_program(..., backend="torch", device=...)` evaluates supported predicates and timed holds on a tensor device. With NumPy or Torch, `StepProgram.step_batch()` returns a `BatchState` that follows live rows by ID. Pass a one-dimensional sequence of integer or string IDs, or a one-dimensional integer NumPy array or Torch tensor. Duplicate IDs raise `ValueError`. Refilling a row with a new ID starts fresh, and an ID absent for one tick loses its state.
- **Torch row kernels**: added `prev`, `between`, `norm`, fixed-shape `getitem`, and `default`, including live batches for `sequence`. `retriever.rt.step.step_parity` accepts `backend=` and `device=`.
- **First-tick records**: optional `record_first` tracks the first false and unknown step times for each row in a live NumPy or Torch batch. Read them with `StepProgram.first_ticks()` and find their keys and aliases with `StepProgram.node_keys()`.
- **Columnar storage (`retriever.storage`)**: added `Storage`, `Column`, `ColumnMeta`, `EventTable`, `sources()`, `resolve_backend()`, `recorded_run_metadata()`, `column_to_numpy()`, `numpy_to_column()`, and zero-copy slice/column/time views (`select()`, `rows()`, `between()`, `Column[...]`) across `"arrow"` (`pyarrow>=18` via `pip install "retriever-core[arrow]"`), `"numpy"`, and `"python"` backends.
- **Arrow trace loading (`retriever.storage`)** adds `open_arrow_trace()` to read a recording's row and optional event tables as an `ArrowTrace`.
- **Simulator stream bindings and helpers (`retriever.sim`)** for semantic transitions from physics state to stream rules without simulator dependencies in `retriever-core` (imports `numpy`):
  - `Binding` (`Binding.from_series`, `Binding.from_storage`, named accessors `device`/`object`/`body`/`group`/`joint`/`contact`/`observer`/`value`, `Group`, `Sparse`, `Constant`, `EventLog`, `LogEvent`, `UnknownName`, `InputNotAvailable`, `pos`/`quat`/`lin`/`ang`, `reads_frames`/`reads_sparse`). `EventLog` is distinct from `retriever.Events`; `unavailable=` and `Binding.events(*, devices=..., kinds=...)` reject bare strings.
  - `retriever.sim.clock`: `Reference`, `rate_ticks(*, period=...)`, `elapsed(..., *, hz=...)`, `reference(..., *, after=..., hz=...)`, `previous_sample`, `frozen_after_reset(..., *, hz=...)`, and `Binding.clock(*, period=...)` using explicit keyword-only `period=` (seconds) and `hz=` (ticks/s).
  - `retriever.sim.events`: `Rule`, `Pair`, `KindSummary`, `align`, `pair_events`, `summarize`, `payload_diff`, the missing-field marker `ABSENT`, and pair statuses `AGREE`, `DIFFER`, `MISSING_DERIVED`, and `MISSING_REFERENCE`.
  - `Binding.from_storage()` accepts `paths=` to select and rename columns, `extra_series=` to add series, and `sep=` to set the path separator.
- **Stream evaluation (`retriever.flow.evaluation`)** adds `evaluate()` to sample named streams and `graph()` to inspect their dependencies (`StreamGraph`, `StreamNode` with `kind` and read-only `params`, and `StreamEdge` with `role`). `retriever.rt.step` adds `step_parity()` to compare sampled and compiled results (`StepParity`).
  The report includes the first `(t, actual, expected)` mismatch per output
  and indicates compile, step, and tick refusals. Tied times count once, and
  invalid compiler options raise.
  With `inputs=None`, `step_program()` also infers sparse and unavailable
  Binding inputs. Reading an unavailable leaf still raises `InputNotAvailable`.
- `Pipeline.run_logical(until, *, start=0.0)` runs the pipeline in logical
  time and returns a list of `StepResult` objects, one per tick of the
  combined Rate clocks in `[start, until)`. It raises `ValueError` if
  either bound is non-finite or the pipeline has no Rate clock.
- `Pipeline.step()` and `PipelineStepper.step()` accept the keyword
  `honor_rates=False`. With `honor_rates=True`, a manual step that crosses
  one or more ticks of a periodic flow runs that flow once at the supplied
  time. Use `run_logical()` to execute every tick (closes #4).
- `Prev(initial=...)` adds a previous-tick feedback edge. Same-tick cycles
  warn by default and can be rejected with `Pipeline(cycles="strict")`.
  The IR also exposes clock algebra for combining periodic tick grids.
- Opt-in lossless MCAP recording through `RecordConfig(mcap_lossless=True)`.
- Add a live simulator tutorial and six tested stream recipes.
- `Latest(max_age=...)` optionally expires a sample in seconds.

### Changed

- Narrowed top-level `retriever.__all__` to core authoring and stream primitives
  (`Flow`, `Pipeline`, `Rate`, `Clock`, `Trigger`, `Hybrid`, `Tick`, `Latest`,
  `Prev`, `Hold`, `Window`, `Events`, `RecordConfig`, `VizConfig`, `io`,
  `compose`, `select`, `TemporalFlow`, `PipelineBuilder`, `Stream`, `Behavior`,
  `EventStream`, `stream`, `behavior`, `event_stream`).
- Added lazy submodule namespace loading on `retriever` (`hub`, `registry`,
  `rt`, `sim`, `storage`, `config`, `recording`) via `__getattr__` and
  `__dir__`.
- CI uses `actions/checkout` 7 (#56) and `actions/setup-python` 7 (#55).
- The concepts and lineage docs relate the design to the Big World Hypothesis
  (Javed and Sutton, 2024) (#72).
- Root tests are organized into subsystem folders. The docs state that
  module-level `connect` uses the active `with Pipeline():` block, while `run`,
  `step` and `reset` always use the thread-local default pipeline (#73).
- Stream graph equality now compares operation parameter types and contents. Different container types (such as `dict` and `OrderedDict`) or different `OrderedDict` entry orders make graphs unequal.

- `RecordConfig.format` now chooses the primary artifact's format. Paths ending in `.recorded-run` always select the Arrow recorded-run format.

- During forward sampling of a growing log, `EventStream.fold(initial, fn)`
  calls `fn(acc, value)` once per event. Its recorded expression compiles on
  NumPy. Torch supports six numeric reducers. `EventStream.fold_timed(initial,
  fn)` calls `fn(acc, t, value)`.

- Eager `Behavior` indexing follows NumPy for tuple keys containing `None`,
  integer arrays, or lists of integers, and for the empty tuple. Previously,
  a tuple containing `None` gave a missing sample, and the other cases
  raised `IndexError`.

- **Missing values and `NaN` handling**: a missing scalar is `None` and missing array elements are masked in `numpy.ma.MaskedArray`. Built-in `Behavior` operators, `Behavior.apply()`, and `Behavior.scan()` treat `NaN` scalars as `None` and `NaN` array elements as masked (`Behavior.map()`, `EventStream.map()`, `EventStream.fold()`, and `EventStream.fold_timed()` pass raw values unchanged, including `NaN`).

- `Window` still defaults to `agg="last"` and falls back to the newest visible value when no event is in its window. In-process reset now clears adapter state along with the buffers.
- Runtime transforms cache the optional tracing provider lookup.

- NumPy `step_batch` raises `ValueError("step_batch: output precision: ...")`
  when promoting integer rows with float or complex rows, or promoting signed
  and unsigned integer rows together,
  would round a known value. For example, step
  `select(choose, constant(2**53 + 1), constant(0.5))` with
  `choose=[True, False]`. Batches whose known values fit the common dtype
  are unchanged.
- Torch `step_batch` raises `ValueError` when a scalar-control `select`
  has branches with different shapes or no lossless common dtype, preventing
  broadcasting or rounding. For example, step
  `select(choose, constant(7), constant([1, 2]))` with `choose=[True, False]`.

### Deprecated

- Top-level `retriever` imports for default-pipeline/REPL helpers (`connect`,
  `default_pipeline`, `reset_default_pipeline`, `clear_default_pipeline`, `run`,
  `step`, `reset`, `view` -> `retriever.flow.pipeline`), config helpers (`init`,
  `set_global_config` -> `retriever.config`), and registry helpers
  (`register_flow`, `get_flow`, `register_pipeline`, `get_pipeline`,
  `register_type`, `get_type`, etc. -> `retriever.registry`) now emit
  `DeprecationWarning` shims.

### Removed

- Unexported, undocumented code with no callers, importable by module path in
  0.1.0: `retriever.flow.types.EventManager` and `events_from_iter`,
  `retriever.ir.execution.partition_chains`
  (use `ChainPartitioner`), `retriever.rt.backend.dora.compiler.compile_to_yaml`,
  `retriever.lib.jax.from_flax` (use `from_jax`), and the split-learning helpers
  `JaxSplitOptimizer`, `JaxRemoteGrad`, `SplitOptimizer` and `RemoteAutograd`.
  `retriever.lib.jax` no longer needs `optax` to import.

### Breaking changes

- `Behavior.select()` now returns missing when the control is missing.
  Previously, a missing control took the false branch. For array controls,
  it samples both branches and selects element by element.

- **`Behavior` equality, hashing, truthiness, and iteration**: `Behavior` no longer uses dataclass field equality. `==`, `!=`, `<`, `<=`, `>`, and `>=` now return a `Behavior` (or an `EventStream` when combined with an `EventStream`) instead of a `bool`. `Behavior` hashes by object identity, while `bool(b)` and `iter(b)` raise `TypeError`. Existing list searches (`b in items`, `items.index(b)`, `items.remove(b)`) raise `TypeError` when comparing unequal `Behavior` instances; use a `dict`, a `set`, or `any(x is b for x in items)`. `Behavior(fn)`, `.at(t)`, and `.sample(t)` are unchanged.
- **Lazy `EventStream` truthiness and `TimedBuffer` operators**: `bool(stream)` raises `TypeError` on a lazy `EventStream` (so `if b == stream:` fails loudly instead of silently taking the branch); check `stream.events()` (`TimedBuffer`) instead. `TimedBuffer` keeps plain Python `list` operators and truthiness (`bool(buf)`) except when paired with a `Behavior` or lazy `EventStream`.

- Replace `EventStream.stream()` with `EventStream.events()` and
  `Behavior.at_time(t)` with `Behavior.at(t)`.
- `EventStream.fold()` raises `ValueError` when sampling reaches a decreasing
  event timestamp or the event sequence is missing. Earlier samples fold
  only the leading events with timestamps at or before the sample time.

- **Causal sync reads**: runtime samples at an explicit time see only events stamped up to that time. Future-only histories give no signal. In-process trigger arrivals for causal adapters wait until their timestamps are visible. Ordinary `Latest()` steps keep their existing arrival policy. `Prev` keeps its strict cutoff and initial value.
- `Exact` matches only the newest event within its past tolerance. With an explicit read time, `Linear` now holds the newest visible sample. `Hold` drops cached values from a later time after a rewind, open-ended `Events` excludes future events, and `Chunking` raises `IndexError` when no chunk is visible.
- `Hold(debounce=...)` caches `None` and starts the debounce interval when
  it accepts that sample. An optional input can therefore remain missing
  until the interval expires (`8143d52`).
- A direct `Exact` call with an explicit read time raises `IndexError` when
  no event is visible. It raises `FlowError` when the newest visible event
  falls outside the tolerance.

- Remove the unused `retriever.flow.functional`, `retriever.ir.resources`,
  and `retriever.ir.temporal` modules. Resource labels for placement are
  planned again; see "Deferred features (TODO)" in `docs/architecture.md`.
- Move `retriever.rt.backend.dora.benchmarks` out of the package to
  `scripts/benchmarks/dora_benchmarks.py`.

### Fixed

- `RowRecorder.close()` and `Storage.save()` store a scalar column whose numeric
  type changes between rows (`0`, then `0.5`) with one exact common dtype. A
  `bool` mixed with numbers is stored as a number.
- `RowRecorder.close()` no longer loses the recording when Arrow or JSON cannot
  hold a value. It stores the column as JSON text, with `repr` text where JSON
  has no form, and warns. It also keeps a row with a key that is not a string,
  or with a column name that another key path already has, under a changed name.
  `append()` rejects a row that is not a `Mapping`.
- `RowRecorder.close()` also warns when a column rounds an int because it holds
  floats too, and when an empty mapping is not stored.
- On the Dora backend, boolean NumPy arrays and tensors reach their consumer, and so
  do tensors without an axis, such as `torch.tensor(2.5)`. They raised an error on
  receipt, and the input stayed empty.
- `pause()` on the Dora backend stops the steps of a `Controllable` flow until `resume()`.
  It answered with success before, but the flow kept running. `reset()` also drops the
  inputs that the flow has received and a service call that still waits for its answer.
  `stop()` no longer answers with an error.
- Ticks during a pause on the Dora backend are dropped. Inputs that arrive during a pause do
  not each get a step: at `resume()` the flow samples them once, as its adapter does. With
  `Latest`, a `Trigger` flow that gets 7, a pause, 8, 9, `resume()` and 10 runs with 7, 9 and 10.
- An error in the `reset()` of a flow after a reset command on the Dora backend is now an
  answer with `success=False`, and the node keeps running. A `Controllable` flow stays paused
  until `resume()`. Before, the error ended the node without an answer.
- `get_state()` on the Dora backend now reports the real state. A flow that runs is
  `running`. Before, it was `uninitialized` until the first `pause()`.
- On the Dora backend, a service call raises its timeout error also while other inputs
  arrive. A flow that catches a service error can make another call. An input that
  arrives during a call starts its step when the call ends, so a `Trigger` or `Hybrid` flow
  with service calls can run more often than before.
- A service call on the Dora backend now ends at its timeout, or later if the node is busy then.
  If inputs keep the node busy, the error comes up to about 1 s after the timeout. If the node's
  own service handler runs past the timeout, the error comes about 0.1 s after the handler ends,
  or up to about 1 s if inputs wait too. An answer that the node reads before the error is still
  taken, also if it was sent after the timeout. New requests to the node's own service handlers
  wait during that time. `timeout=0` follows the same rule: a node without other work ends the
  call at once. Before, a node without other inputs could wait up to 1 s longer and still take
  the answer. Use a longer timeout if your service needs that time.
- The time to send a service request on the Dora backend does not count. Sending the first
  request after a start is slow, so the first call can take about 0.5 s although its timeout is
  shorter. A very short timeout can sometimes end this call. The default timeout of 5 s is
  not affected.
- `Pipeline.step`, `Pipeline.run_logical` and `Pipeline.run(backend="in-process")`
  work again on a plain install without NumPy. NumPy is no longer required to import
  `retriever.recording`.
- If the multiprocessing backend cannot start, it now stops the workers that already run.
  Before, they kept running, and `stop()` did nothing.
- `with pipe.run(backend="multiprocessing", blocking=False) as engine:` works. Before, the
  engine built its workers a second time, and the end of the block raised `AssertionError`.
  `build()` on a running engine now does nothing.
- A `stop()` of the multiprocessing backend that was interrupted, for example by Ctrl+C, can
  be called again and finishes the cleanup.
- On the multiprocessing backend, `stop()` no longer kills a worker that waits for its next
  tick, so its `finalize()` runs. `stop()` discards unread messages, so workers need not wait
  for a consumer. Before, a worker with unread output was killed after 5 s. `stop()` still
  waits up to 5 s for each worker, one after the other, and then terminates a worker that is
  not finished.
- A worker that waits for its next `Rate` tick when `stop()` is called on the multiprocessing
  backend runs no further step. Before, it could run one more. A `Trigger` or `Hybrid` flow can
  still run one step if an input or a tick comes within 0.1 s.
- `Synchronized` finds a match when one input runs ahead of the others. With
  `Latest()` or `Hold()` edges, the matching record was dropped before the other
  input had it, and the node never ran. This is for the multiprocessing and Dora
  backends.
- The same-tick cycle message suggests `Prev()` only on edges that trigger no node,
  and says when a cycle has no such edge. It names only handles that exist in the
  pipeline, and gives no edit for an input inside a composite flow, which can have
  another port name outside.
- Presence checks in vectorized `step_batch` read only the known mask, even
  when lax inputs change dtype between rows. A `prev` whose scalar initial value
  cannot share its source's dtype uses the per-row path instead of breaking
  single steps (#67).
- `SimFlow` copies each sample's columns into a plain dict, so its outputs can
  be pickled, deep-copied and recorded. The runtime tracer keeps checking for
  an OpenTelemetry provider installed after the first step (#68).
- Vectorized NumPy `step_batch` matches the per-row path: a masked row's
  division check no longer drops valid results in other rows, scalar samples
  keep Python-number arithmetic and the stream dtype on all-missing batches,
  and stateful slots stay in their row across sample-shape changes (#70).
- Live `StepFlow` ticks can continue while any memory schedule still has work.
- Scalar `Behavior.select` samples only the chosen branch. Torch single steps
  preserve the chosen value's shape and dtype, including a scalar mask for a
  missing scalar branch.
- Compiling first-tick records resolves explicit keys without expanding all
  aliases. `node_keys()` still lists aliases on request.
- Pipeline recordings reject resolved destinations that overlap an active
  recording in the same process, including recordings on other Pipeline
  instances. Recordings retain injected samples alongside simulator samples
  and can retry saving buffered Arrow rows after a filesystem error. A failed
  MCAP finalizer continues to report its error on subsequent close calls.

- Simulator `reference()` and `previous_sample()` track live ticks even when
  the binding contains only schema rows. With a gap-free tick grid,
  `frozen_after_reset(..., hz=...)` freezes at the last eligible live tick.
  The combination `kept=...` and `hz=...` is offline-only.
- SimFlow accepts manual wall-clock stepping and accounts for epoch-scale
  floating-point precision when comparing logical intervals.
- Recorded-run rows use the current input sample's time, and follow the
  scheduler clock between samples using the last sample's offset. A recorded
  run holds one sample clock and ends at a simulator epoch change. Wall-clock
  recorded runs refuse pipelines with different rates or triggered flows.
  Use `run_logical()` or pass `dt=` or `now=` when stepping.
- A recording supports at most one `.rrd` destination across the primary and
  mirrors. Opening an MCAP or RRD writer replaces an existing destination,
  even if a later startup action or step fails. Failed startup removes the
  new recording destinations it claimed. A `.recorded-run` destination can
  be a new path or an existing empty directory.
- Reject occupied `.recorded-run` targets before stepping and preserve their
  contents.
- Registering, replacing, removing, or renaming a flow while recording raises
  `ValueError`.
- Refusing a row requires declared observers. `StepInputError` accepts an
  empty list of missing names.
- Real floating NaNs in stream graph parameters compare equal after pickle and
  deepcopy. Stream nodes support pickle and deep copy.
- Preserve array shapes for empty values replayed from MCAP, and reject
  non-finite timestamps consistently across synchronization backends.

**Known limitations.** The schedulers still reject `AdaptiveRate`, `EventClock`, and `TimelineClock` (#5, deferred).

## [0.1.0] — 2026-12-06

### Changed

- **Rerun dependency:** `rerun-sdk>=0.38,<0.46` (was `>=0.21,<0.24`). `.rrd`
  recordings replay on these stable releases through the public chunk reader,
  including recordings made with older SDKs (#10). Environments pinned to
  Rerun 0.21–0.23 need to upgrade Rerun.
- Nested `Pipeline` wrappers in `Pipeline.step()` forward only new input
  events, publish only outputs produced on the current step, and let inner
  clocks drive execution (#12).

### Added

- Opt-in timestamp-aware replay: `Pipeline.replay(..., timestamped=True)` and
  `Pipeline.replay_from(..., timestamped=True)`; the default is unchanged (#9).
- Path-like flow names (for example `cam/left`) in MCAP sessions (#23).

### Fixed

- Full flow names in MCAP `Pipeline.replay`; a nested name no longer resolves
  to a shorter flow that shares its first segment (#25).
- Recorded `None` is kept for optional output types (`T | None`) on replay (#26).
- MCAP step boundaries are preserved when reading sessions (#3).
- `Synchronized` positional field construction (#8).
- The multiprocessing backend clears queued and buffered input on reset (#14).

## [0.0.1] — 2026-07-09

Initial public release of `retriever-core`: the Retriever programming model and
runtime — `Flow`, `Pipeline`, `@io` typed messages, clocks (`Rate` / `Trigger` /
`Hybrid`), sync policies (`Latest` / `Window` / …), IR + topology, the in-process
stepper plus multiprocessing and dora backends, record/replay, and the
`retriever` CLI. Imports as `retriever`.

[0.1.0]: https://pypi.org/project/retriever-core/0.1.0/
[0.0.1]: https://pypi.org/project/retriever-core/0.0.1/
