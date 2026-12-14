---
title: Connecting to Simulators
description: "Semantic state and rules over MuJoCo, Isaac, Gymnasium, custom physics loops, or offline Arrow/NumPy recordings using retriever.sim.Binding and StepProgram."
---

Physics runs poses and particles; Retriever defines the **semantic state and rules** on top — turning one 3D scene into many verifiable tasks.

`retriever.sim` bridges raw simulator outputs (poses, joint states, contacts, device signals, and discrete events) and `Stream` graphs (`Behavior`, `EventLog`, and `StepProgram`) with **zero simulator dependencies in `retriever-core`**. `retriever.sim` needs only `numpy` and works the same way over:

- **Live simulator loops** (MuJoCo, Isaac, Gymnasium, or any custom physics loop) via `step_program(..., schedule="tick")`
- **In-memory recordings** (Python/NumPy dicts) via `Binding.from_series(...)`
- **Columnar disk or shared-memory recordings** (Arrow IPC / `.npz`) via `Storage` + `Binding.from_storage(...)`

For the underlying stream operators, three-valued `NaN`/missing rules, and memory methods, see [Streams as Values](/concepts/streams/).

For a safety monitor around a simulated robot loop, see the [Stream Programs tutorials](https://github.com/openretriever/retriever/tree/main/examples/tutorial/i_stream_programs).

---

## 1. Mental Model: Semantic Transitions Over Physics State

A simulator produces `PhysicsState` at each tick: rigid-body poses, velocities, joint angles, contact forces, and device payloads. Rather than scattering ad-hoc threshold flags and dwell timers across simulator callbacks, Retriever treats the bridge (`PhysicsState -> SemanticState`) as explicit **semantic transitions** built from `Stream` expressions:

1. **Bind inputs once** through `retriever.sim.Binding` (for recordings and schema-checked bindings) or `Behavior.sampled` / `Binding` leaves (for live stepping).
2. **Author semantic state & rules** with pointwise operators, `Behavior.apply` + pose helpers, and causal memory methods (`held_for`, `latch`, `captured_at`, `frozen_after`, `rising`).
3. **Evaluate online or offline** with the same semantics:
   - Offline / batch replay: `rule.at(t)` or `step_program(outputs).replay(times)`
   - Live simulator step loop: `state, out = prog.step(state, t, columns)` in `O(1)` per memory node

Because `retriever-core` depends on neither a physics engine nor a simulator runtime, simulator-specific adapters and benchmark scenes stay cleanly in downstream integrations while the stream rules and `StepProgram` evaluation remain portable.

---

## 2. Connecting to Live Simulators (MuJoCo, Isaac, Gymnasium, Custom Loops)

To run Retriever rules inside any step-based physics loop without importing simulator packages into `retriever-core`:

1. Build the rule graph once using a schema `Binding` (for example, a 1-row `Binding.from_series(...)` declaring the paths your simulator publishes).
2. Compile the outputs with `step_program(..., inputs=..., schedule="tick")`. Every step is a tick of every clock. To step a slower named clock live, pass `fires=` to `program.step()`.
3. On each physics step, extract plain NumPy/Python values from your simulator (`mjData`, Isaac tensor views, Gymnasium `obs`/`info`, or your custom loop) and pass them into `prog.step(state, sim_time, columns)`.

The rotation example below requires SciPy in addition to NumPy.

```python
from scipy.spatial.transform import Rotation
from retriever.rt.step import step_program
from retriever.sim import Binding, pos, quat, sources

# 1. Declare the simulator paths once (no simulator SDK imported here).
schema = Binding.from_series([0.0], {
    "body/box/pose": [[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]],
    "joint/arm/q": [0.0],
})
box_pose = schema.body("box").pose
arm_q = schema.joint("arm").q

def upright_component(pose):
    q = quat(pose)
    if not q.any():
        return float("nan")
    return Rotation.from_quat(q).as_matrix()[2, 2]


# 2. Define semantic state & rules once.
lifted = pos(box_pose)[2] > 0.15
upright = box_pose.apply(upright_component, missing="any") > 0.96
task_done = (lifted & upright & (arm_q > 0.1)).held_for(0.5)

# Inspect exact column dependencies before stepping:
required = sources(task_done)  # ("body/box/pose", "joint/arm/q")

# 3. Compile once for per-tick live evaluation.
prog = step_program(
    {"lifted": lifted, "upright": upright, "done": task_done},
    inputs={"box_pose": box_pose, "arm_q": arm_q},
    schedule="tick",
)
state = prog.init()

# 4. Step inside MuJoCo / Isaac / Gymnasium / custom physics loop:
# for step_idx in range(horizon):
#     sim.step()
#     t = float(sim.time)  # strictly increasing finite float
#     state, out = prog.step(state, t, {
#         "box_pose": read_box_pose_7vec(sim),  # (px, py, pz, qx, qy, qz, qw)
#         "arm_q": read_arm_joint(sim),
#     })
#     if out["done"]:
#         break
```

Notes for live loops:
- **Strictly increasing time:** `StepProgram.step` expects `t` to be a finite `float` strictly greater than the previous `state.t` (to reset between episodes, call `state = prog.init()`).
- **Masked / NaN readings:** pass `None` for a missing scalar, a `numpy.ma.MaskedArray` or `Masked(data, known)` for partially missing arrays, or let `NaN` values enter and be handled as missing by operators and `apply()`.
- For offline replay, build `task_done` from the leaves of a `Binding.from_storage(...)` binding and compile a new `StepProgram`. Call `replay` on that program. `replay` samples the compiled program's inputs, so replaying the live program would still read its schema values.
- **Inferred inputs and live clock helpers:** with `inputs=None`, `step_program()` takes the Binding paths as inputs (`program.inputs` lists them). `sim.reference()`, `sim.previous_sample()` and `sim.frozen_after_reset()` on a schema Binding follow the live steps. A runnable example is `examples/tutorial/d_closed_loop_state_feedback/20_simulator_live_loop.py`.

---

### Run, record, and replay a closed loop

Put the simulator and controller in a strict Pipeline. Use `Latest()` to
read the current sample and `Prev()` to apply a controller command from the
next tick onward. The adapter can advance several physics substeps in one
interval. Set `Rate` to the reciprocal of the full adapter interval. During
`run_logical()` and manual steps with `dt=` or `now=`, `SimFlow` checks that
the sample and scheduler advance by the same interval on consecutive logical
steps. Wall-clock `pipe.step()` uses the sample clock and skips this interval
check. Reset the simulator before the run. `SimFlow.reset()` clears its own clock history.

This example runs a 100 Hz plant and a 10 Hz controller. It saves one Arrow
row per plant tick and compares both controller outputs on the ticks when the
controller fired. Install the Arrow extra for recordings.

```python
from tempfile import TemporaryDirectory
from pathlib import Path

from retriever.flow import Latest, Pipeline, Prev, Rate, StepFlow
from retriever.rt.step import step_program
from retriever.sim import Binding, SimEffects, SimFlow, SimSample
from retriever.storage import Storage


class Box:
    def __init__(self):
        self.tick = 0
        self.x = self.v = self.force = 0.0

    def sample(self):
        return SimSample(0, self.tick, self.tick / 100, {
            "body/box/x": self.x, "body/box/v": self.v,
        })

    def advance(self):
        self.tick += 1
        self.v += 0.01 * self.force
        self.x += 0.01 * self.v

    def apply(self, effects):
        self.force = dict(effects.writes)["force"]


def command(sample, cmd):
    if cmd is None:
        return None
    return SimEffects(sample.epoch, sample.tick, sample.time, sample.tick + 1,
                      (("force", cmd.values["force"]),))


def rules(binding):
    box = binding.body("box")
    return {"force": 2 * (1 - box.x) - 0.5 * box.v,
            "ready": (box.x >= 0).held_for(0.2, eps=1e-9)}


schema = Binding.from_series([0.0], {"body/box/x": [0.0], "body/box/v": [0.0]})
program = step_program(rules(schema), schedule="tick")
plant = SimFlow(Box(), command)
plant.check_inputs(program)
physical = (plant @ Rate(hz=100)).named("plant")
control = (StepFlow(program) @ Rate(hz=10)).named("control")
pipe = Pipeline("box", cycles="strict")
pipe.connect(physical, control, sync=Latest())
pipe.connect(control, physical, sync=Prev())


def done(result):
    return "control" in result.executed and result.outputs["control"].values["ready"]


with TemporaryDirectory() as directory:
    path = Path(directory) / "box.recorded-run"
    pipe.run_logical(1.0, record=path, stop=done)
    store = Storage.open(path)
    fired = store["control.fired"].numpy()
    times = store.times[fired]
    recorded = Binding.from_storage(store, on=times)
    _, replayed = step_program(rules(recorded), schedule="tick").replay(times)
    for name in ("force", "ready"):
        expected = store[f"control.{name}"].numpy()[fired]
        assert [row[name] for row in replayed] == expected.tolist()
    assert len(replayed) == 3
```

`SimFlow.check_inputs(program)` checks the first sample for required paths.
Use `optional=(...)` for paths the adapter can omit. Missing optional paths
are supplied as `None`. The callback receives the previous simulator sample
and the held `StepOutput`, or `None` before a command is available. Use
`cmd.t` for the time the controller observed its input.

Use `schedule="tick"` in live loops, including when calling `program.step`
directly, so memory nodes advance with each controller step. With
`schedule="own"`, `StepFlow` raises once a step goes past the last time of a
finite memory schedule. The simulator live-loop tutorial uses `SimFlow` with
explicit `dt=` steps and a tick-scheduled controller.

The recording holds each controller output between firings. It also stores
each flow's `.fired` flag, the base tick index in `run.tick`, the simulator
epoch in `run.epoch`, and the current tick's applied writes in `effect.*`.
The `time_s` column uses the current input sample's time when available.
Between samples it advances on the scheduler clock, using the offset from the
last sample. Rows must have strictly increasing stored times. On a tie or a
backward time, the step raises and the rows written so far stay readable.
Each recorded run has one sample clock. Start a new recording
when a simulator reset starts a new epoch. Pipelines with different rates or
triggered flows require logical time for recorded runs. Use `run_logical()`
or manual steps with `dt=` or `now=`. Slashes in input paths and output names
become dots. Bare input names are stored as `input.<name>`.

For a manual loop, pass `record=path` on the first `pipe.step()` call and
call `pipe.close_stepper()` to save the recording. The destination must be a
new path or an empty directory. Rows and events are buffered in memory until
close and are lost if the process crashes. For long recordings, use
`RowRecorder(..., keep_last_s=...)` to retain a trailing time window.

### Refused rows

Use `step_program(..., schedule="tick", refusal_observers=[start_edge, arm_latch, start_window])`
when observation state must follow a refused row. Pass the row to
`state = program.refuse(state, t, columns)`. Declaring observers requires
`schedule="tick"`. Calling `refuse()` without observers raises `ValueError`.
Each observer must be reachable from an output and contain
a memory node with an input leaf. Supply every required column key and a finite
time strictly later than both the last admitted time and the latest refusal.
Pass `None` for unavailable values.
A refusal observer covers all memory its declared Behavior reads.
A refused row updates that memory exactly as an ordinary step with the refused
columns missing.
Memory outside that closure is unchanged.
Reducers receive the existing accumulator and must return their result without
mutating it.
Batch refusal is unsupported.
`refuse` emits no outputs and leaves `state.t` at the last admitted time.

The next `step` can use the latest refusal time or a later time. A same-time
retry uses the refused row's committed state and restores the pre-refusal slot,
including its update time, for each memory node that read a strict-invalid column.
Value operands determine per-time caching. Memory that depends only on time or
the event log updates once per time, and a same-time retry reuses its cached output.
Declared schedules count toward observer eligibility and the refusal closure.
For example, `.on(start.rising())` can supply the input-backed rising-edge
memory that makes an observer eligible.
When an input-backed observer reuses its committed slot, a start signal it
already saw produces no second edge, a time integrator sees zero elapsed time,
and a per-sample accumulator counts the retried row again.
One benchmark corpus of 158 traces motivated the refusal API.

## 3. Binding Recorded Series and Arrow `Storage`

When evaluating recorded episodes or offline telemetry, construct a `Binding` from either an in-memory dict (`Binding.from_series`) or a `Storage` (`Binding.from_storage`). Binding row times must be finite. The standalone `elapsed` helper accepts infinite tick values when called without `hz`.

```python
import numpy as np
from retriever.rt.step import step_program
from retriever.sim import Binding, pos
from retriever.storage import Storage

# Option A: In-memory NumPy arrays (`/`-separated paths)
times = np.array([0.0, 0.5, 1.0, 1.5, 2.0])
poses = np.tile([0.0, 0.0, 0.2, 0.0, 0.0, 0.0, 1.0], (len(times), 1))
sim = Binding.from_series(times, {"body/box/pose": poses}, tick_rate=2.0)

# Option B: Recorded Arrow IPC / .npz storage (dotted column names)
# store = Storage.open("episode/rows.arrow")
# sim = Binding.from_storage(store, tick_rate=2.0)

ref, ready = sim.reference(sim.body("box").pose, after=0.5)
near_ref = ready & ((pos(sim.body("box").pose) - pos(ref)).norm() <= 0.02)

# Replay step-by-step against the recorded clock
_, outs = step_program({"near_ref": near_ref}).replay(sim.rows)
```

### Series paths and accessors

`Binding.from_series` uses `sep="/"` by default (`kind/name/key`); `Binding.from_storage` reads dotted column names (`sep="."`). Data defines the kinds. Use a distinct name for each keyed group or standalone value within a kind. The first component is the kind and the last is the field. Components between them form the name, including embedded separators. Two components identify a standalone value. For a declared kind in `keyless=(... ,)`, everything after the first separator is the value name. Empty or whitespace-only components are invalid. For example, `body/link/1/pose` reads the pose of `link/1`.

| Accessor | Series path (`/` form) | Notes |
| --- | --- | --- |
| `sim.device(name).<key>` | `device/<name>/<key>` | Returns a `Behavior` (`Group` supports `.key` or `["key"]`) |
| `sim.device(name).items(key, names, field=None, default=None)` | `device/<name>/<key>` | Stacks per-item dict entries along a leading item axis |
| `sim.device(name).events(kind, optional=False)` | `events/<name>/<kind>` | Returns a time-sorted `EventLog` (`TimedBuffer` subclass) |
| `sim.events(*, devices=None, kinds=None, optional=False)` | all matching `events/...` | Merged `EventLog` of `(t, LogEvent(device, kind, payload))` |
| `sim.object(name).pose` | `object/<name>/pose` | 7-vector `(px, py, pz, qx, qy, qz, qw)` |
| `sim.body(name).pose` / `.vel` | `body/<name>/pose`, `body/<name>/vel` | Pose 7-vector; velocity 6-vector `(vx, vy, vz, wx, wy, wz)` |
| `sim.group(kind, name)[key]` | `<kind>/<name>/<key>` | Named group field |
| `sim.joint(name).q` / `.qd` | `joint/<name>/q`, `joint/<name>/qd` | Joint positions / velocities |
| `sim.contact(a, b).force` | `contact/<a>\|<b>/force` | Pairwise contact metrics |
| `sim.observer(name).<key>` | `observer/<name>/<key>` | Observer outputs |
| `sim.value(kind, name)` | `<kind>/<name>` | Standalone value as a `Behavior` |

Unknown names or keys raise `UnknownName` (listing valid options).

Use `sim.device(name).events(kind)` or `sim.events()` for the reserved events kind. An unavailable event channel raises `InputNotAvailable` even for optional reads. When device state is unavailable, recorded events remain readable. When device state is unavailable, an explicit request for a device with no state or event record raises `InputNotAvailable`. Enumerating the keys of an unavailable group also raises.

### Sparse frames, constants, and unavailable inputs

- **`Sparse(rows, values)`**: represents signals recorded only at selected row indices (for example, camera-rate or keyframe captures). Other rows evaluate to missing (`None`). Use `on="frames"` to evaluate memory methods on the frame clock, and `sim.reads_frames(expr)` / `reads_sparse(expr)` to test whether an expression reads sparse or unavailable leaves.
- **`Constant(value)`** (or scalars / mappings): holds the same value at every time without a leading time axis. Sequence and array-like objects (lists, NumPy arrays, `array.array`, `memoryview`, `range`, or objects with `__array__` / `__dlpack__`) are treated as per-time series, never silently bound as constants; wrap an array/sequence constant explicitly with `Constant(value)`.
- **`unavailable=(...)`**: an iterable of valid kind names (never a bare string) whose series are absent in this recording. Sampling an unavailable leaf raises `InputNotAvailable`; `sim.has_device(name, key=None)` returns `True` when `"device"` is in `unavailable` to stay consistent with `sim.device(name)`.
- **`EventLog` and `LogEvent`**: `Binding.events(...)` and `Group.events(...)` return `EventLog` (a `TimedBuffer` subclass with `.source` metadata, distinct from the sync adapter `retriever.Events`). Both `devices=` and `kinds=` on `Binding.events(...)` are keyword-only and reject bare strings.

---

## 4. Clocks and References (`retriever.sim.clock`)

`retriever.sim` separates **period in seconds** (`period=`) from **frequency in ticks per second** (`hz=`), always as keyword-only parameters:

- `sim.clock(*, period, on=None, after=None, tol=None)` / `rate_ticks(times, *, period, tol=None, after=None, on=None)`: keeps rows separated by `period` seconds within tolerance. The default tolerance is the larger of 1 ns and four float64 spacings at the row timestamp. An explicit tolerance overrides it.
- `elapsed(ticks, origin=0.0, *, hz=None)`: returns `t - origin`, or `n / hz` when `hz=` is provided. A row within one quarter tick of the grid counts as its nearest tick, regardless of the number of steps between rows. Beyond that window the helper raises; omit the tick rate to use timestamp differences. Whole-tick counts are intended for simulator tick clocks: jittered wall-clock or driver timestamps, float32 time columns, or a slightly wrong rate on a short recording can pass this window, so use no tick rate (`t - origin`) for those.
- `sim.reference(value, *, after, eps=0.0, clock=None)` / `reference(value, ticks, *, after, origin=0.0, eps=0.0, hz=None)`: returns `Reference(value, ready)` captured at the first tick whose elapsed time is at least `after - eps`.
- `sim.previous_sample(value, *, clock=None)` / `previous_sample(value, ticks)`: returns `Reference(value, ready)` holding the prior distinct tick (`ready` is `False` until the second distinct tick).
- `sim.frozen_after_reset(value, seconds, *, clock=None)` / `frozen_after_reset(value, seconds, *, origin=0.0, ticks=None, kept=None, hz=None)`: freezes `value` at `seconds` after reset (`ready` tracks whether the cutoff tick holds data for every read sparse leaf).
  With `hz=`, a gap-free tick grid supports live freezing. Use the `kept=` and `hz=` combination or a recorded clock with gaps for offline evaluation.

### Reduce fast samples into slow windows

Use `window_start(fast, period=T)` to reset a fast boolean latch. When each
slow window contains at least one fast sample,
`fast.latch(reset=window_start(fast, period=T))` read at slow tick `t`
reports whether any fast sample was True in `(t - T, t]`. A True at the
first fast sample sets the latch at the same tick as the reset. A sample
exactly on a slow tick counts in the window ending at that tick.

```python
from retriever import Behavior
from retriever.sim.clock import window_start

fast = Behavior.sampled([0.0, 1.0, 1.25, 2.0, 3.0], [False, True, None, False, True])
any_in_window = fast.latch(reset=window_start(fast, period=1.0))
assert [any_in_window.at(t) for t in (1.0, 2.0, 3.0)] == [True, False, True]
```

With `period=`, the slow ticks form the fixed grid `origin + k * period`.
`rate_ticks(period=...)` and `Binding.clock(period=...)` keep a row once
a period has passed since the last kept row.

Pass sorted `ticks=` for an irregular slow clock and leave `origin` at 0.0.
The first listed tick closes the initial window and the last listed tick ends
the clock. Missing fast values still count as samples when choosing the reset
tick. A window with no fast samples has no reset tick. In a NumPy
`schedule="tick"` step program, step on the fast sampling times.

---

## 5. Pose/Velocity Slicing and External Math Toolboxes

`pos(pose)`, `quat(pose)`, `lin(vel)`, and `ang(vel)` slice pose 7-vectors `(px, py, pz, qx, qy, qz, qw)` and velocity 6-vectors `(vx, vy, vz, wx, wy, wz)`.

For 3D rotations, frame transforms, or kinematics inside `Behavior.apply(...)`, call an external math or robotics toolbox (such as `scipy.spatial.transform.Rotation`):

- Return `float("nan")` (or a `MaskedArray` / `None`) for missing or invalid samples; built-in stream comparisons evaluate `NaN` to `None` (unknown) rather than `False`.

---

## 6. Event Alignment (`retriever.sim.events`)

When a check re-derives discrete semantic transitions (for example, grasp/release or threshold crossings) from simulator state, `retriever.sim.events` compares the derived `EventLog` / `EventStream` / event list against a recorded reference event log:

```python
from retriever.sim.events import Rule, align, summarize

pairs = align(
    reference={"grasp": [(1.00, {"closed": True})]},
    derived={"grasp": [(1.01, {"closed": True})]},
    rules={"grasp": Rule(latency=0.0, tol=0.02, fields=("closed",))},
)
summary = summarize(pairs, kinds=["grasp"])
assert summary["grasp"].agree == 1
```

- Statuses per pair: `AGREE`, `DIFFER`, `MISSING_DERIVED`, `MISSING_REFERENCE`.
- `summarize(pairs, kinds=None)` counts reference events, derived events, and pairs by status for each kind. A listed kind with no pairs has all counts set to zero.
- `payload_diff(reference, derived, fields, tol=0.0)` compares nested mappings, booleans, exact integers vs tolerance-checked reals, arrays/masked arrays, datetimes/timedeltas, and strings/bytes (`ABSENT` marks missing fields).

The pass/fail rule belongs to the evaluator. This example fails on any
difference or missing partner and requires reference events for every kind.

```python
def verdict(counts):
    if any(row.differ or row.missing_derived or row.missing_reference for row in counts.values()):
        return "FAIL"
    if not counts or any(row.n_reference == 0 for row in counts.values()):
        return "BLOCKED"
    return "AGREE"

assert verdict(summary) == "AGREE"
```
