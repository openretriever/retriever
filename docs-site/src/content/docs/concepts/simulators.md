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
2. Compile the outputs with `step_program(..., inputs=..., schedule="tick")`. Use `schedule="tick"` because a live rollout's future timestamps are not known ahead of time; every memory node updates on each step.
3. On each physics step, extract plain NumPy/Python values from your simulator (`mjData`, Isaac tensor views, Gymnasium `obs`/`info`, or your custom loop) and pass them into `prog.step(state, sim_time, columns)`.

```python
import math
from retriever.flow.step_program import step_program
from retriever.sim import Binding, pos, quat, sources, tilt

# 1. Declare the simulator paths once (no simulator SDK imported here).
schema = Binding.from_series([0.0], {
    "body/box/pose": [[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]],
    "joint/arm/q": [0.0],
})
box_pose = schema.body("box").pose
arm_q = schema.joint("arm").q

# 2. Define semantic state & rules once.
lifted = pos(box_pose)[2] > 0.15
upright = box_pose.apply(lambda p: math.degrees(tilt(quat(p)))) < 15.0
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
- **Offline parity:** the exact same `task_done` expression works directly on recorded episodes through `Binding.from_storage(...)` and `StepProgram.replay(...)`.

---

## 3. Binding Recorded Series and Arrow `Storage`

When evaluating recorded episodes or offline telemetry, construct a `Binding` from either an in-memory dict (`Binding.from_series`) or a `Storage` (`Binding.from_storage`):

```python
import numpy as np
from retriever.flow.step_program import step_program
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

---

## 5. Pose Helpers (`retriever.sim.pose`) and NaN Rules

`pos(pose)`, `quat(pose)`, `lin(vel)`, and `ang(vel)` slice pose 7-vectors `(px, py, pz, qx, qy, qz, qw)` and velocity 6-vectors `(vx, vy, vz, wx, wy, wz)`.

For single-sample 3D math inside `Behavior.apply(...)`, `retriever.sim.pose` provides:

- `quat_to_matrix(q)` -> `3x3` float64 rotation matrix (scalar-last quaternion, normalized first)
- `to_frame(points, pose)` / `from_frame(points, pose)` -> transform 3-vectors or `[n, 3]` points into or out of a pose 7-vector's frame
- `rotation_angle(a, b)` -> geodesic angle in radians (`2 * atan2(|v|, |w|)`), accurate near `0` and `pi`
- `tilt(q)` -> angle in radians between body `+z` and world `+z`

Contract details:
- **Quaternion shape check:** all quaternion functions validate `shape == (4,)` and raise `ValueError` otherwise (so passing a 7-vector pose directly to `rotation_angle` or `tilt` fails loudly instead of slicing silently; extract `quat(pose)` first).
- **Masked and NaN quaternions:** `MaskedArray` inputs are filled with `NaN`. Zero, non-finite, or masked quaternions return `NaN` with no runtime warnings. Inside a `Stream` expression (such as `pose.apply(lambda p: tilt(quat(p))) < 0.2`), that `NaN` evaluates to **`None` (unknown)** rather than `False` (whereas plain Python scalar comparisons on `math.nan` return `False`).

---

## 6. Event Alignment (`retriever.sim.events`)

When a check re-derives discrete semantic transitions (for example, grasp/release or threshold crossings) from simulator state, `retriever.sim.events` compares the derived `EventLog` / `EventStream` / event list against a recorded reference event log:

```python
from retriever.sim.events import Rule, align, overall, summarize

pairs = align(
    reference={"grasp": [(1.00, {"closed": True})]},
    derived={"grasp": [(1.01, {"closed": True})]},
    rules={"grasp": Rule(latency=0.0, tol=0.02, fields=("closed",))},
)
summary = summarize(pairs, kinds=["grasp"])
verdict = overall(summary)  # "AGREE" (or "FAIL" / "BLOCKED")
```

- Statuses per pair: `AGREE`, `DIFFER`, `MISSING_DERIVED`, `MISSING_REFERENCE`.
- Kind and overall verdicts: `AGREE`, `FAIL`, `BLOCKED` (a kind with 0 reference events is `BLOCKED`, never silently `AGREE`).
- `payload_diff(reference, derived, fields, tol=0.0)` compares nested mappings, booleans, exact integers vs tolerance-checked reals, arrays/masked arrays, datetimes/timedeltas, and strings/bytes (`ABSENT` marks missing fields).
