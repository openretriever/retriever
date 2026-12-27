# Trace Verification Guide

**So:** Use `retriever.verify` for named checks, check packs, stage automata and reports on recorded traces, with NumPy, PyTorch or JAX. Write the rules with `retriever.temporal`, as in [Rules over Time](guide_rules.md).

```sh
python -m pip install 'retriever-core[verify]'
```

The extras `verify-torch` and `verify-jax` also install the tensor library.

---

## 1. Quickstart: Contact Force Across Three Episodes

Every row in a signal array represents one episode lane and every column represents one timestamp in seconds.

```python
import numpy as np
import retriever.verify as rv

checks = rv.Checks("carry_monitor")
force = checks.signal("contact_n")
checks.require("force_limit", force.between(0.0, 12.0), robot_id="arm_a", stage="carry")
suite = checks.suite()

signals = {
    "contact_n": np.array([
        [4.0, 11.5, 6.0],     # Lane 0: stays within [0, 12] -> Pass
        [4.0, 13.0, 6.0],     # Lane 1: exceeds 12 N at tick 1 -> Fail
        [4.0, np.nan, 6.0],   # Lane 2: missing reading at tick 1 -> Unknown
    ])
}
times = [0.0, 0.25, 0.5]

report = suite.evaluate(signals, times)
assert report.lane_verdicts == (True, False, None)
assert report.lane_first_violation_tick == (None, 1, None)
assert report.lane_first_violated_rule == (None, "force_limit", None)
assert report.lane_first_violation_robot_id == (None, "arm_a", None)
assert report.lane_first_violation_stage == (None, "carry", None)
assert suite.evaluate_counts(signals, times) == {"pass": 1, "fail": 1, "unknown": 1}
```

- `require(...)` asserts a condition at **every** recorded tick.
- `goal(...)` asserts an obligation at the **final** tick, such as final arrival or event ordering. Write "`p` until `q`" there as `sustained_until(p, q)`, because `until` looks forward from each tick.
- `signal(...)` names a recorded signal, like `retriever.temporal.input_signal`. It accepts [the same readings](guide_rules.md#3-what-a-batch-accepts), and [gaps](guide_rules.md#gaps) work the same.
- A suite takes no `active`, so give it traces of another length in a separate call.
- A limit of a stage or a pack is one `int` or `float`, like [a duration](guide_rules.md#limits-and-durations). Another type raises `TypeError`.

---

## 2. Combining Temporal Rules with a `StageAutomaton`

Author continuous thresholds (`between`, `sustained_for`), bounded intervals (`until`), event ordering (`first`), and guarded discrete transitions (`StageAutomaton`) inside one `CheckSuite`:

```python
import retriever.temporal as rt
import retriever.verify as rv

v = rv.Checks("thermal_handoff")
temp = v.signal("temperature_c")
force = v.signal("contact_n")
held_a = v.signal("grip_a", dtype=bool)
held_b = v.signal("grip_b", dtype=bool)
latched = v.signal("dock_latched", dtype=bool)

# 1. All-tick invariants and terminal ordering obligations
v.require("safe_temp", temp.between(18.0, 65.0), robot_id="heater", stage="heat")
v.require("safe_force", force <= 15.0, robot_id="arm_b", stage="transfer")

warm = temp.between(58.0, 62.0).sustained_for(0.5)
overlap = held_a & held_b
released = (~held_a) & held_b
v.goal("warm_before_handoff", rt.first(warm) < rt.first(overlap))

# Bounded future obligation: once overlap begins, release arm_a within [0.1, 0.5] s
handoff = rt.until(held_a | held_b, released, within=(0.1, 0.5))
v.require("handoff_window", rt.implies(overlap & ~overlap.prev(False), handoff), stage="transfer")

# 2. Fluent multi-stage automaton compiled into the same suite
stages = (
    rv.StageAutomaton("handoff_protocol")
    .safety("temp_in_range", temp, lo=18.0, hi=65.0)
    .watch(warm=warm, overlap=overlap, latched=latched)
    .stage("init", on={"warm": "heated"})
    .stage("heated", on={"overlap": "transferred"})
    .stage("transferred", on={"latched": "docked"})
    .stage("docked", accept=True)
)
suite = v.suite(stages, device=None)

times = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25]
trace = {
    "temperature_c": [[60.0, 60.0, 60.0, 60.0, 60.0, 60.0]],
    "contact_n":     [[5.0,  5.0,  5.0,  8.0,  8.0,  4.0]],
    "grip_a":        [[True, True, True, True, False, False]],
    "grip_b":        [[False, False, False, True, True, True]],
    "dock_latched":  [[False, False, False, False, True, True]],
}
report = suite.evaluate(trace, times)
assert report.lane_verdicts == (True,)
```

For batching many distinct tasks across parallel lanes, pass a tuple of `StageAutomaton` objects alongside `task_id=...` to `Checks.suite(...)`, or compile them directly with `rv.compile_spec_table(*machines, device=...)`.

---

## 3. Reusable Check Packs (`retriever.verify.packs`)

A check pack is a versioned group of checks with parameters. Write your own with the decorator `@packs.check_pack(name, version=1)` on a function that adds checks to the `Checks` object it gets:

```python
import retriever.verify as rv
from retriever.verify.packs import airborne_transfer, force_limit

v = rv.Checks("pack_demo")
support = v.signal("support_n")
v.require("support_cap", force_limit(support, 20.0), robot_id="arm_a", stage="lift")
v.use(
    airborne_transfer,
    giver="grip_a",
    receiver="grip_b",
    height="height_m",
    support="support_n",
    min_height_m=0.10,
    max_support_n=1.0,
    seconds=0.25,
    robot_id="dual_arm",
)
suite = v.suite()

batch = {
    "grip_a":    [[True, True, True, False]],
    "grip_b":    [[False, True, True, True]],
    "height_m":  [[0.0, 0.15, 0.15, 0.15]],
    "support_n": [[5.0, 0.2, 0.2, 0.2]],
}
report = suite.evaluate(batch, [0.0, 0.25, 0.5, 0.75])
assert report.lane_verdicts == (True,)
```

---

## 4. Simulator & Recording Adapters (`retriever.verify.adapters`)

Convert raw step dictionaries, `.jsonl` streams, `.npz` arrays, or `retriever.sim` objects (`Binding` / `SimSample`) into validated, read-only `TraceBatch` objects of float64 readings. A missing reading is `NaN`, `None` or masked, and is never filled:

```python
import numpy as np
import retriever.verify as rv
from retriever.verify import adapters
from retriever.sim import Binding, Sparse

# 1. Step dictionaries retain missing readings as NaN. Common outcome names are reserved.
rows = [
    {"time": 0.0, "tick": 0, "contact_n": 4.0},
    {"time": 0.25, "tick": 1, "contact_n": 8.0},
    {"time": 0.5, "tick": 2, "contact_n": None},
]
batch_steps = adapters.from_steps(rows, ["contact_n", "wrist_n"])
assert np.isnan(batch_steps.signals["contact_n"][0, 2])
assert np.isnan(batch_steps.signals["wrist_n"]).all()

# 2. Binding with Sparse and unavailable series -> TraceBatch
binding = Binding.from_series(
    np.array([0.0, 0.25, 0.5]),
    {"joint/arm/contact_n": Sparse(np.array([0, 2]), np.array([3.0, 5.0]))},
    unavailable=["wrist"],
)
batch_sim = adapters.from_sim(
    binding,
    {"contact_n": "joint/arm/contact_n", "wrist_n": "wrist/force/n"},
)
assert np.isnan(batch_sim.signals["contact_n"][0, 1])
assert np.isnan(batch_sim.signals["wrist_n"]).all()

# 3. Stack aligned episodes cleanly and evaluate against a CheckSuite
combined = adapters.stack([batch_steps, batch_sim])
checks = rv.Checks("carry_monitor")
checks.require("force_limit", checks.signal("contact_n").between(0.0, 12.0))
checks.require("wrist_limit", checks.signal("wrist_n") <= 20.0)
report = combined.evaluate(checks.suite())
assert report.lane_verdicts == (None, None)
```

Select sensor fields from a trusted schema. Adapters reject common stored result and outcome
field names such as `reward`, `success`, `verdict` and `score`. A name check cannot detect
a result disguised as a sensor under an arbitrary alias.
A `TraceBatch` also takes arrays of small and unsigned integers, because it converts them to floats.
It remembers which signals held integers or flags. A new batch that you make from its `signals`
holds only floats, so a flag signal refuses it. A PyTorch or JAX array in a step record raises `TypeError`.
Adapters also reject duplicate JSON fields, pickled object arrays and non-increasing timestamps. They find a
skipped step only if the rows hold explicit step numbers in `tick`.
