# Three-Valued Temporal Verification: Design Rationale

**So:** One expression language describes live stream monitors and offline checks of recorded traces. A batch verdict is true, false or unknown, and a check that needs a missing reading is unknown.

---

## 1. Two Layers, One Expression Language (`retriever.temporal` and `retriever.verify`)

Live monitors and checks of recorded traces ask the same questions, for example whether the contact force stayed within limits until release. Two languages for them would differ at clock boundaries and missing readings. So there is one language in two packages. `retriever.temporal` holds the [rules over time](guide_rules.md), and most of them run live and in a batch. `retriever.verify` builds [named checks, stages and reports](guide_verify.md) on them.

The batch evaluator refuses some methods of `Behavior`, such as `clip`, `select`, `default`, `scan` and `rising`.
`step_program` compiles only some of them for live use, and raises `StepCompileError` for the rest.
[Running a rule live](guide_rules.md#running-a-rule-live) lists both groups.

### Missing readings

A rule means the same in both, except that a batch verdict can be unknown, for example at a gap. A live rule reads what it has so far,
and a batch must be right for each possible reading. The evaluator therefore computes with sets. Each value is an
interval, or a pair of flags for "surely true" and "possibly true", that contains the live value and the value for each
possible reading in place of a gap. [Gaps](guide_rules.md#gaps) gives the rule and an example.

---

## 2. Three-Valued Logic (`TriBool`) and the Pair `(is_true, is_false)`

### Why two-valued tensor checks break on real telemetry

Standard floating-point comparisons silently misclassify dropped frames and missing sensor values (`NaN`):

- In IEEE-754 arithmetic, `NaN <= 12.0` evaluates to `False`. An unguarded negation `~(force <= 12.0)` flips an unreadable sensor into `True`, producing a false violation or — inside negated obligations — a **false pass**.
- Representing unknown telemetry as Python `None` leads to silent falsy coercion (`if ok:` treats `None` as `False` instead of unknown evidence).

`retriever.types.TriBool` makes three-valued logic (`TRUE`, `FALSE`, `UNKNOWN`) explicit and fail-closed:

- Operators `&`, `|`, `~`, and `>>` (implication) use three-valued logic. `FALSE & UNKNOWN -> FALSE`, `TRUE | UNKNOWN -> TRUE`, `~UNKNOWN -> UNKNOWN`, and `FALSE >> UNKNOWN -> TRUE`.
- `bool(value)` **fails closed** by raising `TypeError` whenever truth is `UNKNOWN` (and on vectorized `TruthArray` objects), preventing an unverified check from quietly passing an `if` guard.

### Why `(is_true, is_false)` and not `(value, is_known)`

`TruthArray` stores one `int8` code for each time, 1, 0 or -1. Its masks `is_true` and `is_false` are never both true. `TriBool.from_pair(True, True)` raises `ValueError`, and `TruthArray.from_masks` makes such an entry `UNKNOWN`:

| Logical State | `(is_true, is_false)` | Meaning |
|---|---|---|
| `TriBool.TRUE` | `(True, False)` | Measured evidence proves the condition holds |
| `TriBool.FALSE` | `(False, True)` | Measured evidence proves the condition failed |
| `TriBool.UNKNOWN` | `(False, False)` | Missing or masked reading; neither confirmed nor refuted |

1. **No branches in a scan:** Negation swaps the two masks. `always` is a prefix minimum and `eventually` a prefix maximum, once for "surely true" and once for "possibly true".
2. **Symbolic planning:** Two positive fluents, `(known_true p)` and `(known_false p)`, give the same representation without negative preconditions.

### Comparison with existing mask patterns

| Mechanism | Three-valued operators (`~`, `&`, `\|`, `>>`) | Fail-closed Python `bool()` | Vectorized NumPy / PyTorch / JAX | Symmetric dual representation |
|---|---|---|---|---|
| Python `bool` / `None` | Manual helpers | No (`bool(None)` is `False`) | No | Asymmetric |
| `numpy.ma.MaskedArray` | Partial (masks leak across ops) | Masked values can coerce | CPU NumPy only | Value + mask |
| `torch.masked.MaskedTensor` | Mask propagation only | Raises outside masked ops | PyTorch only | Value + mask |
| Plain float `NaN` masks | Unsafe (`NaN` flips under `~`) | Silently `False` | Manual per op | Breaks under negation |
| **`TriBool` / `TruthArray`** | **Exact `&`, `\|`, `~`, `>>`** | **Yes (`TypeError` on `UNKNOWN`)** | **Yes (`numpy`, `torch`, `jax`)** | **Yes (`(is_true, is_false)`)** |

---

## 3. Array backends and optional dependencies

The `ArrayBackend` and `ArrayOps` interfaces live in `retriever.temporal.backends`.

- **NumPy** is the default CPU evaluator. It validates clocks and reports each lane's verdict, violation tick, rule, robot and stage.
- **`torch` (optional `cpu` / `cuda`):** Runs dense temporal rules on PyTorch tensors and compiles heterogeneous multi-task `StageAutomaton` state machines via `CompiledSpecTable` (with C++ and optional CUDA fused kernels when available).
- **`jax` (optional `>= 0.10.2`, `jax:cpu` / `jax:gpu`):** Compiles dense temporal specs and `CompiledSpecTable` scans under `jax.jit` (XLA operator fusion, `jax.vmap`, and zero host transfers during device execution).
