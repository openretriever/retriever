---
title: Streams as Values
description: "Compute with Stream (Behavior and EventStream) directly: operators at one time, missing values, sampling schedules, the time-aware fold and memory methods."
---

This guide explains how to compute with streams directly: operators at one time, indexing and reductions, missing values, sampling schedules, the time-aware fold, the memory methods built on it, and static `dtype` / `shape` metadata.

`Stream[T]` is the common type for values indexed by time. It has two kinds:

- **`Behavior[T]`**: a value over time, defined at every time. `b.at(t)` returns its value at time `t` (`None`, or masked elements, when missing).
- **`EventStream[T]`**: a sequence of timestamped events `(timestamp, value)`. `TimedBuffer` is an `EventStream` that is also a plain Python list.

For how ports, adapters and clocks use these ideas inside a Pipeline, see [Time and Sync](/concepts/time-and-sync/).

---

## 1. TL;DR Mental Model

- A **`Behavior[T]`** is a value over time. `b.at(t)` returns its value at time `t`.
- An **`EventStream[T]`** is a sequence of timestamped events `(timestamp, value)`.
- **Ordinary operators act at one time.** `(a + b).at(t)` is `a.at(t) + b.at(t)` for two Behaviors. `EventStream (+) Behavior` gives an `EventStream`: the Behavior is sampled at each event time. Two `EventStream`s cannot be combined directly (`TypeError`); convert one with `.hold(initial=...)`, or align them with `.combine_latest(...)` or `.merge(...)`.
- **Memory comes from one time-aware fold.** `scan` folds a behavior over its **sampling schedule**; `prev`, `held_for`, `accumulated_when` and the other memory methods are a few lines on top of it.
- **Missing is a value.** A missing scalar is `None`; missing array elements are masked elements of a `numpy.ma.MaskedArray`. Boolean operators use three-valued logic.

```python
import retriever
from retriever import Behavior, EventStream, Stream
```

`retriever.stream(value, *, times=None, initial=None, kind="auto", dtype=None, shape=None)` makes any `Stream` (`dtype` and `shape`: section 10):

- a `Behavior` or an `EventStream` (including a `TimedBuffer`): returned as it is; with `kind="behavior"` an `EventStream` is held, `Behavior.hold(initial, ev)`
- a callable `fn(t)`: `Behavior(fn)`
- `values` with `times=...`: `Behavior.sampled(times, values, initial=initial)`, or an `EventStream` with `kind="events"`
- a sorted list of `(t, v)` pairs with `kind="events"`: an `EventStream`
- anything else (number, array, list): `Behavior.constant(value)`

The default `kind="auto"` never guesses events from plain data. A list of `(t, v)` tuples is a constant unless you pass `kind="events"`.

Two factories make one kind each, with the same rules and the same `dtype=` / `shape=` checks:

| Factory | Makes |
|---|---|
| `retriever.stream(value, *, times=None, initial=None, kind="auto", dtype=None, shape=None)` | a `Behavior` or an `EventStream`, as listed above |
| `retriever.behavior(value, *, times=None, initial=None, dtype=None, shape=None)` | a `Behavior`: `stream(value, kind="behavior", ...)`; an `EventStream` is held with `initial` |
| `retriever.event_stream(value, *, times=None, dtype=None, shape=None)` | an `EventStream`: `(t, v)` pairs in time order, or one event per `(time, value)` with `times=`; an `EventStream` is returned as it is |

```python
import numpy as np

retriever.behavior(np.array([1.0, 2.0])).at(5.0)        # array([1., 2.]): a constant
door = retriever.event_stream([(0.0, "closed"), (2.0, "open")])
retriever.behavior(door, initial="unknown").at(-1.0)    # 'unknown'
retriever.behavior(door).at(3.0)                         # 'open'

flags = retriever.event_stream([False, True, True], times=[0.0, 1.0, 2.0])
flags.events()        # [(0.0, False), (1.0, True), (2.0, True)]: one event per value, not edges
retriever.behavior([False, True, True], times=[0.0, 1.0, 2.0]).rising().events()   # [(1.0, True)]

retriever.event_stream([(1.0, "a"), (0.0, "b")])   # ValueError: event_stream(): times must be sorted in non-decreasing order
retriever.event_stream(5)                          # TypeError: event_stream(): expected (timestamp, value) pairs in time order, ...
```

Operators of a `Behavior` are typed for type checkers: with a Behavior, number, numpy value, list or tuple the result is a `Behavior` (so `(b >= 180.0).held_for(120.0)` type-checks), and with an `EventStream` it is an `EventStream`.

`Stream`, `Behavior` and `EventStream` are also available from `retriever.flow.types` and `retriever.rt`. Operators, reductions and memory methods need numpy; it is imported on first use.

---

## 2. Making Behaviors

| Constructor | Value at `t` | Sampling schedule |
|---|---|---|
| `Behavior.constant(v)` | `v` | none |
| `Behavior.time()` | `t` | none |
| `Behavior.hold(initial, stream)` | value of the last event with timestamp `<= t`, else `initial` | the stream's event timestamps |
| `Behavior.sampled(times, values, initial=None)` | `values[k]` for the last `k` with `times[k] <= t`, else `initial` | `times` |
| `stream.fold(initial, fn)`, `stream.fold_timed(initial, fn)` | fold over events with timestamp `<= t` (section 7) | the stream's event timestamps |
| `Behavior(fn)` | `fn(t)` | none |
| `retriever.behavior(value, times=None, initial=None)`, `retriever.stream(value, kind="behavior", ...)` | one of the rows above, chosen by the argument | as for that row |

The examples below use one stream of temperature readings:

```python
import retriever
from retriever import Behavior
from retriever.flow.types import TimedBuffer

readings = TimedBuffer([(0.0, 18.0), (1.0, 21.0), (2.0, 23.0), (4.0, 19.0)])
temp = retriever.stream(readings, kind="behavior")   # Behavior.hold(None, readings); schedule: 0.0, 1.0, 2.0, 4.0
warm = temp > 20.0                     # same schedule

temp.at(1.5)    # 21.0
warm.at(2.0)    # True
temp.at(-1.0)   # None: before the first reading
```

### A sampled time series

`Behavior.sampled(times, values, initial=None)` makes a Behavior from arrays that were recorded together, such as a log with one row per time step.

- `times` is a sorted 1-D sequence. `values` is an array or a sequence with the same leading length, so `values[k]` can itself be an array (one row of a 2-D array).
- The value at `t` is `values[k]` for the last `k` with `times[k] <= t`. Among equal times the last sample wins. Before the first time the value is `initial`.
- Sampling uses a binary search over `times`.
- The schedule is `times`. Behaviors built from the same `times` object share one schedule, so memory methods work on expressions that combine them. Behaviors built from two different objects with equal times do not share a schedule.
- Missing samples follow section 5: a `None` element of a sequence, or a masked element of a `numpy.ma.MaskedArray`.

```python
import numpy as np

t = np.array([0.0, 0.5, 1.0, 1.5])
speed = Behavior.sampled(t, [0.00, 0.30, 0.10, 0.05])
lamps = Behavior.sampled(t, np.array([[0, 0], [1, 0], [1, 1], [1, 1]], dtype=bool))

speed.at(0.7)                    # 0.3
lamps.at(1.2)                    # array([ True,  True])
calm = (speed < 0.2) & lamps.all()   # same schedule: t
calm.held_for(0.5).at(1.5)       # True: calm at 1.0 and 1.5
```

---

## 3. Operators at One Time

Each operator on a Behavior returns a new `Behavior`. Plain numbers and numpy arrays on either side are lifted to constants.

| Kind | Operators |
|---|---|
| Arithmetic | `+ - * /`, unary `-`, `abs(b)` (with reflected forms: `1 - b`, `arr * b`) |
| Comparison | `< <= > >= == !=`, returning a Behavior of `bool` or of a bool array |
| Boolean | `& \| ~` (three-valued, section 5) |

```python
offset = temp - 20.0          # Behavior of floats
in_band = (temp >= 19.0) & (temp <= 22.0)
in_band.at(1.0)               # True
in_band.at(2.0)               # False
```

Rules:
- `&` and `|` bind tighter than comparisons in Python. Write `(a > 1) & (b < 2)`, with parentheses.
- **Breaking changes from earlier `Behavior` / `EventStream` dataclasses:**
  - `Behavior` is no longer a value-equality dataclass. `==`, `!=`, `<`, `<=`, `>`, and `>=` build stream expressions (`Behavior`, or `EventStream` when combined with an `EventStream`) rather than returning `bool`.
  - `Behavior` hashes by object identity (`object.__hash__`), so a `Behavior` can be a `dict` key or `set` member. A list search (`b in items`, `items.index(b)`, `items.remove(b)`) raises `TypeError` as soon as Python compares `b` with another `Behavior` (identity matches first if `b` precedes any other `Behavior`); use a `dict`, a `set`, or `any(x is b for x in items)`.
  - A `Behavior` has no single truth value and is not iterable: `bool(b)`, `if b:`, `b and c`, `not b`, and `iter(b)` raise `TypeError`. Use `&`, `|`, `~`, or sample with `.at(t)`. (`Behavior(fn)`, `.at(t)`, and `.sample(t)` are unchanged.)
  - A lazy `EventStream` has no single truth value either: `bool(stream)` raises `TypeError`, so `if b == stream:` raises instead of always taking the branch. Check `stream.events()` (a `TimedBuffer` list) instead.
- Scalars follow Python semantics (`1 / 0` raises `ZeroDivisionError`); a numpy scalar operand is converted to a Python number first. Arrays follow numpy semantics.
- When the other operand is a `numpy.ma.MaskedArray`, put the Behavior on the left of a comparison.
- An `EventStream` with a Behavior or a plain value gives an `EventStream` with one result per event for arithmetic, comparisons (`<`, `<=`, `>`, `>=`), and `&`/`|`. Because `EventStream` keeps dataclass equality when it is on the left of `==`/`!=`, use `.eq(x)` / `.ne(x)` for per-event equality.
- A `TimedBuffer` keeps plain list operators: `buf + other_list` concatenates, `buf * 2` repeats, `buf < other` compares lists, and numpy treats it as a sequence. Only a Behavior (or lazy `EventStream`) operand gives per-event results (`buf + behavior`). For per-event arithmetic with a plain value, use `buf.map(lambda v: v + 1)`. As for a list, unary `-buf`, `abs(buf)` and `~buf` raise `TypeError` (use `buf.map(lambda v: -v)`), and `if buf:` is false only for an empty buffer.

---

## 4. Indexing, Masks and Reductions

`b[key]` indexes the value at each time: an int, a slice, a dict key, or an index array. A tuple key of ints, slices and `...` (`b[:, 0:3]`, `b[..., 2]`) is passed to numpy indexing as it is. A Behavior key is sampled at the same time. A boolean array key is a **mask**: the result at `t` is the value at `t` filtered by the mask at `t`, so its length can change over time.

```python
import numpy as np

zones = Behavior.constant(np.array([18.5, 21.0, 24.5]))
hot = zones[zones > 20.0]
hot.at(0.0)          # array([21. , 24.5])
hot.sum().at(0.0)    # 45.5
```

Reductions act over the item axis (axis 0; pass `axis=` to change it). A scalar counts as one item.

| Method | Result | Empty array |
|---|---|---|
| `all()` | True when every element is True | `True` |
| `any()` | True when some element is True | `False` |
| `sum()` | sum | `0` |
| `max()`, `min()` | maximum, minimum | `nan` |
| `mean()` | mean | `nan` (no warning) |
| `norm()` | Euclidean norm | `0.0` |

Other value methods:

- `between(lo, hi, tol=0.0)` is `(x >= lo - tol) & (x <= hi + tol)`. A `None` bound is open.
- `Behavior.stack(items, *, shape=None, missing="none")` takes a sequence or a dict of Behaviors and stacks their values on a new first axis in that order (dict insertion order): scalars give a 1-D array, arrays of one shape `S` give shape `(len(items),) + S`. Pass `shape=S` (an int or a tuple of ints; numpy integers work) when all items may be missing (e.g. before the first kept frame) to preserve shape `(len(items),) + S` as a fully masked array instead of collapsing to 1-D (without `shape`, the items' static shape is used when it is known, section 10); pass `missing="any"` to return `None` when any item has a missing/masked/NaN element. Unequal shapes raise `ValueError`.
- `single()` is the one element (or row) of an array whose first axis has length exactly one, else missing; `b[mask].single()` is "the one selected item, or missing unless exactly one".
- `clip(lo=None, hi=None)`, `maximum(other)` and `minimum(other)` are elementwise and follow the arithmetic missing rule (a `None` bound of `clip` is open).

```python
checks = {"warm": temp > 20.0, "not_hot": temp < 25.0}
ok = Behavior.stack(checks).all()
ok.at(0.0)    # False
ok.at(2.0)    # True
```

### Your own function: `apply` (and how it differs from `map`)

`b.apply(fn, *others, pass_missing=False, missing="none", dtype=None, shape=None)` is `fn(b.at(t), *(o.at(t) for o in others))` at each time, like `lift2`, but the result records its operands in `expr` (operation `"apply"`, with `fn` kept as a parameter), so the expression can still be inspected below it (for example by `sources()` and `step_program`). `others` may be Behaviors or plain values. If any operand value is wholly missing (`None`), the result is missing and `fn` is not called (`missing="none"`, the default; an array with some masked elements is passed as it is; NaN is missing, so `fn` gets a NaN scalar as `None` and NaN array elements as masked elements). With `missing="any"`, an operand with any masked or NaN element also makes the result missing. Note that `numpy.ma` reductions inside `fn` (`a.sum()`, `np.mean(a)`) skip masked elements: `Behavior.constant(np.array([1.0, np.nan])).apply(np.mean)` is `1.0`, while `.mean()` is missing. Use `missing="any"` when one missing element should make the result missing. With `pass_missing=True`, `fn` gets every value, including `None`. The schedule follows the pointwise rule (section 6).

The `map` methods on `Behavior` and `EventStream` pass raw values to `fn`, including `None` and unmasked `NaN`. They produce opaque nodes (`expr=None`) that `step_program` and `sources()` cannot inspect. Use operators and `apply(...)` for the NaN missing-value rule, source tracking, and per-step compilation. Both event folds also pass raw event values and record an expression node.

```python
fahrenheit = temp.apply(lambda c: c * 9 / 5 + 32)
fahrenheit.at(1.0)                                     # 69.8
fahrenheit.expr.op, fahrenheit.expr.operands[0] is temp  # ('apply', True)
fahrenheit.at(-1.0)                                    # None: temp is missing there
```

---

## 5. Missing Values

Retriever uses `None` to mean "no signal". Behaviors keep that convention:

- A missing scalar is `None`.
- Missing elements of an array are masked elements of a `numpy.ma.MaskedArray`. A list with `None` elements becomes a masked array.
- NaN is missing everywhere in operators, `apply`, and `scan`. Every operator reads a NaN scalar as `None` and a NaN array element as a masked element, so `(nan & True)` is missing and `nan < 1.0` is missing, not False. `.at(t)` of the raw source stream itself still returns the NaN unless ingested through `Storage` (which masks NaNs) or passed through operators, `apply`, or `scan`; `Behavior.map(fn)` passes raw values (including `NaN`) directly.

| Operation | Rule |
|---|---|
| Arithmetic, comparisons, `between` | missing in, missing out (elementwise) |
| `a & b` | False if either side is False; True if both are True; else missing |
| `a \| b` | True if either side is True; False if both are False; else missing |
| `~a` | missing stays missing |
| `all()` | False if any element is False; else missing if any is missing; else True |
| `any()` | True if any element is True; else missing if any is missing; else False |
| `sum`, `max`, `min`, `mean`, `norm` | missing if any element is missing |
| Indexing | missing value, missing key, or a mask with a missing element gives missing |

```python
unknown = Behavior.constant(None)
(unknown & False).at(0.0)        # False
(unknown & True).at(0.0)         # None
(unknown | True).at(0.0)         # True
```

- `is_set()` is elementwise "not missing and not NaN". `is_missing()` is its complement.
- `default(value)` replaces missing elements (where `is_missing()` is True) with `value`. With known `dtype` and `shape`, the fill is cast and broadcast to them (section 10).

---

## 6. Sampling Schedules

Memory needs to know when to sample. A Behavior's **sampling schedule** (`b.schedule`) is a zero-argument callable that returns sorted times, or `None` when the Behavior has no schedule.

- `Behavior.hold(initial, stream)`, `stream.fold(...)`, and `stream.fold_timed(...)` take the schedule from the stream's event timestamps. The schedule grows when the stream's buffer grows.
- `Behavior.sampled(times, values)` takes the schedule `times`. Two sampled Behaviors share it when they were built from the same `times` object.
- `Behavior.constant` and `Behavior.time()` have no schedule.
- Pointwise operations (operators, indexing, reductions, `between`, `stack`, `default`, `apply`, `map`, `lift2`, ...): if every operand that has a schedule has the same schedule, the result has it; operands without a schedule are ignored. If operands have different schedules, the result has no schedule. Schedules are not merged: a merged schedule would move `prev` or a dwell to times that one operand never reported.
- `b.on(schedule)` returns the same values with an explicit schedule. `schedule` is a sequence of times, a zero-argument callable, a `Behavior` (its schedule is borrowed) or an `EventStream` (its event timestamps).

```python
door = Behavior.hold(False, TimedBuffer([(0.5, True), (3.0, False)]))
both = warm & door             # different streams: no schedule
both.schedule is None          # True
both.on(readings).held_for(1.0)   # sample at the reading times
```

Every memory method requires a schedule and raises `ValueError` that names `.on(...)` when there is none.

### Sampling at exactly equal times

A value set at time `T` is visible at `T`: `hold`, `sampled` and the schedules all take the samples with time `<= t`. Times are compared exactly, as floats, with no tolerance. A time computed another way can differ in the last bit and then read the previous sample: with samples at `0.0` and `0.8`, `b.at(0.8)` gives the second sample but `b.at(0.7 + 0.1)` (which is `0.7999999999999999`) gives the first. So build every schedule and every sampled series from the same time array, and sample at times taken from it.

---

## 7. The Time-Aware Fold

| Method | Step function | Folds over |
|---|---|---|
| `stream.fold(initial, fn)` | `fn(acc, value)` | every event with timestamp `<= t`, including equal timestamps in logged order |
| `stream.fold_timed(initial, fn)` | `fn(acc, t, value)` | every event with timestamp `<= t`, including equal timestamps in logged order |
| `b.scan(initial, fn)` | `fn(acc, t, dt, value)` | each scheduled time `<= t` (equal times once), `value = b.at(t)` |

`dt` is the time since the previous scheduled time, `0.0` at the first. Before the first event or scheduled time the value is `initial`. Like `apply`, `scan` passes `None` for a missing or NaN scalar and masks NaN array elements. Both event folds pass each event value as logged. Between scheduled times the value is the one after the last scheduled time `<= t`.

```python
energy = temp.scan(0.0, lambda acc, t, dt, v: acc + v * dt)
energy.at(1.0)    # 21.0  (0.0 + 21.0 * 1.0)
energy.at(4.0)    # 82.0  (21.0 + 23.0 * 1.0 + 19.0 * 2.0)
```

`step_program` supports `fold` with custom binary callbacks on NumPy. Torch lowers `operator.add`, `max`, `min`, `numpy.add`, `numpy.maximum`, and `numpy.minimum` through `fold`. Use the NumPy extrema for elementwise operations on arrays. `fold_timed` supports direct sampling with `.at(t)`. Unsupported fold nodes raise `StepCompileError` with the node key.

`fold`, `fold_timed`, and `scan` keep an incremental cache.

- Sampling at non-decreasing times folds each event or scheduled time once (amortized O(1) fold steps per time). Each step also samples the Behavior, so its cost adds to this; `Behavior.hold` and `Behavior.sampled` sample with a binary search over the timestamps.
- Sampling earlier than the last folded time restarts the fold from the first time.
- The cache stays correct when the buffer grows between samples, and restarts if the already-folded part of the buffer changed.
- So sampling in order and sampling directly at a late time give the same value.
- Both event folds require non-decreasing timestamps and raise `ValueError` on a decrease.

---

## 8. Memory Methods

Each memory method is a fold over the sampling schedule. Before the first scheduled time it returns its declared initial value, else `None`. The examples use `temp` and `warm` from section 2 (schedule `0.0, 1.0, 2.0, 4.0`; `warm` is False, True, True, False).

### Equal timestamps and the time before the first sample

`Behavior.hold` and `Behavior.sampled` give the last of several values stamped at the same time. Memory methods sample each distinct scheduled time once, so a time that appears twice in a schedule is one step, and the value sampled there is the last value stamped at that time.

| Method | Equal timestamps | Before the first event or scheduled time |
|---|---|---|
| `on(schedule)` | values are unchanged; a repeated time in the schedule is folded once by memory methods | values are unchanged |
| `stream.fold(initial, fn)`, `stream.fold_timed(initial, fn)` | every event is folded in logged order | `initial` |
| `prev(initial)` | the value at the previous distinct scheduled time | `initial` |
| `frozen_after(T)` | sampled at `origin + T` exactly, so an event stamped at that time is seen | whatever the Behavior gives there (for `hold`, its `initial`) |
| `captured_at(T, origin, eps)` | the first distinct scheduled time at or after `origin + T - eps`; the last value stamped there | `None` until that time |
| `last_when(gate, initial)` | one step; the last value stamped at that time | `initial` until the first time the gate is True |
| `accumulated_when()` | one step; a repeated time adds `dt = 0` once | `None`; the first scheduled time adds 0 |
| `held_time()` | one step | `None`; the first True sample gives 0.0 |
| `held_for(d, eps)` | one step | `None`; the first True sample is True only if `d - eps <= 0` |
| `latch()` | one step; set wins over reset | `None`; False at the first scheduled time unless the value is True |
| `running_max()`, `running_min()` | one step | `None` (also until the first non-missing sample) |
| `rising()` | one step | no events; a True first scheduled sample is an edge |

### `prev(initial=None)`
The value at the previous scheduled time; `initial` at the first.

```python
before = temp.prev()
before.at(0.0)    # None: no earlier sample
before.at(1.0)    # 18.0
before.at(2.5)    # 21.0
```

### `frozen_after(T, origin=0.0)`
The value at `min(t, origin + T)`, sampled from the Behavior at that exact time. `T` is relative to the run's reset origin. No fold; no schedule needed.

```python
early_temp = temp.frozen_after(1.5)
early_temp.at(0.5)    # 18.0
early_temp.at(1.5)    # 21.0
early_temp.at(4.0)    # 21.0  (the value at 1.5, not 19.0)
```

### `captured_at(T, origin=0.0, eps=0.0, *, skip_missing=False)`
Missing before the first scheduled time `s >= origin + T - eps`, then the value at `s`, kept. `frozen_after` gives the value at `origin + T` itself; `captured_at` waits for the first scheduled sample at or after it. Pass `skip_missing=True` to skip wholly missing samples and capture the first scheduled time `>= origin + T - eps` whose value is present. Wholly missing follows `is_missing()`: `None`, a NaN scalar, or an array whose every element is masked or NaN.

In a Torch step program, the capture slot keeps one dtype and shape. Later row captures cast to that dtype. With `skip_missing=True`, a column passed as `None` leaves the slot unset. Keep the dtype and shape consistent across wholly masked tensor ticks so the device can evaluate the masks without synchronizing.

```python
first_after = temp.captured_at(1.5)
first_after.at(1.0)    # None: no scheduled time >= 1.5 yet
first_after.at(2.0)    # 23.0 (the reading at 2.0)
first_after.at(4.0)    # 23.0
```

### `last_when(gate, initial=None)`
Sample and hold: the value at the last scheduled time at which the scalar bool `gate` (same schedule) was True; `initial` before the first such time. A False or missing gate does not sample.

```python
last_warm = temp.last_when(warm)
last_warm.at(0.0)    # None: not warm yet
last_warm.at(2.0)    # 23.0
last_warm.at(4.0)    # 23.0 (not warm at 4.0: the value is kept)
```

### `running_max()`, `running_min()`
Elementwise maximum or minimum over the scheduled samples `<= t`. Missing samples are ignored.

```python
peak = temp.running_max()
peak.at(1.0)               # 21.0
peak.at(4.0)               # 23.0
temp.running_min().at(4.0) # 18.0
```

### `latch(reset=None)`
For a bool Behavior: True from the first scheduled time where it is True. `reset` (same schedule) clears it; when set and reset are both True at one time, set wins. Missing does not set; a missing reset does not clear.

```python
was_warm = warm.latch()
was_warm.at(0.0)    # False
was_warm.at(1.0)    # True
was_warm.at(4.0)    # True
```

### `accumulated_when(reset=None)`
For a bool Behavior (a gate): seconds accumulated while it is True. At each scheduled time, reset to 0 first if `reset` is True, then add `dt` if the gate is True at this time. The first scheduled time adds 0; a missing gate adds nothing.

```python
warm_s = warm.accumulated_when()
warm_s.at(1.0)    # 1.0
warm_s.at(2.0)    # 2.0
warm_s.at(4.0)    # 2.0  (False at 4.0: the gap 2.0 -> 4.0 adds nothing)
```

### `held_time()`
For a bool Behavior: seconds it has been True in the current unbroken run, at each scheduled time. The first True sample of a run gives 0.0; a False or missing sample ends the run and gives 0.0.

```python
warm_for = warm.held_time()
warm_for.at(1.0)    # 0.0: the run starts at 1.0
warm_for.at(2.5)    # 1.0: True since 1.0 (the value at 2.0)
warm_for.at(4.0)    # 0.0: False ends the run
```

### `held_for(d, eps=0.0)`
For a bool Behavior: True at scheduled time `t` when it has been True at every scheduled time since some scheduled time `s` with `t - s >= d - eps`. It is `held_time() >= d - eps`, and False where the value is False or missing (this matters only when `d - eps <= 0`). A False or missing sample ends the run.

```python
steady = warm.held_for(1.0)
steady.at(1.0)    # False: the run started at 1.0
steady.at(2.0)    # True: True since 1.0
steady.at(4.0)    # False
```

### `rising()`
For a scalar bool Behavior: an `EventStream` with one event `(s, True)` at each scheduled time `s` where the value is True and the previous sample was False, missing, or absent.

```python
warmed = warm.rising()
list(warmed.events())       # [(1.0, True)]
door.rising().events()[0]   # (0.5, True)
len(door.rising().events()) # 1
```

### `always(expr)`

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

### `sequence(*stages)`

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

## 9. Sampling with `at(t)`

- `b.at(t)` (and `b.sample(t)`) is the meaning of a Behavior. Every method above is defined by its value at each `t`.
- Values come from the data in the streams at sample time. A Behavior built from a growing buffer gives later values once later events arrive.
- A Stream is not a Flow and is not connected in a Pipeline. To use one inside a Flow, sample it in `step()` at the step time.
- **A read at time `t` sees only events stamped at or before `t`.** Every constructor and method above keeps this rule, except the wall-clock methods listed below and `Behavior(fn)` with a function that looks ahead. `rising().events()` lists every edge in the current buffer; read it at `t` with `hold` or `within`. A compiled or live execution of the same expression must keep it too.

### Reads and the Pipeline read adapters

| Read at `t` | Read adapter or sync policy | Notes |
|---|---|---|
| `Behavior.hold(initial, stream)`, `Behavior.sampled(times, values)`, `stream.latest(now=t)` | `Latest` | the last value stamped at or before `t`; equal timestamps: the last inserted wins in both. Before the first event `Latest` raises `IndexError`; `hold` and `sampled` return `initial` |
| none | `Hold` | `Hold` samples the newest visible event and keeps debounce state across calls. A rewind clears a cached value stamped after the new read time. |
| none (`stream.within(duration=W, now=t)` gives the same events) | `Window` | `Window` aggregates the events stamped in `[t - W, t]`; when there are none it falls back to the newest event stamped at or before `t` |
| `stream.within(duration=d, now=t)`; `stream.fold_timed` folds over all events at or before `t` | `Events` | with `duration`, `Events` returns the events in `[t - d, t]`; without it, all retained events stamped at or before `t` |
| none | `Exact` | Samples the newest event in `[t - tolerance, t]`. |
| none | `Linear` | Holds the newest visible value at an explicit read time. |
| none | `Chunking` | Samples an item from the newest chunk stamped at or before `t`. |

### Methods that use wall-clock time or call history

These existing methods do not depend only on `t` and the stream contents. Deterministic programs should not use them:

| Method | What it depends on |
|---|---|
| `Behavior.filter_map(fn)` | samples at wall-clock `time.time()`, ignores `t`, keeps 60 s of history |
| `Behavior.sample_at_rate(hz)` | caches the last value; the result depends on earlier calls |
| `EventStream.periodic(period, fn)` | event times come from wall-clock `time.time()` |
| `Behavior.until(stream, default)` | returns `default` only within 1 ms after an event, then the original value |

---

## 10. dtype and shape

Like a tensor, every `Stream` has static metadata for one sample value:

- `s.dtype`: a numpy dtype, or `None` when unknown.
- `s.shape`: the shape of one sample, `()` for a scalar, or `None` when unknown.

Metadata is computed when the stream is built. It is never found by sampling the stream.

```python
import numpy as np

t = np.array([0.0, 0.5, 1.0])
joints = Behavior.sampled(t, np.zeros((3, 36), dtype=np.float32))
joints.dtype, joints.shape          # float32, (36,)
repr(joints)                        # Behavior(sample=<function ...>, dtype=float32, shape=(36,))

(joints * 2.0).dtype                # float32: a Python number does not widen it
(joints[:6].norm() > 1.0).shape     # ()
Behavior.stack([joints, joints]).shape   # (2, 36)
joints.sum().expr.dtype, joints.sum().expr.shape   # float32, (): expression nodes carry it too
```

### The rule

The metadata describes what `s.at(t)` returns. Where it cannot, it is `None`.

- An array sample is a numpy array: `np.asarray(v).dtype == s.dtype` and `v.shape == s.shape`.
- A scalar sample (`s.shape == ()`) is a Python number, as it always was. Its type is the dtype's kind: `bool` for bool, `int` for int and uint, `float` for float, `complex` for complex. Its value is a value of the dtype: `np.asarray(v, s.dtype).item() == v`. So a scalar from a float32 series is a Python float, and its dtype is float32. (A constant made from a numpy scalar returns that numpy scalar, which has exactly `s.dtype`.)
- A missing sample (`None`) agrees with any metadata.

```python
speed = Behavior.sampled(t, np.array([0.5, 1.5, 2.5], dtype=np.float32))
speed.dtype, speed.shape            # float32, ()
speed.at(0.0)                       # 0.5, a Python float
```

### Scalars are weak

Every operator turns a scalar operand into a Python number before it runs (a numpy scalar too). So a scalar is "weak", as in numpy 2 (NEP 50) and close to the torch rule for 0-d tensors:

- Arithmetic on scalars only is Python arithmetic. The result has the dtype that numpy gives the Python result: int64, float64, complex128 or bool. int8 values do not wrap.
- A scalar combined with an array follows the numpy rule for a Python scalar. An array of the same kind or a higher kind keeps its dtype (bool < int < float < complex).

```python
i8 = Behavior.sampled(t, np.array([100, 120, -100], dtype=np.int8))
(i8 + i8).dtype, (i8 + i8).at(0.0)        # int64, 200
u8 = Behavior.sampled(t, np.array([1, 2, 3], dtype=np.uint8))
(-u8).dtype, (-u8).at(0.0)                # int64, -1
flag = Behavior.sampled(t, np.array([True, False, True]))
(flag + flag).dtype, (flag + flag).at(0.0)   # int64, 2

counts = Behavior.sampled(t, np.ones((3, 4), dtype=np.int8))
(i8 + counts).dtype                       # int8: the array keeps its dtype
(joints * flag).dtype                     # float32
(counts * speed).dtype                    # float64: a float scalar with an int array
(joints * np.float64(2.0)).dtype          # float32: a numpy scalar is weak too
```

numpy before 2.0 casts a Python scalar by its value ("value-based casting"): there, a float32 array times `1e300` is float64. A scalar Behavior can hold any value of its dtype, so on numpy < 2 the metadata is `None` when the result dtype could depend on the value. A constant's value is known, so its metadata is exact on every numpy version.

```python
f64 = Behavior.sampled(t, np.array([1.5, 2.5, 3.5]))
(f64 * joints).dtype                      # float32 on numpy >= 2; None on numpy 1.26
(f64 * joints).at(0.0).dtype              # float32
big = Behavior.sampled(t, np.array([1e300, 1.0, 1.0]))
(big * joints).at(0.0).dtype              # float64 on numpy 1.26: the reason for None
```

Scalar-only int results that leave the int64 range raise. Python ints do not wrap, so `+`, `-`, `*`, unary `-`, `abs`, `maximum`, `minimum` or `clip` on scalar ints can give a value outside the int64 range that the metadata reports. Only int64 or uint64 inputs can reach it. Sampling such a value raises `OverflowError`, which names the operation, the value and the dtype; the value is never returned, so the metadata is never wrong. Results in the int64 range are unchanged. To compute with larger values, convert to float first (`x * 1.0`).

```python
u64 = Behavior.sampled(t, np.array([2**64 - 1, 7, 1], dtype=np.uint64))
(u64 + 1).dtype, (u64 + 1).at(0.5)        # int64, 8
(u64 + 1).at(0.0)                         # OverflowError: 'add': the scalar int result 18446744073709551616 does not fit the reported dtype int64 ...
(u64 * 1.0 + 1).at(0.0)                   # 1.8446744073709552e+19
```

`maximum`, `minimum`, `clip`, `running_max` and `running_min` compare two scalar int samples as Python ints (numpy scalar samples included), so a uint64 sample above the int64 range never makes an in-range result a float. `running_max` and `running_min` also compare a scalar int with a scalar float by exact value. The result is a float, unless a float cannot hold the int. Then it stays an int, for example `2**53 + 1`. A Python int outside the int64 range has unknown metadata (`Behavior.constant(2**70).dtype` is `None`), so arithmetic with it is not checked. Combined with a float or complex array, an int outside the int64 and uint64 ranges is a weak scalar: it takes the array's dtype (it never makes an object array).

### Values that are cast, and values that are not

Three operations convert values so that every sample matches the metadata, as tensors do:

- `Behavior.stack(items)` casts to the items' common dtype (`np.result_type`). Two float32 scalar Behaviors give a float32 array, although each sample is a Python float. When every item is missing, the masked result has rows of the items' shape.
- `b.default(fill)` casts the fill to `b.dtype` when the fill holds in it and its kind is not higher (`0` becomes `0.0` on a float stream). An array fill promotes with numpy (a float32 value with a float64 fill gives float64). When the whole array value is missing, the result is the fill broadcast to `b.shape`. Otherwise (for example `0.5` on an int stream) the fill is returned as it is, and the dtype is `None`.
- `latch()`, `held_for()`, `held_time()` and `accumulated_when()` with an array gate give an array of the gate's shape (broadcast with the reset's shape), also before the gate's first non-missing sample. A reset of shape `(1,)` with a gate of shape `(2,)` gives shape `(2,)`.
- `running_max()` and `running_min()` over samples that mix scalars and arrays treat a scalar as weak: it takes the array's dtype when it holds in it, so float32 samples give a float32 result.

```python
Behavior.stack([speed, speed]).at(0.0)    # array([0.5, 0.5], dtype=float32)
late = Behavior.sampled(t, np.ones((3, 3), dtype=np.float32))
late.default(0).at(-1.0)                  # array([0., 0., 0.], dtype=float32)
f64.default(0).at(-1.0)                   # 0.0, a Python float
ints = Behavior.sampled(t, np.array([1, 2, 3]))
ints.default(0.5).dtype, ints.default(0.5).at(-1.0)   # None, 0.5
```

Other values are returned as they are. So a part that such a value could break is `None`:

- An `initial` (in `sampled`, `hold`, `prev`, `last_when`) keeps the dtype only when it agrees with it. `0.0` agrees with float32. `0` (a Python int) and `0.1` (not a float32 value) do not.
- The rows of a list are returned as they are. So `Behavior.sampled(t, [1, 2.0, 3])` has dtype `None` (row 0 is an int), and `Behavior.constant([1.0, None])` has dtype `None` (`np.asarray` gives an object array).
- An int or slice key returns the elements of a list or tuple value as they are. So a list or tuple whose elements have more than one type has dtype `None` (in a constant, an event value or an `initial`): `Behavior.constant((1, 2.5))[0]` is the int `1`, and `Behavior.constant([[1, 2.0], [3, 4]])[-1]` is the int list `[3, 4]`. A list of one element type keeps its dtype: `Behavior.constant([1.0, 2.0])` is float64.
- A wholly missing array counts as one missing scalar. `missing | True` is the scalar `True`, and `is_set()` of a missing array is the scalar `False`. So `&` and `|` have a known shape only when all operands have the same shape, and `is_set` and `is_missing` only for scalars.

```python
Behavior.sampled(t, np.zeros(3, np.float32), initial=0.0).dtype   # float32
Behavior.sampled(t, np.zeros(3, np.float32), initial=0).dtype     # None
gates = joints > 0
(gates | True).shape, (gates | True).at(-1.0)    # None, True
joints.is_set().shape, joints.is_set().at(-1.0)  # None, False
```

### Where it is known

| Source | dtype | shape |
|---|---|---|
| `Behavior.constant(v)`, `stream(v)` | `np.asarray(v).dtype`; Python `bool`, `int`, `float` give bool, int64, float64; a list of mixed element types gives `None` | `np.asarray(v).shape` |
| `Behavior.sampled(times, values)`, `stream(values, times=...)` | `values.dtype` (masked arrays keep it); a list's rows must agree | `values.shape[1:]` |
| `stream(pairs, kind="events")`, `stream(values, times=..., kind="events")` | shared by every non-missing value, else `None` | the same rule |
| `stream(..., dtype=..., shape=...)`, `Behavior(fn, dtype=..., shape=...)` | declared | declared |
| `Behavior(fn)`, `Behavior.time()`, a `TimedBuffer`, a lazy `EventStream` | `None` | `None` |

Values that are not numeric (strings, dicts, `None`, ragged lists) give `None` for both, not `object`.

### How it propagates

- Arithmetic, `abs`, `maximum`, `minimum`, `clip`: the dtype of the result as the operation runs, with scalars weak (see above); `/` of ints is float64. Shapes broadcast (`np.broadcast_shapes`); shapes that do not broadcast give `None`.
- Comparisons give bool when the operand dtypes are known. `&`, `|`, `~`, `between`, `is_set`, `is_missing`, `all` and `any` always give bool.
- Indexing with ints, slices, `None`, `...`, tuples of these, integer arrays and a static boolean mask gives numpy's result shape. A boolean mask that is a Behavior (`b[b > 0]`) gives shape `None`: its length changes over time. On a scalar stream, a key that adds axes (`s[None]`) gives shape `None`: a Python number sample cannot be indexed, and a numpy scalar sample can.
- `sum`, `max`, `min`, `mean`, `norm`, with or without `axis`: the reduced shape and numpy's dtype (`sum` of int32 or bool is int64, `mean` of ints is float64). A complex scalar sample is a Python complex, so `norm` of a complex64 scalar stream is float64 (`abs` runs in float64); with an unknown shape it is `None`. With an unknown shape the sample may be empty, and `max`, `min` and `mean` of nothing are NaN: without an axis the dtype is kept only for a float dtype, and with an axis only for float64.
- `Behavior.stack(items, shape=S)`: `(len(items),) + S`; without `shape`, the items' common shape.
- `held_time()` and `accumulated_when()` are float64; `held_for()`, `latch()` and `rising()` are bool. Each has the gate's shape broadcast with the reset's shape (`()` for a scalar gate and reset).
- `prev`, `frozen_after`, `captured_at`, `last_when`, `running_max`, `running_min` and `on` keep the input's metadata.
- `apply(...)` and `map(...)` give `None` unless you pass `dtype=` and `shape=`. `scan`, `fold`, `fold_timed`, `lift2`, and `select` give `None`.

```python
lazy = Behavior(lambda t: np.full(3, t))
lazy.dtype, lazy.shape              # None, None
declared = retriever.stream(lambda t: np.full(3, t), dtype="float64", shape=3)
declared.dtype, declared.shape      # float64, (3,)
joints.apply(np.linalg.norm).dtype                          # None
joints.apply(np.linalg.norm, dtype="float32", shape=()).dtype   # float32
```

### What is checked

- `stream(..., dtype=, shape=)` checks the declaration once, against metadata already known for the value. A known shape must be equal, and a known dtype must be equal. A Python number may take a dtype of its own kind that holds it exactly: `stream(1.0, dtype="float32")` is accepted, `stream(1, dtype="float32")` and `stream(0.1, dtype="float32")` are not. A mismatch raises `ValueError`, e.g. `stream(np.zeros(3), shape=4)` raises `stream(): shape=(4,) does not match the value's shape (3,)`.
- Declarations and sampled values are never checked against each other. A callable declared float64 may still return anything; for a scalar declaration, return Python numbers (or numpy scalars of that dtype).
- Only `stack`, `default` and the gate memory methods above convert values.

---

## 11. Per-Step Evaluation and Columnar Storage

### Per-step evaluation (`step_program`)

For runnable examples of eager sampling, live stepping, and replay, see the [Stream Programs tutorials](https://github.com/openretriever/retriever/tree/main/examples/tutorial/i_stream_programs).

`step_program()` compiles a `Stream` expression graph into a pure causal state machine (`StepProgram`) that evaluates one tick at a time in `O(1)` per memory node, matching offline `.at(t)` semantics. Import the compiler, its state types, and `step_parity()` from `retriever.rt.step`.

A [refusal observer](/concepts/simulators/#refused-rows) covers all memory its declared Behavior reads.
A refused row updates that memory exactly as an ordinary step with the refused
columns missing. Memory outside that closure is unchanged.
Reducers receive the existing accumulator and must return their
result without mutating it. A same-time retry uses the refused row's committed state, with
pre-refusal state for any memory that read a strict-invalid column.
Value operands determine per-time caching. Memory that depends only on time or
the event log updates once per time, and a same-time retry reuses its cached output.
Declared schedules count toward observer eligibility and the refusal closure.
For example, `.on(start.rising())` can supply the input-backed rising-edge
memory that makes an observer eligible.

`step_parity()` compares once per distinct tick. Its `first_mismatch` entries contain `(t, actual, expected)`, and `refused` identifies compile, step, or tick errors.

```python
from retriever import Behavior
from retriever.rt.step import step_program

temp = Behavior.sampled([0.0], [0.0])
warm = temp > 20.0
prog = step_program(
    {"warm": warm, "steady": warm.held_for(1.0)},
    inputs={"temp": temp},
    schedule="tick",
)
state, out = prog.step(prog.init(), 0.5, {"temp": 21.0})
assert out == {"warm": True, "steady": False}
```

- `schedule="own"` (default) updates each memory node only on its own sampling schedule and raises `ValueError` if a step skips over a scheduled time; `schedule="tick"` updates every memory node on every step (for live loops whose times are not known up front).
- `inputs=` declares the leaf `Behavior` slots filled at each step (defaults to every `Behavior.sampled` and `Behavior.hold` leaf under the outputs).
- `StepCompileError` (a subclass of `TypeError`) is raised when a node cannot be compiled—for example, an opaque node (`Behavior(fn)`, `.map()`, `.lift2()`) not listed in `inputs=`, a memory node with no schedule, a non-constant `default` fill, `frozen_after` reading `Behavior.time()`, or an expression graph mutated in place into a cycle. The message names the failing node and its path from the output.
- `Behavior.select(control, a, b)` compiles on the NumPy and Torch backends. Torch requires numeric or boolean branches. A missing control gives a missing result.
- `StepFlow(prog)` from `retriever.flow` wraps a `StepProgram` as a `Flow[StepInput, StepOutput]` (`reset()` calls `prog.init()`; `step(input)` calls `prog.step(...)`). `Masked(data, known)` passes explicit mask arrays directly into `step()`.

#### Strict input admission

Set `strict_inputs=True` to check each tick's values and sample shapes for leaves whose dtype is a known boolean, integer, or floating dtype. Strict mode admits a value only if it is exactly representable in the input's declared dtype. A batch column adds one leading row axis. Known floating values must be finite. Pass `None` for a missing input. In a single step, `Masked(x, known=False)` marks the sample as missing. For numeric and boolean leaves, lists and tuples can nest only up to the leaf rank, and plain array payloads can have any shape. In a batch, a masked column still needs its row axis. On numeric and boolean leaves, the runtime checks only known elements in `Masked` and NumPy masked arrays. It preserves the shape and mask and fills unknown elements with zero of the declared dtype before evaluation. Pass one masked array or `Masked` for the whole column when it contains missing elements. Leaves with unknown dtype use default admission. Examples include an empty list or event stream with no `dtype=` and an empty array series with an incompatible initial value. Their shape is not checked either, even with `shape=`. Pass a supported `dtype=` to enable checking. Other leaf dtypes also accept this single-step missing placeholder and use the default rules for other values. For example, a NumPy string leaf yields `None` for `Masked(x, known=False)`. `StepInputTypeError.invalid` gives one reason for each invalid column, so you can correct the row and retry at the same time. Under `strict_inputs`, `refuse()` records a column that fails the strict check as missing instead of raising.

Strict input checks use the dtype and shape of the discovered source leaf or the stream passed in `inputs=`.
With automatic discovery, let `h` be a source leaf.

```python
from retriever import Behavior, behavior

h = Behavior.sampled([0.0], [False])
behavior(h, dtype=bool)         # Checks the leaf against bool
behavior(h.on([]), dtype=bool)  # Input checks ignore the view declaration
```

Strict mode checks input values; values returned by callbacks such as apply() are not checked.
For numeric and boolean leaves, strict mode accepts exact built-in `bool`, `int`, `float`, `list`, `tuple`, and `range` values, NumPy scalars, NumPy arrays and masked arrays, supported buffers, exact `Masked` wrappers, and tensors on the Torch backend. Supported buffers include `bytes`, `bytearray`, `memoryview`, `array.array`, and `ctypes` values that expose a supported buffer.

```python
from retriever import Behavior
from retriever.rt.step import StepInputTypeError, step_program

door = Behavior.sampled([0.0], [False])
program = step_program(door, inputs={"door": door}, schedule="tick", strict_inputs=True)
state = program.init()

try:
    program.step(state, 1.0, {"door": "0"})
except StepInputTypeError as error:
    assert error.invalid == {"door": "unsupported input type str; pass a built-in number, list, tuple or array"}
else:
    raise AssertionError("expected the string to be rejected")

state, is_open = program.step(state, 1.0, {"door": False})
assert is_open is False
```

#### Live Torch batches

With PyTorch installed, use `backend="torch"` for supported predicates and timed holds. Unsupported expressions raise `StepCompileError`. Use `schedule="tick"` to share a tick across all rows. Pass `None` to `StepProgram.step_batch()` on the first tick and pass its returned `BatchState` on each following tick.

Torch supports `between`, `default`, `norm`, fixed-shape indexing and `prev`, so `sequence(...)` also works in a live batch. Indexing and norm axes refer to each row's sample. Use the NumPy backend for boolean masks and Behavior-valued keys. A nonmissing `prev(initial)` must match the sample shape and safely cast to the sample dtype.

Torch `default(fill)` requires the NumPy-promoted dtype to preserve every value of the sample dtype exactly. For example, use an integer fill for int64 samples or choose the NumPy backend for a floating-point fill. A lossy promotion raises `StepCompileError` with the node key at compile time or at the first tick that supplies a previously unknown sample dtype.

For `row_ids`, pass a one-dimensional sequence of integer or string IDs, or a one-dimensional integer NumPy array or Torch tensor. Duplicate IDs raise `ValueError`. State follows each ID across reordering. To refill a row, pass a new ID and its input values on the same tick. The new ID starts fresh. An ID absent for one tick loses its state.

```python
import torch
from retriever import Behavior
from retriever.rt.step import step_program

temperature = Behavior.sampled([0.0], [0.0])
warm = (temperature > 20.0).held_for(0.5)
program = step_program(warm, inputs={"temperature": temperature}, schedule="tick", backend="torch")
state, output = program.step_batch(
    None, 0.0, {"temperature": torch.tensor([22.0, 25.0])}, row_ids=[10, 11]
)
state, output = program.step_batch(
    state, 0.5, {"temperature": torch.tensor([22.0, 25.0])}, row_ids=[10, 12]
)
assert output.data.tolist() == [True, False]
```

Row `10` keeps its hold timer. Row `12` starts fresh even though it uses the same slot as row `11`. The Torch backend returns `Masked(data, known)` on the input tensors' device, or on the device passed with `device=`. Reduction axes describe each sample, not the leading row axis.

Torch division by zero marks each affected element unknown. NumPy `step()` raises `ZeroDivisionError` for zero divisors in scalar pairs. An out-of-range weak Python integer constant raises `OverflowError` when combined with an integer array. Runtime tensor integer arithmetic wraps on overflow. Complex arithmetic on CPU and CUDA and integer scalar division on CUDA can differ from NumPy by a few units in the last place. For finite, well-scaled results, use a relative tolerance of four machine epsilons at the result precision.

#### Finding when a check first failed

Enable first-tick records for a NumPy or Torch tick program and name the check as an output.

```python
from retriever import Behavior
from retriever.rt.step import step_program

temperature = Behavior.sampled([0.0], [0.0])
program = step_program(
    {"warm": temperature > 20}, inputs={"temperature": temperature},
    schedule="tick", record_first=["warm"],
)
state, _ = program.step_batch(
    None, 0.25, {"temperature": [22.0, 18.0]}, row_ids=[10, 11],
)
first_failure = program.first_ticks(state)["warm"].first_false
# Row 10: NaN. Row 11: 0.25.
```

`first_false` and `first_unknown` hold the first matching step time `t` for each row, with NaN for “never.” `known_now` is False where the check was unknown at the tick that produced the state. Records follow `state.row_ids`. A refilled row starts a new record. NumPy returns arrays, and Torch keeps the tensors on the state's device.

Use `record_first=True` for every row-scalar node. Use `.all()` or `.any()` to turn a boolean array into one check per row. `program.node_keys()` lists recorded nodes and their other routes through the outputs. Positional route segments can shift when a sibling is inserted before a node. Make a check its own output to give it a stable key.

### Inspecting a stream graph

Call `graph({"inside": position.between(hi=limit)})` from
`retriever.flow.evaluation` to inspect the recorded dependencies without sampling.
Each node has a `kind`: `source`, `constant`, `pointwise`, `memory`, `frozen`, or
`opaque`. The existing `opaque` flag also marks known operations whose host
functions or schedules may have dependencies outside the graph.
The node's `params` is a read-only mapping whose values are shared with the expression.

Each edge has a `role` alongside its positional or named `slot`. The upper
limit above has role `hi` even when it occupies operand slot 1. Named parameter
edges keep their parameter name, such as `stream` on `hold()` or `schedule` on
`on()`. Indexing labels the indexed stream `value` at slot 0. A dynamic key
has role `mask` for a declared boolean dtype, `key` for an undeclared dtype,
or `index` for other declared dtypes.

### Columnar storage (`retriever.storage`)

`retriever.storage` provides shared immutable columns indexed by one sorted time axis, with zero-copy row/time/column views (`select()`, `between()`, `rows()`, `Column[...]`) and `Behavior` / `EventTable` projections:

```python
from retriever.storage import Storage, sources

store = Storage.from_numpy([0.0, 1.0], {"temp": [18.0, 21.0]})
temp = store.behavior("temp")
rule = (temp > 20.0).held_for(1.0)
sources(rule)   # ("temp",): columns read through operators and apply()
```

- Backends: `"arrow"` (memory-mapped IPC files and zero-copy cross-process sharing; needs `pip install "retriever-core[arrow]"` for `pyarrow>=18` and `numpy`), `"numpy"` (in-memory arrays and `.npz` files), and `"python"` (Python lists; needs neither numpy nor pyarrow).
- `sources(stream)` walks `StreamExpr` operands and parameter streams (such as `hold`) and returns the source column names read by the expression in first-seen order.

#### Variable-length string lists

Pass a one-dimensional object array with one list per row to `Storage.from_numpy()`
or `numpy_to_column()`. With at least one string item, Arrow saves the column as
`list<string>` and reads it back as an object array of Python lists. A `None`
row, an empty list, and a list containing `None` remain distinct. Use
`numpy_to_column(..., encoding="json")` for lists with mixed item types.

#### Build storage from records

`Storage.from_records()` accepts an iterable of parsed rows, such as JSONL
records. Each row is a mapping with string keys and a non-None timestamp
under the top-level `time` key, which defaults to `"time_s"`.

```python
from retriever.storage import Storage

store = Storage.from_records([
    {"time_s": 0.0, "sensor": {"temp": 18.0}, "channels": [1, 2]},
    {"time_s": 0.1, "channels": [1]},
])
assert store.names == ("time_s", "sensor.temp", "channels")
assert store["sensor.temp"].tolist() == [18.0, None]
```

Nested keys join with `sep="."` by default. Data columns follow first
appearance, and lists stay as row values. A missing key or a `None` value
uses the missing-value handling of `from_pylists()`. An empty mapping adds
no column and leaves that row masked in any columns under the key. Distinct
paths that produce the same name raise `ValueError`, as do empty inputs or
missing times.

## Recipes

These recipes use bool Behaviors on a shared tick schedule. A missing sample
ends an unbroken True run in both `held_for()` and `held_time()`.

```python
import math

from retriever import Behavior, sim

ticks = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25]
x = Behavior.sampled(ticks, [True, None, True, False, True, True])
y = Behavior.sampled(ticks, [True, None, False, False, None, False])
b = Behavior.sampled(ticks, [None, False, True, None, False, True])
d, T = 0.25, 0.5
```

### Reset-wins latch

True sets the latch unless the reset is True on the same tick. A missing
input cannot set it, and a missing reset leaves it latched.

```python
latched = (x & ~y.default(False)).latch(y)
assert [latched.at(t) for t in ticks] == [False, False, True, True, True, True]
```

### Dwell that restarts on a start event

Arming requires `d` seconds of uninterrupted active time, with the timer
restarted by each True start sample. Missing active ends the run and missing
start leaves its timer alone.

```python
active, start = x, y
clock = Behavior.time().on(active)
dwell = active.held_time().minimum((clock - clock.last_when(start)).default(math.inf))
armed = (active & (dwell >= d)).default(False)
assert [armed.at(t) for t in ticks] == [False, False, False, False, False, True]
```

### Hold the last known value through missing samples

For a bool `fast`, the result becomes True once the last known value has
stayed True for `d` seconds. Missing samples retain that value and a known
False ends the run.

```python
fast = x
held = fast.last_when(fast.is_set()).held_for(d)
assert [held.at(t) for t in ticks] == [False, True, True, False, False, True]
```

### Time of the first True

The first True captures its timestamp. Missing samples cannot trigger the
capture, and after capture the timestamp stays available.

```python
L = b.latch()
first = Behavior.time().on(b).last_when(L & ~L.prev(initial=False).default(False))
assert first.at(0.25) is None
assert first.at(1.25) == 0.5
```

### Any True in each slow window

At slow tick `t_k`, read whether any sample was True in
`(t_{k-1}, t_k]`. Each window needs a fast tick. A missing sample still
counts as a tick for resetting the latch but cannot set it.

```python
any_since = b.latch(reset=sim.clock.window_start(b, period=T))
assert [any_since.at(t) for t in (0.0, 0.5, 1.0)] == [False, True, False]
```

### Rising edge as a bool Behavior

A True sample fires at the first tick or after a False or missing prior sample. A missing
current sample gives missing if an edge is still possible.

```python
edge = x & ~x.prev(initial=False).default(False)
assert [edge.at(t) for t in ticks] == [True, False, True, False, True, False]
```

For lineage (FRP behaviors and events, stepper semantics), see [Concepts and Lineage](/concepts/lineage/).
