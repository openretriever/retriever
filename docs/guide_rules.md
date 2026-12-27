# Rules over Time

**So:** Write a rule once with `retriever.temporal`. Sample it in a live program, or check it on finished recordings.

The rules need NumPy:

```sh
python -m pip install 'retriever-core[temporal]'
```

```python
from math import nan

import retriever.temporal as rt
from retriever import Behavior

def gentle(force):
    return rt.always(force <= 5)

times = [0.0, 0.1, 0.2]

# Live: each sample gives the verdict so far.
rule = gentle(Behavior.sampled(times, [3.0, 4.0, 8.0]))
assert [rule.at(t) for t in times] == [True, True, False]

# Recorded: one row for each episode. NaN is a gap.
recorded = {"force": [[3.0, 4.0, 4.5], [3.0, nan, 4.5], [3.0, nan, 8.0]]}
result = rt.evaluate_batch(gentle(rt.input_signal("force")), recorded, times)
assert result.overall_verdict.tolist() == [True, None, False]
```

`None` means unknown: the lost reading in the second episode could be above 5.
By default a rule must hold at every sample of the recording. `aggregation="final"` reads only the last one. Use it for
a rule that is false until an event occurs, such as `eventually`, `sequence`, `in_order`, `sustained_until`, `first` or `first_before`.
`from retriever.flow import always, sequence` also gives these two rules.

---

## 1. The rules

These rules read the samples so far. Use them live or in a batch.

| Rule | True at a sample if |
|---|---|
| `always(p, within=None)` | `p` held at every sample so far |
| `eventually(p, within=None)` | `p` held at one or more samples so far |
| `once_within(p, d)` | the same as `eventually(p, within=d)` |
| `implies(p, q)`, `p >> q` | `p` is false or `q` is true at this sample |
| `since(p, q)` | `q` held at one sample so far, and `p` at every later one |
| `sustained_until(p, q, within=None)` | `q` held at one sample so far, and `p` at every earlier one |
| `held_for(p, d)` | `p` held without a break for `d` seconds. Live, a gap is a break |
| `sequence(a, b, ...)` | the stages held one after another, at most one for each sample. Live, a gap counts as `False` |
| `in_order(a, b, ...)` | the same as `sequence`, but a gap can leave the live result unknown too |

With `within=d`, only the samples in the last `d` seconds count. In `sustained_until` this limits `q`, not `p`.

These rules need the finished recording. Use them only in `evaluate_batch`:

| Rule | True at a sample if |
|---|---|
| `until(p, q, within=None)` | `q` holds now or later, and `p` at every sample before that |
| `first(a) < first(b)`, `first_before(a, b)` | `a` and `b` both occurred, and `a` was first. A tie fails |

`until` takes `within=d` or `within=(a, b)`: the time to `q` in seconds. At the last sample it tests only `q`, and only
if the time to `q` can be zero. With `within=(1.0, 2.0)` it is false there. So for `aggregation="final"` use
`sustained_until`, which looks back. The method `Behavior.until` is something else: it
switches a value for a short time after an event.

### Running a rule live

`.at(t)` samples a rule on the readings so far. A rule that needs the finished recording, and a rule on
`input_signal`, raise `RuntimeError` there.

`retriever.rt.step.step_program` compiles comparisons, `between`, `&`, `|`, `~`, `prev`, `held_for`,
`sequence`, the `.latch()` method, `implies` and `>>`, and `always` without `within=`. It cannot compile these yet,
and raises `StepCompileError`:

- `eventually`, `once_within`, `in_order`, `window_min`, `window_max` and `always(..., within=...)`
- `since`, `sustained_for`, `sustained_until`, `until`, `first` and `first_before`
- `margin_above`, `margin_below` and `band_margin`

---

## 2. Unknown verdicts

A missing reading is unknown. In a batch, `NaN`, `None` and an element masked by
`numpy.ma` are missing readings. PyTorch and JAX arrays use `NaN`, and a `TruthArray` for flags. A live `Behavior` gives `None`.
`TriBool` has the same three values, for a guard in your own code:

```python
from retriever.types import TriBool

thermal_ok = TriBool.from_optional(True)
sensor_ok = TriBool.from_optional(None)  # NaN raises TypeError here
assert (thermal_ok & sensor_ok) is TriBool.UNKNOWN
assert (TriBool.FALSE & sensor_ok) is TriBool.FALSE
action = "run" if (thermal_ok & sensor_ok).is_true else "hold"  # bool(UNKNOWN) raises TypeError
assert action == "hold"
```

### Gaps

A batch passes or fails a rule only if no possible reading in place of a gap can reverse the verdict. Otherwise the verdict is unknown. For the numbers and times that [a batch accepts](#3-what-a-batch-accepts), it is never the opposite of the verdict of the live rule on the same row. The live rule must read one Python or NumPy number at a time from that row. A live rule that reads a whole array calculates in the type of the array.

For example, `always(force <= 5)` fails for the readings `[nan, 3, 8]`, and is unknown for `[nan, 3, 4]`. Only `is_set()` and `is_missing()` are exact at a gap, because they test the gap itself, so a rule that uses them can pass with a gap.

- Live, a window of numbers, a margin or a calculation with a gap is missing. `running_min` and `running_max` skip gaps. `held_for`, `sequence` and `.latch()` count a gap as `False`, so their live result is never missing. In a batch, their result is unknown if a reading in place of the gap could change it.
- If a violation must stay certain after a gap, compare first, as in `eventually((force >= 4).sustained_for(1.0))`.
- `prev()` without an initial value starts with a gap. For a flag, give the initial value, as in `closed.prev(False)`. A rate has no neutral initial value. Write `(Behavior.time() <= t0) | (abs(x - x.prev()) <= limit)`, where `t0` is the first time. It is unknown if the first reading is lost.
- In a batch, `is_set()` and `is_missing()` test a signal. On a calculated value they raise `TypeError`.

---

## 3. What a batch accepts

An error for a refused input names the input, and most errors say how to repair it. A `KeyError` names a signal that is missing in the recording.

### Readings

- Give one reading for each timestamp, or a scalar for a constant. Another length raises `ValueError`.
- A signal holds numbers. Declare flags with `dtype=bool`, as in `input_signal("closed", dtype=bool)`. A flag signal holds only `True`, `False` and gaps. Flags in a number signal raise `TypeError`, and so do numbers in a flag signal, also 0 and 1.
- If a recording stores flags as 0 and 1, declare a number signal and compare it, as in `input_signal("closed") != 0`. A gap stays a gap there. If no reading is missing, you can also convert the readings with `astype(bool)`. It makes `True` of `NaN`.
- A `bool` array in PyTorch or JAX cannot hold a gap. Give `TruthArray(codes)` there, with 1 for true, 0 for false and `NaN` for a gap.
- An infinite reading is unknown in a comparison, but `is_set()` counts it as present.
- A reading is a flag, an `int`, a `float` or a NumPy number of at most 64 bits. A `longdouble`, a `bfloat16`, a `Fraction`, a `Decimal`, a complex number, text and a subclass of a number raise `TypeError`, also in a time. So does a PyTorch or JAX array inside a list or an object array. Convert each number with `item()`, or give one whole array.
- A number signal refuses arrays and lists of `int8`, `int16` and unsigned integers with `TypeError`. A live rule that reads a whole array of such samples wraps around, so `x - 5 >= 0` is true there for a `uint8` reading of 3. Convert them to `int64` or float first.
- NumPy drops masks in `np.savez`, `np.asarray`, `np.stack` and `np.concatenate`. Fill missing readings with `NaN` before you call them.

### Limits and durations

- A limit, a constant and the initial value of `prev` are one number: a `bool`, an `int`, a `float`, or the NumPy type `bool_`, `int64` or `float64`. An array, a list and each other type raise `TypeError`. A live rule can take an array as a limit, but a batch cannot.
- If a limit differs by lane or time, pass it as a signal. For a limit that differs only by lane, repeat it at each time, as in `np.repeat(limits[:, None], len(times), axis=1)`. In a batch, `Behavior.sampled` takes one number for each time and refuses rows. A live rule accepts rows.
- An infinite limit raises `ValueError`. Leave it out, as in `x.between(lo=0)`.
- A duration, an `eps`, the tolerance of `between` and an endpoint of `until` must be one `int` or `float`. A flag, an array and another NumPy type raise `TypeError`. The number must be finite, and 0 or at least `1e-200` in size. An integer must be below `2**53`. A live rule converts the duration and the `eps` of a window to floats first, so there both take each type that `float()` takes.

### Large and small numbers

- A batch calculates in 64-bit floats. JAX uses 32 bits by default, so first call `jax.config.update("jax_enable_x64", True)`. Without it, a batch raises `ValueError`. PyTorch on an `mps` device has no 64-bit floats and is refused too.
- An integer reading or limit with a size of `2**53` or more raises `ValueError`. In a PyTorch or JAX array, such a reading is unknown. Shift a time in nanoseconds so that it starts near 0.
- An integer result of this size is unknown too. A batch may round it, and a live rule does not. For example, `x * x + 1 > x * x` holds live for the integer `x = 94906267` and is unknown in a batch. This does not touch a signal that holds only floats. If one reading of a signal is an integer, the whole signal counts as integers. `prev(0)` and `Behavior.time()` count as integers, so write `prev(0.0)`.
- JAX replaces a number nearer to zero than `2.2e-308` by zero. A batch on JAX lets such a reading, limit or result be each number of this size. So `x * x > 0` is unknown there for a reading of `1e-155`, and passes with NumPy. An exact zero stays zero. For a JAX array of `float32` this starts at `1.2e-38`.

### Flags and numbers

- A rule needs flags. Write `m >= 0` for a margin or `x != 0` for a 0/1 signal. In `&`, `|`, `~`, `.latch()`, `held_for`, `sequence` and `always` only a batch refuses a number. A live rule counts each nonzero number as true there, also a negative margin.
- In a calculation or a comparison a flag is 1 or 0, so `p + q >= 2` needs both flags.
- In a batch, `minimum`, `running_min`, `window_min` and similar operators take only flags or only numbers. A mix raises `TypeError`. `window_min`, `window_max` and `sustained_for` also refuse it live. The first value of `prev(initial)` has the type of its signal, so write `closed.prev(False)`.
- Give a live flag stream a type if it can be missing from the start, as in `Behavior.sampled(times, np.ma.masked_all(n, bool))`.

### Times

- The times are timestamps, or an unchanged result of `prepare_clock()`. No other clock is supported. Do not change a prepared clock with a JAX tree function, for example when you cast a whole batch to 32 bits. The verdict can then be wrong without an error. After you transform a batch, call `prepare_clock()` again with the original timestamps, from before any rounding.
- Give each timestamp once, in increasing order. A time is 0 or at least `1e-200` in size. Another time raises `ValueError`. In a JAX array, or an array on an accelerator, it makes the verdict and each value of a rule unknown.
- If one trace is shorter than the others, fill it with missing readings and set `active` to `False` there. `active` holds `True` or `False` for each timestamp, without a gap. The filled timestamps must also increase.
- Fill a trace of integers or flags with `None` or a mask, not with `NaN` in a NumPy array. `NaN` makes the whole array floats, so a large integer can be rounded without an error.
- If a rule contains `until`, passing any `active` mask raises `ValueError`, because `until` would look past the end of the shorter trace. Omit the mask, and check traces of each length in their own call.
- For PyTorch or JAX on an accelerator, prepare the times once with `prepare_clock(times, device=...)`.
- On JAX, a new rule object compiles a program, and so does a new shape or dtype of the data. This takes time and memory, so build a rule once and use it again. The programs of the last 32 combinations of rules and settings are kept. `jax.clear_caches()` frees the compiled programs, but not the rules.
- A window of `d` seconds accepts a clock error of at most `8 * 2.2e-16 * max(|t|, d)`, and never more than half of `d`. With Unix time this is 3 microseconds. Start the clock near 0 if a rule has windows of a few microseconds.
