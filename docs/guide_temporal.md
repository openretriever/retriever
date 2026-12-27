---
title: "Temporal Model: Clocks, Adapters & Sync Policies"
---

# Temporal Model: Clocks, Adapters & Sync Policies

This guide explains the **time + event model** used by the Retriever runtime. It covers **Sync Policies** (how to align data), **Adapters** (sampling strategies), and **Clocks** (execution triggers).

> For rules over time, live and on recordings, see [Rules over Time](guide_rules.md). For named checks on recorded traces, see [Trace Verification](guide_verify.md).

## Overview

In a multi-rate dataflow system, nodes run at different frequencies. A camera might produce images at 10Hz, while a robot controller expects commands at 200Hz.

- **Clocks** decide *when* a node runs.
- **Adapters** bridge rate mismatches by defining *how* to sample data from input buffers at the execution time `now`.

```mermaid
graph LR
    Camera[Camera @ 10Hz] -->|"sync=Latest()"| Ctrl[Controller @ 200Hz]
```

---

## 1. TL;DR Mental Model

- Every **port** behaves like a timestamped **event stream**.
- The runtime stores a finite **timed buffer** per port: `retriever.flow.types.TimedBuffer[T] = list[tuple[float, T]]`.
- Dataset/export contracts use the separate `retriever.types.data.EventBuffer` layer.
- An **executor step** happens at a specific wall-clock time `now`.
- An **Adapter** samples the buffer at `now` (e.g., pick the latest visible value or aggregate a window).
- A **Clock** triggers the step (e.g., periodic Rate, event-driven Trigger).

### FRP Core Concepts

Retriever implements a pragmatic variation of Functional Reactive Programming:

- **`Stream[T]`**: The common type for values indexed by time. Its two kinds are `EventStream[T]` and `Behavior[T]`.
- **`EventStream[T]`**: A sequence of distinct events `(timestamp, value)`. In Retriever, every Port acts as an Event Stream.
- **`Behavior[T]`**: A total time-varying value `t -> value` (see [Streams as Values](guide_streams.md)).
  - In practice, a Behavior is formed by **holding** the last value of an Event Stream.
  - When you sample an input port using `Latest()` or `Hold()`, you are effectively treating it as a Behavior.

For where these ideas come from (FRP, synchronous dataflow, Kahn networks)
and what to read next, see [Concepts and Lineage](concepts_lineage.md).


---

## 2. Sync Policy (Configuration)

Every connection in `Pipeline.connect()` requires a **sync policy**. This prevents subtle bugs from implicit behavior.

### A. Explicit per-connection (Preferred)

Prefer explicit `sync=...` on each connection in scripts and shared examples.

```python
pipe.connect(sensor, controller, sync=Latest())
```

### B. Optional global default

If you are iterating in a REPL or notebook, you can set a process-wide default policy once at startup.

```python
import retriever
from retriever.flow import Latest

retriever.config.init(default_sync=Latest())
```

Do not rely on this in shared examples or reusable libraries. Prefer explicit
`sync=...` on each connection once the graph shape is settled.

### C. Per-Connection Override

Override the default for specific connections that need different handling (e.g., rate limiting).

```python
from retriever.flow import Hold

# Explicitly use Hold for this connection
pipe.connect(sensor, controller, sync=Hold(debounce=0.01))
```

### D. Per-Port Sync

Use a dictionary to specify different adapters for different output ports of the source node.

```python
from retriever.flow import Latest, Hold

# Different adapters for different output ports
pipe.connect(source, sink, sync={
    "high_freq_data": Latest(),
    "status_flag": Hold(debounce=0.1),
})
```

### E. Advanced per-port edge configuration

Use `edge_config=...` when you need queue policy and adapter policy together on the same edge.

```python
from retriever.flow import EdgeConfig, Hold, Latest

pipe.connect(
    source,
    sink,
    sync={"status_flag": Hold(debounce=0.1)},
    edge_config={
        "*": EdgeConfig(qsize=32, on_full="drop"),
        "high_freq_data": EdgeConfig(qsize=4, adapter=Latest()),
    },
)
```

Rules:
- `sync=...` remains the primary public surface for adapter selection.
- `edge_config={"*": EdgeConfig(...)}` sets defaults for every port on the edge.
- Named ports override the wildcard entry.
- `edge_config.adapter` is the advanced escape hatch for a per-port adapter override.
- Do not set an adapter for the same port in both `sync` and `edge_config`. Retriever treats that as an invalid authoring conflict.

---

## 3. Built-in Adapters

Adapters inherit from `Adapter` and implement `__call__(buffer, now)`. They define the sampling logic.

### `Latest`
Returns the newest value stamped at or before `now`. Set `max_age` to
limit how old that value can be, in seconds.
- **Use case**: General purpose, most common default.
- **Behavior**: fast, 0-order hold (implicit).

```python
pipe.connect(a, b, sync=Latest())
```

### `Hold`
Holds the newest value stamped at or before `now`, with optional
**debounce**. A rewind clears a cached value stamped after the new read time.
- **Use case**: Limiting how often a consumer's sampled input changes.
- **Parameters**: `debounce` (min time between updates).

```python
# Only update if at least 50ms has passed since last sample
pipe.connect(sensor, ctrl, sync=Hold(debounce=0.05))
```

### `Window`
Aggregates values over `[now - duration, now]`. If the window is empty, it
uses the newest value stamped at or before `now`.
- **Use case**: Smoothing, filtering, computing statistics.
- **Parameters**: `duration` (seconds), `agg` (`"first"`, `"last"`, `"max"`, `"min"`, `"mean"`).

```python
# Average of last 0.5s
pipe.connect(sensor, filter, sync=Window(duration=0.5, agg="mean"))
```

### `Events`
Returns the events `[(ts, val), ...]` in `[now - duration, now]`. With no
`duration`, it returns all retained events stamped at or before `now`.
- **Use case**: Complex event stream processing, temporal logic ("did X happen after Y?").
- **Parameters**: `duration` (seconds).

```python
pipe.connect(stream, logic, sync=Events(duration=1.0))
```

The following adapters are not re-exported from `retriever.flow`; import them directly:

```python
from retriever.flow.adapter import Exact, Linear, Chunking
```

### `Exact`
Matches the newest event stamped in `[now - tolerance, now]`.
- **Use case**: Strictly synchronized sensor fusion where data is expected to be aligned.
- **Parameters**: `tolerance` (seconds, default 1e-6).

```python
pipe.connect(cam_left, fusion, sync=Exact())
```

### `Linear`
With an explicit read time, holds the newest value stamped at or before
`now`. A later sample is only eligible once its timestamp is visible.

```python
pipe.connect(trajectory, controller, sync=Linear())
```

### `Chunking`
Samples from the newest time-indexed array (chunk) stamped at or before
`now`. A direct call raises `IndexError` if no chunk is visible.
- **Use case**: Consuming action chunks (e.g., from VLA models) at a high frequency.
- **Parameters**: `dt` (time step between chunk elements).

```python
pipe.connect(vla, robot, sync=Chunking(dt=0.1))
```

---

## 4. Clocks (Execution Triggers)

Clocks define *when* a node executes.

### `Rate(hz=...)`
Periodic execution.
- **Use case**: Control loops, sampling sensors.

```python
# Runs every 5ms (200Hz)
controller = RobotController() @ Rate(hz=200)
```

### `Trigger("field", ...)`
Event-driven execution. Runs whenever data arrives on the specified ports.
- **Use case**: Data processing, event handlers.

```python
# Runs when 'image' arrives
detector = ObjectDetector() @ Trigger("image")
```

### `Hybrid`
Combines Rate and Trigger. Runs on clock tick OR on event.

```python
# Runs at 10Hz, BUT also runs immediately if 'emergency' signal arrives
node = SafetyNode() @ Hybrid(hz=10, trigger=["emergency"])
```

---

## 5. Custom Adapters

You can implement domain-specific sampling logic by subclassing `Adapter`.

```python
from dataclasses import dataclass
from retriever.flow.adapter import Chunking, register_adapter

@register_adapter("actionchunking")
@dataclass
class ActionChunking(Chunking):
    """Extends Chunking with linear interpolation for VLA actions."""
    
    def __call__(self, buffer, now=None, **kwargs):
        # ... logic to interpolate between chunk steps ...
        return interpolated_action
```

---

## 6. Runtime Details

### Synchronized clock timestamps

`Synchronized("a", "b")` from `retriever.flow.clock` waits for records with
exactly equal timestamps in all named fields in the multiprocessing and Dora
schedulers. Each matched timestamp executes at most once, in increasing order.
Records at or before the last executed timestamp are skipped. The first matching
finite timestamp may be negative, zero, or positive in both backends. Non-finite
timestamps are not eligible synchronization candidates. One input can run up to
256 records ahead of the others, with any sync policy. These records stay in
memory, so inputs with images and no shared timestamps can hold much of it. An
input that is not synchronized needs a `buffer_size` that covers the lag of the
match, because the node reads it at the matched timestamp. The smallest `buffer_size`
of the synchronized edges bounds the matches that wait: with `Latest()` a slow
node goes to the newest match and skips the older ones. The
`tolerance` argument is stored but is currently ignored by these schedulers.
The in-process backend and manual `pipe.step()` use trigger arrival checks and
do not provide this timestamp barrier.

### Execution Step (`sample → step → publish`)

At each step `now`:
1.  **Scheduler** (Dora/MP) triggers the node.
2.  **Sample**: `IOStep` reads input buffers and applies the configured **Adapter** for each port using `now`.
3.  **Step**: The node's `step()` method executes with the sampled inputs.
4.  **Publish**: Outputs are broadcast with timestamp `now`.

### Lag Policy (`Rate.on_lag`)

If a node cannot keep up with its target Hz:
- `on_lag="warn"` (default): Skip missed ticks and warn.
- `on_lag="drop"`: Skip missed ticks (silent).
- `on_lag="error"`: Raise error and stop (aliases: `"panic"`, `"raise"`, `"strict"`).
- `on_lag="catch_up"`: Execute every tick eventually (can build latency).

See `docs/handbook.md` for more on lag policies.
