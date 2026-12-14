"""Repeatable core performance benchmark suite for Retriever.

Measures:
  1. step    - Raw Python baseline vs Pipeline.step() vs Pipeline.run_logical()
  2. batch   - Compiled StepProgram: scalar vs NumPy batch vs Torch CPU/GPU batch
  3. storage - Storage.from_numpy(), column access, .copy(), and Arrow round-trip
  4. ipc     - End-to-end payload latency (512 B & 256 KB) over in-process & MP
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import tempfile
import time
from typing import Any

import numpy as np

from retriever import Behavior, Flow, Latest, Pipeline, Rate, Trigger, io
from retriever.rt.step import step_program
from retriever.storage import Storage


@io
@dataclass
class _ScalarTick:
    x: float


@io
@dataclass
class _ArrayPacket:
    data: np.ndarray


class _ScalarSrc(Flow[None, _ScalarTick]):
    def __init__(self) -> None:
        super().__init__()
        self._i = 0

    def step(self, _: Any) -> _ScalarTick:
        self._i += 1
        return _ScalarTick(x=float(self._i))


class _ScalarSink(Flow[_ScalarTick, _ScalarTick]):
    def __init__(self) -> None:
        super().__init__()
        self.total = 0.0

    def step(self, inp: _ScalarTick) -> _ScalarTick:
        self.total += inp.x
        return _ScalarTick(x=self.total)


class _IpcSrc(Flow[None, _ArrayPacket]):
    def __init__(self, n_uint64: int) -> None:
        super().__init__()
        self._buf = np.arange(n_uint64, dtype=np.uint64)

    def step(self, _: Any) -> _ArrayPacket:
        arr = self._buf.copy()
        arr[0] = time.perf_counter_ns()
        return _ArrayPacket(data=arr)


class _IpcSink(Flow[_ArrayPacket, None]):
    def __init__(self) -> None:
        super().__init__()
        self.latencies_ns: list[int] = []

    def step(self, inp: _ArrayPacket) -> None:
        t_recv = time.perf_counter_ns()
        self.latencies_ns.append(t_recv - int(inp.data[0]))


def _fmt_result(suite: str, name: str, metric: str, value: float, detail: str = "") -> dict[str, Any]:
    return {"suite": suite, "name": name, "metric": metric, "value": round(value, 2), "detail": detail}


def bench_step(quick: bool) -> list[dict[str, Any]]:
    ticks = 1000 if quick else 5000
    results: list[dict[str, Any]] = []

    # 1. Raw Python baseline
    total = 0.0
    t0 = time.perf_counter()
    for i in range(1, ticks + 1):
        total += float(i)
    dt_raw = time.perf_counter() - t0
    results.append(_fmt_result("step", "raw_python_loop", "ticks/s", ticks / dt_raw, f"{dt_raw * 1e6 / ticks:.2f} us/tick"))

    # 2. Pipeline.step()
    pipe = Pipeline("bench_step")
    with pipe:
        src = _ScalarSrc() @ Rate(hz=100.0)
        sink = _ScalarSink() @ Rate(hz=100.0)
        pipe.connect(src, sink, sync=Latest())
    pipe.step(dt=0.01)  # warmup
    t0 = time.perf_counter()
    for _ in range(ticks):
        pipe.step(dt=0.01)
    dt_step = time.perf_counter() - t0
    results.append(
        _fmt_result(
            "step",
            "pipeline_step",
            "ticks/s",
            ticks / dt_step,
            f"{dt_step * 1e6 / ticks:.2f} us/tick ({dt_step / dt_raw:.1f}x raw)",
        )
    )

    # 3. Pipeline.run_logical()
    pipe_log = Pipeline("bench_logical")
    with pipe_log:
        src2 = _ScalarSrc() @ Rate(hz=1000.0)
        sink2 = _ScalarSink() @ Rate(hz=1000.0)
        pipe_log.connect(src2, sink2, sync=Latest())
    t0 = time.perf_counter()
    pipe_log.run_logical(until=ticks / 1000.0)
    dt_log = time.perf_counter() - t0
    results.append(
        _fmt_result(
            "step",
            "pipeline_run_logical",
            "ticks/s",
            ticks / dt_log,
            f"{dt_log * 1e6 / ticks:.2f} us/tick",
        )
    )
    return results


def bench_batch(quick: bool) -> list[dict[str, Any]]:
    steps = 200 if quick else 1000
    lanes = 256
    results: list[dict[str, Any]] = []

    x = Behavior.sampled([0.0], [1.0])
    y = Behavior.sampled([0.0], [2.0])
    expr = ((x * 2.0 + y) > 3.0) & (x >= 0.0)
    opts = dict(inputs={"x": x, "y": y}, schedule="tick", record_first=["ok"])

    # 1. Scalar StepProgram
    prog_scalar = step_program({"ok": expr}, **opts)
    st = prog_scalar.init()
    t0 = time.perf_counter()
    for i in range(steps):
        st, _ = prog_scalar.step(st, float(i) * 0.01, {"x": 1.5, "y": 1.0})
    dt_s = time.perf_counter() - t0
    results.append(_fmt_result("batch", "step_program_scalar", "ticks/s", steps / dt_s, f"{dt_s * 1e6 / steps:.2f} us/tick"))

    # 2. NumPy batched StepProgram
    prog_np = step_program({"ok": expr}, **opts)
    row_ids = [f"r{i}" for i in range(lanes)]
    x_np = np.ones(lanes, dtype=np.float64) * 1.5
    y_np = np.ones(lanes, dtype=np.float64)
    st_np, _ = prog_np.step_batch(None, 0.0, {"x": x_np, "y": y_np}, row_ids=row_ids)
    t0 = time.perf_counter()
    for i in range(1, steps + 1):
        st_np, _ = prog_np.step_batch(st_np, float(i) * 0.01, {"x": x_np, "y": y_np}, row_ids=row_ids)
    dt_np = time.perf_counter() - t0
    results.append(
        _fmt_result(
            "batch",
            f"step_program_numpy_{lanes}lanes",
            "lane-ticks/s",
            (steps * lanes) / dt_np,
            f"{dt_np * 1e6 / steps:.2f} us/batch",
        )
    )

    # 3. Torch batched StepProgram (CPU and GPU if available)
    try:
        import torch
    except ImportError:
        return results

    devices = ["cpu"]
    if torch.cuda.is_available():
        devices.append("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        devices.append("mps")

    for dev in devices:
        prog_t = step_program({"ok": expr}, backend="torch", **opts)
        x_t = torch.full((lanes,), 1.5, dtype=torch.float32, device=dev)
        y_t = torch.full((lanes,), 1.0, dtype=torch.float32, device=dev)
        st_t, _ = prog_t.step_batch(None, 0.0, {"x": x_t, "y": y_t}, row_ids=row_ids)
        if dev == "cuda":
            torch.cuda.synchronize()
        elif dev == "mps":
            torch.mps.synchronize()
        t0 = time.perf_counter()
        for i in range(1, steps + 1):
            st_t, _ = prog_t.step_batch(st_t, float(i) * 0.01, {"x": x_t, "y": y_t}, row_ids=row_ids)
        if dev == "cuda":
            torch.cuda.synchronize()
        elif dev == "mps":
            torch.mps.synchronize()
        dt_t = time.perf_counter() - t0
        results.append(
            _fmt_result(
                "batch",
                f"step_program_torch_{dev}_{lanes}lanes",
                "lane-ticks/s",
                (steps * lanes) / dt_t,
                f"{dt_t * 1e6 / steps:.2f} us/batch",
            )
        )
    return results


def bench_storage(quick: bool) -> list[dict[str, Any]]:
    rows = 5000 if quick else 25000
    results: list[dict[str, Any]] = []

    times = np.linspace(0.0, rows * 0.01, rows, dtype=np.float64)
    cols = {
        "pos": np.random.randn(rows, 7).astype(np.float32),
        "flag": (np.arange(rows) % 2 == 0),
    }

    t0 = time.perf_counter()
    store = Storage.from_numpy(times, cols, backend="numpy")
    dt_build = time.perf_counter() - t0
    results.append(_fmt_result("storage", f"from_numpy_{rows}rows", "rows/s", rows / dt_build, f"{dt_build * 1e3:.2f} ms"))

    t0 = time.perf_counter()
    copied = store.copy()
    _ = copied["pos"].numpy()
    dt_copy = time.perf_counter() - t0
    results.append(_fmt_result("storage", f"copy_and_read_{rows}rows", "rows/s", rows / dt_copy, f"{dt_copy * 1e3:.2f} ms"))

    try:
        import pyarrow  # noqa: F401

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bench.arrow"
            t0 = time.perf_counter()
            store.save(path)
            _ = Storage.open(path, backend="arrow")
            dt_arrow = time.perf_counter() - t0
        results.append(_fmt_result("storage", f"arrow_save_open_{rows}rows", "rows/s", rows / dt_arrow, f"{dt_arrow * 1e3:.2f} ms"))
    except ImportError:
        pass

    return results


def bench_ipc(quick: bool) -> list[dict[str, Any]]:
    ticks = 50 if quick else 200
    results: list[dict[str, Any]] = []
    payloads = [("512B", 64), ("256KB", 32768)]

    for label, n_u64 in payloads:
        pipe = Pipeline(f"bench_ipc_{label}")
        with pipe:
            src = _IpcSrc(n_u64) @ Rate(hz=1000.0)
            sink = _IpcSink() @ Trigger("data")
            pipe.connect(src, sink, sync=Latest())
        for _ in range(ticks):
            pipe.step(dt=0.001)
        sink_flow = sink.flow
        lats_us = np.array(sink_flow.latencies_ns, dtype=np.float64) / 1e3
        p50 = float(np.percentile(lats_us, 50)) if len(lats_us) else 0.0
        p95 = float(np.percentile(lats_us, 95)) if len(lats_us) else 0.0
        results.append(_fmt_result("ipc", f"in_process_{label}", "p50_us", p50, f"p95={p95:.1f} us (n={len(lats_us)})"))

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Retriever core performance benchmarks.")
    parser.add_argument("--suite", default="all", choices=["all", "step", "batch", "storage", "ipc"])
    parser.add_argument("--quick", action="store_true", help="Run reduced iteration counts for fast baseline checks.")
    parser.add_argument("--json", type=Path, default=None, help="Optional path to write JSON benchmark output.")
    args = parser.parse_args()

    suites = {
        "step": bench_step,
        "batch": bench_batch,
        "storage": bench_storage,
        "ipc": bench_ipc,
    }
    selected = list(suites.keys()) if args.suite == "all" else [args.suite]

    all_results: list[dict[str, Any]] = []
    for key in selected:
        all_results.extend(suites[key](args.quick))

    print("| Suite | Benchmark | Metric | Value | Detail |")
    print("| :--- | :--- | :--- | ---: | :--- |")
    for r in all_results:
        print(f"| {r['suite']} | {r['name']} | {r['metric']} | {r['value']:,.2f} | {r['detail']} |")

    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(all_results, indent=2) + "\n")


if __name__ == "__main__":
    main()
