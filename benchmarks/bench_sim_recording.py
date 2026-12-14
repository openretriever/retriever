"""Benchmarks for SimFlow closed-loop overhead and inline recording overhead.

Measures:
  1. sim       - Raw closed-loop baseline vs SimFlow + StepFlow closed-loop
  2. recording - No recording vs _RecordedRunRows.prepare_step(), .recorded-run
                 (if pyarrow installed), .pkl.gz, and .mcap (if mcap installed)
  3. profile   - Optional cProfile breakdown for Pipeline.step() and SimFlow
"""

from __future__ import annotations

import argparse
import cProfile
from dataclasses import dataclass
from importlib.util import find_spec
import io as _io
import json
from pathlib import Path
import pstats
import tempfile
import time
from typing import Any

from retriever import Flow, Latest, Pipeline, Prev, Rate, io
from retriever.flow.step_flow import StepFlow
from retriever.recording import _RecordedRunRows
from retriever.rt.step import step_program
from retriever.sim import Binding, SimEffects, SimFlow, SimSample


@io
@dataclass
class _ScalarTick:
    x: float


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


class _BoxAdapter:
    """Minimal 1-DOF mass-damper SimAdapter for closed-loop benchmarking."""

    def __init__(self, interval: float = 0.01) -> None:
        self.interval = interval
        self.epoch = 0
        self.tick = 0
        self.x = 0.0
        self.v = 0.0
        self.force = 0.0

    def apply(self, effects: SimEffects[float]) -> None:
        for name, val in effects.writes:
            if name == "force":
                self.force = float(val)

    def advance(self) -> None:
        self.v += self.force * self.interval
        self.x += self.v * self.interval
        self.tick += 1

    def sample(self) -> SimSample[float]:
        return SimSample(
            self.epoch,
            self.tick,
            self.tick * self.interval,
            {"body/r00/x": self.x, "body/r00/v": self.v},
        )


def _fmt_result(suite: str, name: str, metric: str, value: float, detail: str = "") -> dict[str, Any]:
    return {"suite": suite, "name": name, "metric": metric, "value": round(value, 2), "detail": detail}


def _build_closed_loop_pipeline(name: str = "bench_sim") -> tuple[Pipeline, _BoxAdapter, SimFlow[float, float]]:
    schema = Binding.from_series([0.0], {"body/r00/x": [0.0], "body/r00/v": [0.0]})
    force = (1.0 - schema.body("r00").x) * 2.0 - schema.body("r00").v * 0.5
    program = step_program({"force": force}, schedule="tick")

    box = _BoxAdapter(interval=0.01)

    def act(sample: SimSample[float], cmd: Any) -> SimEffects[float] | None:
        if cmd is None:
            return None
        return SimEffects(
            sample.epoch,
            sample.tick,
            sample.time,
            sample.tick + 1,
            (("force", cmd.values["force"]),),
        )

    plant = SimFlow(box, act)
    plant.check_inputs(program)

    pipe = Pipeline(name, cycles="strict")
    with pipe:
        sim = (plant @ Rate(hz=100.0)).named("plant")
        ctrl = (StepFlow(program) @ Rate(hz=10.0)).named("control")
        pipe.connect(sim, ctrl, sync=Latest())
        pipe.connect(ctrl, sim, sync=Prev())
    return pipe, box, plant


def bench_sim(quick: bool) -> list[dict[str, Any]]:
    ticks = 500 if quick else 2000
    until = ticks * 0.01
    results: list[dict[str, Any]] = []

    # 1. Raw Python closed-loop baseline (100 Hz plant + 10 Hz PD controller)
    x, v, force = 0.0, 0.0, 0.0
    dt = 0.01
    t0 = time.perf_counter()
    for i in range(ticks):
        if i % 10 == 0:
            force = (1.0 - x) * 2.0 - v * 0.5
        v += force * dt
        x += v * dt
    dt_raw = time.perf_counter() - t0
    results.append(
        _fmt_result("sim", "raw_closed_loop", "ticks/s", ticks / dt_raw, f"{dt_raw * 1e6 / ticks:.2f} us/tick")
    )

    # 2. Direct SimFlow.step() microbenchmark (outside Pipeline)
    box_direct = _BoxAdapter(interval=0.01)
    plant_direct = SimFlow(box_direct)
    plant_direct.step(None)  # warmup
    t0 = time.perf_counter()
    for _ in range(ticks):
        plant_direct.step(None)
    dt_direct = time.perf_counter() - t0
    results.append(
        _fmt_result(
            "sim",
            "simflow_step_direct",
            "ticks/s",
            ticks / dt_direct,
            f"{dt_direct * 1e6 / ticks:.2f} us/tick",
        )
    )

    # 3. SimFlow + StepFlow closed-loop via Pipeline.run_logical()
    warm_pipe, _, _ = _build_closed_loop_pipeline("bench_sim_warm")
    warm_pipe.run_logical(0.2)

    pipe, _, _ = _build_closed_loop_pipeline("bench_sim_loop")
    t0 = time.perf_counter()
    closed_results = pipe.run_logical(until)
    dt_closed = time.perf_counter() - t0
    n_closed = len(closed_results)
    results.append(
        _fmt_result(
            "sim",
            "simflow_closed_loop",
            "ticks/s",
            n_closed / dt_closed,
            f"{dt_closed * 1e6 / n_closed:.2f} us/tick ({dt_closed / dt_raw:.1f}x raw)",
        )
    )
    return results


def bench_recording(quick: bool) -> list[dict[str, Any]]:
    ticks = 500 if quick else 2000
    until = ticks * 0.01
    results: list[dict[str, Any]] = []

    # 1. No recording baseline (SimFlow closed-loop)
    pipe_none, _, _ = _build_closed_loop_pipeline("bench_rec_none")
    t0 = time.perf_counter()
    step_results = pipe_none.run_logical(until)
    dt_none = time.perf_counter() - t0
    n_ticks = len(step_results)
    results.append(
        _fmt_result(
            "recording",
            "no_recording",
            "ticks/s",
            n_ticks / dt_none,
            f"{dt_none * 1e6 / n_ticks:.2f} us/tick",
        )
    )

    # 2. Inline _RecordedRunRows.prepare_step() overhead (row normalization without Arrow)
    rows = _RecordedRunRows()
    t0 = time.perf_counter()
    for i, res in enumerate(step_results):
        _, rows = rows.prepare_step(res, i)
    dt_prep = time.perf_counter() - t0
    results.append(
        _fmt_result(
            "recording",
            "recorded_run_prepare_step",
            "ticks/s",
            n_ticks / dt_prep,
            f"{dt_prep * 1e6 / n_ticks:.2f} us/tick (inline row prep only)",
        )
    )

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)

        # 3. Full .recorded-run (requires pyarrow)
        if find_spec("pyarrow") is not None:
            pipe_rr, _, _ = _build_closed_loop_pipeline("bench_rec_rr")
            t0 = time.perf_counter()
            pipe_rr.run_logical(until, record=tmp / "session.recorded-run")
            dt_rr = time.perf_counter() - t0
            results.append(
                _fmt_result(
                    "recording",
                    "recorded_run",
                    "ticks/s",
                    n_ticks / dt_rr,
                    f"{dt_rr * 1e6 / n_ticks:.2f} us/tick ({dt_rr / dt_none:.2f}x no_rec)",
                )
            )
        else:
            results.append(_fmt_result("recording", "recorded_run", "ticks/s", 0.0, "SKIPPED (pyarrow not installed)"))

        # 4. Legacy .pkl.gz stream recording via Pipeline.record()
        pipe_pkl = Pipeline("bench_rec_pkl")
        with pipe_pkl:
            src = _ScalarSrc() @ Rate(hz=100.0)
            sink = _ScalarSink() @ Rate(hz=100.0)
            pipe_pkl.connect(src, sink, sync=Latest())
        t0 = time.perf_counter()
        pipe_pkl.record(sink, tmp / "stream.pkl.gz", steps=ticks, dt=0.01)
        dt_pkl = time.perf_counter() - t0
        results.append(
            _fmt_result(
                "recording",
                "pkl_gz",
                "ticks/s",
                ticks / dt_pkl,
                f"{dt_pkl * 1e6 / ticks:.2f} us/tick",
            )
        )

        # 5. .mcap session recording (requires mcap)
        if find_spec("mcap") is not None:
            pipe_mcap, _, _ = _build_closed_loop_pipeline("bench_rec_mcap")
            t0 = time.perf_counter()
            pipe_mcap.run_logical(until, record=tmp / "session.mcap")
            dt_mcap = time.perf_counter() - t0
            results.append(
                _fmt_result(
                    "recording",
                    "mcap",
                    "ticks/s",
                    n_ticks / dt_mcap,
                    f"{dt_mcap * 1e6 / n_ticks:.2f} us/tick ({dt_mcap / dt_none:.2f}x no_rec)",
                )
            )
        else:
            results.append(_fmt_result("recording", "mcap", "ticks/s", 0.0, "SKIPPED (mcap not installed)"))

    return results


def run_cprofile(quick: bool) -> str:
    ticks = 1000 if quick else 5000
    buf = _io.StringIO()

    # Profile 1: Pipeline.step()
    pipe = Pipeline("prof_step")
    with pipe:
        src = _ScalarSrc() @ Rate(hz=100.0)
        sink = _ScalarSink() @ Rate(hz=100.0)
        pipe.connect(src, sink, sync=Latest())
    pipe.step(dt=0.01)
    pr_step = cProfile.Profile()
    pr_step.enable()
    for _ in range(ticks):
        pipe.step(dt=0.01)
    pr_step.disable()
    buf.write("=== cProfile: Pipeline.step() ===\n")
    pstats.Stats(pr_step, stream=buf).sort_stats("tottime").print_stats(15)

    # Profile 2: SimFlow closed-loop
    sim_ticks = 500 if quick else 1000
    pipe_sim, _, _ = _build_closed_loop_pipeline("prof_sim")
    pr_sim = cProfile.Profile()
    pr_sim.enable()
    pipe_sim.run_logical(sim_ticks * 0.01)
    pr_sim.disable()
    buf.write("=== cProfile: SimFlow closed-loop ===\n")
    pstats.Stats(pr_sim, stream=buf).sort_stats("tottime").print_stats(15)
    return buf.getvalue()


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark SimFlow and inline recording overhead.")
    parser.add_argument("--suite", default="all", choices=["all", "sim", "recording"])
    parser.add_argument("--quick", action="store_true", help="Run reduced iteration counts for fast checks.")
    parser.add_argument("--profile", action="store_true", help="Also run cProfile on Pipeline.step() and SimFlow.")
    parser.add_argument("--json", type=Path, default=None, help="Optional path to write JSON benchmark output.")
    args = parser.parse_args()

    suites = {
        "sim": bench_sim,
        "recording": bench_recording,
    }
    selected = list(suites.keys()) if args.suite == "all" else [args.suite]

    all_results: list[dict[str, Any]] = []
    for key in selected:
        all_results.extend(suites[key](args.quick))

    print("| Suite | Benchmark | Metric | Value | Detail |")
    print("| :--- | :--- | :--- | ---: | :--- |")
    for r in all_results:
        print(f"| {r['suite']} | {r['name']} | {r['metric']} | {r['value']:,.2f} | {r['detail']} |")

    if args.profile:
        print()
        print(run_cprofile(args.quick))

    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(all_results, indent=2) + "\n")


if __name__ == "__main__":
    main()
