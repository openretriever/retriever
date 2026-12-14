"""
04_step_flow_in_pipeline.py - A safety monitor in a Pipeline

Feed simulated robot readings to a StepFlow and report the monitor's result.

Run:
  pixi run python -m examples.tutorial.i_stream_programs.04_step_flow_in_pipeline
"""

from retriever import Behavior
from retriever.flow import Flow, Latest, Pipeline, Rate, StepFlow, StepInput, StepOutput, Trigger
from retriever.rt.step import step_program


class Simulator(Flow[None, StepInput]):
    def reset(self) -> None:
        self.tick = 0

    def step(self, _) -> StepInput:
        clearance = (0.8, 0.3, 0.7)[self.tick]
        t = self.tick * 0.5
        self.tick += 1
        print(f"  [Simulator] t={t:.1f}s clearance={clearance:.1f} m")
        return StepInput(t=t, columns={"clearance": clearance})


class SafetyReport(Flow[StepOutput, None]):
    def step(self, input: StepOutput) -> None:
        print(f"  [Safety monitor] t={input.t:.1f}s safe={input.values['safe']}")


def main() -> None:
    clearance = Behavior.sampled([0.0], [0.0])
    program = step_program(
        {"safe": clearance >= 0.5}, inputs={"clearance": clearance}, schedule="tick"
    )
    pipe = Pipeline("simulator_safety_monitor")
    simulator = Simulator() @ Rate(hz=2)
    monitor = StepFlow(program) @ Trigger("columns")
    report = SafetyReport() @ Trigger("values")
    pipe.connect(simulator, monitor, sync=Latest())
    pipe.connect(monitor, report, sync=Latest())

    print("=== Simulator safety monitor ===")
    try:
        for _ in range(3):
            pipe.step(dt=0.5)
    finally:
        pipe.close_stepper()


if __name__ == "__main__":
    main()
