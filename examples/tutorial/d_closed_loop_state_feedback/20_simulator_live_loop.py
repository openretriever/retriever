"""
20_simulator_live_loop.py - Check rules while a simulator runs

A schema Binding names the simulator signals. The rules are compiled once
with step_program(schedule="tick"). A StepFlow then advances them one
physics step at a time. The simulator here is a plain Python loop. The same
pattern works with any step-based simulator: copy its values into the
columns on each step.

Run:
  pixi run python -m examples.tutorial.d_closed_loop_state_feedback.20_simulator_live_loop
"""

from retriever import Behavior
from retriever.flow import Flow, Latest, Pipeline, Rate, StepFlow, StepInput, StepOutput, Trigger
from retriever.rt.step import step_program
from retriever.sim import Binding

DT = 0.1


class PushedBox(Flow[None, StepInput]):
    """A box pushed for 0.3 s, then slowed by friction."""

    def reset(self) -> None:
        self.t, self.x, self.vx = 0.0, 0.0, 0.0

    def step(self, _) -> StepInput:
        sample = StepInput(t=round(self.t, 6), columns={"body/box/x": self.x, "body/box/vx": self.vx})
        force = 2.0 if self.t < 0.3 else -6.0 * self.vx
        self.vx = round(self.vx + force * DT, 6)
        self.x = round(self.x + self.vx * DT, 6)
        self.t += DT
        return sample


class Report(Flow[StepOutput, None]):
    def step(self, input: StepOutput) -> None:
        v = input.values
        early = f"{v['early']:.3f}" if v["early_ready"] else "-"
        print(f"  t={input.t:.1f}s  x={v['x']:.3f}  x at 0.2s={early}  "
              f"x at push end={v['push_end']:.3f}  phase={v['phase']}")


def main() -> None:
    # 1. A one-row schema Binding declares the signal paths. It holds no rollout data.
    sim = Binding.from_series([0.0], {"body/box/x": [0.0], "body/box/vx": [0.0]}, tick_rate=1 / DT)
    box = sim.body("box")

    # 2. Rules over those signals. The clock helpers follow the live steps.
    early = sim.reference(box.x, after=0.2)           # position 0.2 s after reset, once reached
    push_end = sim.frozen_after_reset(box.x, 0.3)     # position frozen 0.3 s after reset
    settled = (abs(box.vx) < 0.05).held_for(0.2)      # slow for at least 0.2 s
    phase = Behavior.select(settled, Behavior.constant("settled"), Behavior.constant("moving"))

    # 3. Compile once. The inputs are inferred from the Binding paths.
    program = step_program(
        {"x": box.x, "early": early.value, "early_ready": early.ready,
         "push_end": push_end.value, "phase": phase},
        schedule="tick",
    )
    print("Inputs:", sorted(program.inputs))

    # 4. Run the simulator and the rules together in a Pipeline.
    pipe = Pipeline("simulator_live_loop")
    simulator = PushedBox() @ Rate(hz=1 / DT)
    rules = StepFlow(program) @ Trigger("columns")
    report = Report() @ Trigger("values")
    pipe.connect(simulator, rules, sync=Latest())
    pipe.connect(rules, report, sync=Latest())

    print("=== Pushed box ===")
    try:
        for _ in range(10):
            pipe.step(dt=DT)
    finally:
        pipe.close_stepper()


if __name__ == "__main__":
    main()
