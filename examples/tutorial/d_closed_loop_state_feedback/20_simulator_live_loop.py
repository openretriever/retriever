"""
20_simulator_live_loop.py - Check rules while a simulator runs

A schema Binding names the simulator signals. The rules are compiled once
with step_program(schedule="tick"). SimFlow reads a committed sample and
advances the adapter, and StepFlow evaluates the rules at each sample time.
The tick schedule keeps the rules live after the one-row schema ends.

Run:
  pixi run python -m examples.tutorial.d_closed_loop_state_feedback.20_simulator_live_loop
"""

from retriever import Behavior
from retriever.flow import Flow, Latest, Pipeline, Rate, StepFlow, StepOutput, Trigger
from retriever.rt.step import step_program
from retriever.sim import Binding, SimEffects, SimFlow, SimSample

DT = 0.1


class PushedBox:
    """A box pushed for 0.3 s, then slowed by friction."""

    def __init__(self):
        self.tick = 0
        self.x = self.vx = self.force = 0.0

    def sample(self):
        t = round(self.tick * DT, 6)
        return SimSample(0, self.tick, t, {"body/box/x": self.x, "body/box/vx": self.vx})

    def apply(self, effects):
        self.force = dict(effects.writes)["force"]

    def advance(self):
        self.vx = round(self.vx + self.force * DT, 6)
        self.x = round(self.x + self.vx * DT, 6)
        self.tick += 1


def push(sample, _command):
    force = 2.0 if sample.time < 0.3 else -6.0 * sample.values["body/box/vx"]
    return SimEffects(sample.epoch, sample.tick, sample.time, sample.tick + 1, (("force", force),))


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
    plant = SimFlow(PushedBox(), push)
    plant.check_inputs(program)
    simulator = plant @ Rate(hz=1 / DT)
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
