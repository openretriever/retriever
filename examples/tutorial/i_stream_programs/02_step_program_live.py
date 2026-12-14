"""
02_step_program_live.py - Live stream evaluation

Compile a robot clearance check and advance it with one reading per tick.
With PyTorch installed, record when the check first fails or goes unknown.

Run:
  pixi run python -m examples.tutorial.i_stream_programs.02_step_program_live
"""

from importlib.util import find_spec

from retriever import Behavior
from retriever.rt.step import step_program


def main() -> None:
    # This sample declares the input. The live loop supplies the actual values.
    clearance = Behavior.sampled([0.0], [0.0])
    safe = clearance >= 0.5
    inputs = {"clearance": clearance}
    readings = [(0.0, 0.8), (0.5, 0.7), (1.0, 0.2), (1.5, None)]
    program = step_program(
        {"safe": safe, "steady": safe.held_for(0.5)}, inputs=inputs, schedule="tick"
    )
    state = program.init()

    print("=== Live clearance check ===")
    for t, reading in readings:
        state, out = program.step(state, t, {"clearance": reading})
        print(f"  t={t:.1f}s clearance={reading} safe={out['safe']} steady={out['steady']}")

    if find_spec("torch") is None:
        return

    # First-tick records use a Torch batch. Here it has one robot.
    diagnostic = step_program(
        {"safe": safe}, inputs=inputs, schedule="tick",
        backend="torch", device="cpu", record_first=["safe"],
    )
    batch_state = None
    for t, reading in readings:
        column = None if reading is None else [reading]
        batch_state, _ = diagnostic.step_batch(
            batch_state, t, {"clearance": column}, row_ids=["robot"]
        )
    first = diagnostic.first_ticks(batch_state)["safe"]
    print(f"  First false: {first.first_false.item():.1f}s")
    print(f"  First unknown: {first.first_unknown.item():.1f}s")


if __name__ == "__main__":
    main()
