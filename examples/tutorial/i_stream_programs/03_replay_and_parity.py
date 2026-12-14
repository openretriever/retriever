"""
03_replay_and_parity.py - Replay and eager parity

Replay a recorded robot speed log and compare the same rule with eager sampling.

Run:
  pixi run python -m examples.tutorial.i_stream_programs.03_replay_and_parity
"""

from operator import eq

from retriever import Behavior
from retriever.rt.step import step_parity, step_program


def main() -> None:
    # Each recorded row contains logical time in seconds and speed in m/s.
    recorded = [(0.0, 0.0), (0.5, 0.3), (1.0, 0.4), (1.5, 0.0)]
    times, readings = zip(*recorded)
    speed = Behavior.sampled(times, readings)
    moving = speed > 0.1
    outputs = {"moving": moving, "moving_s": moving.held_time()}

    # Replay reads the compiled program's inputs from the recorded samples.
    program = step_program(outputs)
    _, replayed = program.replay(times)

    print("=== Recorded speed replay ===")
    for t, sample in zip(times, replayed, strict=True):
        print(f"  t={t:.1f}s moving={sample['moving']} moving_s={sample['moving_s']:.1f}")

    # step_parity compares each output at each tick against eager .at(t).
    parity = step_parity(outputs, times, equal=eq)
    print(f"  Eager parity: {parity.status} ({parity.compared} values across {parity.ticks} ticks)")
    if parity.status != "match":
        raise SystemExit(parity.reason or f"First mismatches: {parity.first_mismatch}")


if __name__ == "__main__":
    main()
