"""
05_torch_batch_rows.py - Live Torch batches with stable row IDs

Track a per-robot hold as simulator rows reorder, leave, and rejoin.

Run:
  pixi run python -m examples.tutorial.i_stream_programs.05_torch_batch_rows
"""

from importlib.util import find_spec

from retriever import Behavior
from retriever.rt.step import step_program


def main() -> None:
    if find_spec("torch") is None:
        print("Skipping Torch batch rows because PyTorch is not installed.")
        return

    import torch

    speed = Behavior.sampled([0.0], [0.0])
    settled = (speed < 0.5).held_for(0.5)
    program = step_program(
        settled, inputs={"speed": speed}, schedule="tick", backend="torch", device="cpu"
    )

    # The values are in the order of the IDs on each tick.
    ticks = [
        (0.0, ["alpha", "beta"], [0.1, 0.9]),
        (0.5, ["beta", "alpha"], [0.1, 0.1]),       # Reorder the batch.
        (1.0, ["alpha", "gamma"], [0.1, 0.1]),      # Drop beta and add gamma.
        (1.5, ["beta", "gamma", "alpha"], [0.1, 0.1, 0.1]),  # Beta starts fresh.
    ]
    state = None

    print("=== Torch batch hold on CPU ===")
    for t, row_ids, speeds in ticks:
        state, output = program.step_batch(
            state, t, {"speed": torch.tensor(speeds, device="cpu")}, row_ids=row_ids
        )
        rows = ", ".join(
            f"{robot}={value}" for robot, value in zip(row_ids, output.data.tolist(), strict=True)
        )
        print(f"  t={t:.1f}s settled: {rows}")


if __name__ == "__main__":
    main()
