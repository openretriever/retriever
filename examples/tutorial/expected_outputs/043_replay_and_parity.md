# Expected Output: TUT-043 Replay and Parity

## Run

```bash
pixi run python -m examples.tutorial.i_stream_programs.03_replay_and_parity
```

## Expected Console Highlights

```text
=== Recorded speed replay ===
  t=0.0s moving=False moving_s=0.0
  t=0.5s moving=True moving_s=0.0
  t=1.0s moving=True moving_s=0.5
  t=1.5s moving=False moving_s=0.0
  Eager parity: match (8 values across 4 ticks)
```
