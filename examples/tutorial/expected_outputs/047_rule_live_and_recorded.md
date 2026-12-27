# Expected Output: TUT-047 Rule Live and Recorded

## Run

```bash
pixi run python -m examples.tutorial.i_stream_programs.06_rule_live_and_recorded
```

## Expected Console Highlights

```text
=== Live: the verdict so far ===
  t=0.0s force=3.0 N gentle=True
  t=0.1s force=4.0 N gentle=True
  t=0.2s force=8.0 N gentle=False
=== Recorded: one verdict for each episode ===
  [3.0, 4.0, 4.5] -> pass
  [3.0, nan, 4.5] -> unknown
  [3.0, nan, 8.0] -> fail
```
