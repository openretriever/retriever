# Expected Output: TUT-044 StepFlow in a Pipeline

## Run

```bash
pixi run python -m examples.tutorial.i_stream_programs.04_step_flow_in_pipeline
```

## Expected Console Highlights

```text
=== Simulator safety monitor ===
  [Simulator] t=0.0s clearance=0.8 m
  [Safety monitor] t=0.0s safe=True
  [Simulator] t=0.5s clearance=0.3 m
  [Safety monitor] t=0.5s safe=False
  [Simulator] t=1.0s clearance=0.7 m
  [Safety monitor] t=1.0s safe=True
```
