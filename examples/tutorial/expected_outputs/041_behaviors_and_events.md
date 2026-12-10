# Expected Output: TUT-041 Behaviors and Events

## Run

```bash
pixi run python -m examples.tutorial.i_stream_programs.01_behaviors_and_events
```

## Expected Console Highlights

```text
=== Eager behavior samples ===
  t=0.5s speed=0.2 m/s margin=+0.3 m/s over_limit=False
  t=1.5s speed=0.8 m/s margin=-0.3 m/s over_limit=True
  t=2.5s speed=0.4 m/s margin=+0.1 m/s over_limit=False
=== Discrete events ===
  Pauses: [(1.5, 'pause')]
  Upward limit crossing at 1.0s
  Mode at 1.75s: pause
```
