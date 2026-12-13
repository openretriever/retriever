# Expected Output: TUT-046 Simulator Live Loop

## Run

```bash
pixi run python -m examples.tutorial.d_closed_loop_state_feedback.20_simulator_live_loop
```

## Expected Console Highlights

```text
Inputs: ['body/box/vx', 'body/box/x']
=== Pushed box ===
  t=0.0s  x=0.000  x at 0.2s=-  x at push end=0.000  phase=moving
  t=0.1s  x=0.020  x at 0.2s=-  x at push end=0.020  phase=moving
  t=0.2s  x=0.060  x at 0.2s=0.060  x at push end=0.060  phase=moving
  t=0.3s  x=0.120  x at 0.2s=0.060  x at push end=0.120  phase=moving
  t=0.4s  x=0.144  x at 0.2s=0.060  x at push end=0.120  phase=moving
  t=0.5s  x=0.154  x at 0.2s=0.060  x at push end=0.120  phase=moving
  t=0.6s  x=0.157  x at 0.2s=0.060  x at push end=0.120  phase=moving
  t=0.7s  x=0.159  x at 0.2s=0.060  x at push end=0.120  phase=moving
  t=0.8s  x=0.160  x at 0.2s=0.060  x at push end=0.120  phase=settled
  t=0.9s  x=0.160  x at 0.2s=0.060  x at push end=0.120  phase=settled
```
