# Expected Output: TUT-042 Live Step Program

## Run

```bash
pixi run python -m examples.tutorial.i_stream_programs.02_step_program_live
```

## Expected Console Highlights

```text
=== Live clearance check ===
  t=0.0s clearance=0.8 safe=True steady=False
  t=0.5s clearance=0.7 safe=True steady=True
  t=1.0s clearance=0.2 safe=False steady=False
  t=1.5s clearance=None safe=None steady=False
```

With PyTorch installed, two more lines appear.

```text
  First false: 1.0s
  First unknown: 1.5s
```
