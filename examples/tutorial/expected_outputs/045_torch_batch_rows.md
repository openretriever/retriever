# Expected Output: TUT-045 Torch Batch Rows

## Run

```bash
pixi run python -m examples.tutorial.i_stream_programs.05_torch_batch_rows
```

## Expected Console Highlights

```text
=== Torch batch hold on CPU ===
  t=0.0s settled: alpha=False, beta=False
  t=0.5s settled: beta=False, alpha=True
  t=1.0s settled: alpha=True, gamma=False
  t=1.5s settled: beta=False, gamma=True, alpha=True
```

Without PyTorch installed, the script prints one line and exits successfully.

```
Skipping Torch batch rows because PyTorch is not installed.
```
