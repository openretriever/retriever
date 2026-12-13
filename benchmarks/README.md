# Retriever Core Benchmarks

Self-contained performance baselines for Retriever's Python authoring loop, compiled `StepProgram` batch execution (NumPy and Torch CPU/GPU), `Storage`, and payload delivery.

## Usage

```bash
# Quick smoke baseline (fast)
python benchmarks/run_benchmarks.py --suite all --quick

# Full baseline + JSON output
python benchmarks/run_benchmarks.py --suite all --json benchmarks/baseline.json

# Individual suites: step, batch, storage, ipc
python benchmarks/run_benchmarks.py --suite batch
```

Optional backends (`torch` CUDA/MPS, `pyarrow`) are benchmarked automatically when installed.
