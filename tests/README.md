# Retriever Test Suite

Tests are organized to mirror `src/retriever/` 1-to-1 by subsystem:

- `flow/`, `hub/`, `ir/`, `recording/`, `rt/`, `sim/`, `storage/`, `typing/` — subsystem unit and integration suites
- `packaging/` — public API surface, module migration, and release hygiene checks
- `examples/` — tutorial and example smoke tests
- `fixtures/`, `images/` — shared test fixtures and image assets

## Naming Convention

`pyproject.toml` sets `python_files = ["test_*_rt.py"]`. Only `test_*_rt.py` files are collected as part of the maintained suite.

## Common Commands

```bash
# Run the full suite
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest tests -q

# Run a single subsystem or file
PYTHONPATH=src python -m pytest tests/rt/ -v
PYTHONPATH=src python -m pytest tests/flow/test_adapter_reset_rt.py -v
```
