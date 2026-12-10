"""Fresh-interpreter checks for the authoring and execution import boundary."""

import pickle
from pathlib import Path
import subprocess
import sys

import pytest

import retriever
from retriever import flow, rt
from retriever.rt import step
from retriever.rt._step import _types, parity, program


_PACKAGE = Path(retriever.__file__).resolve().parent


def _run_python(code, *args):
    result = subprocess.run(
        [sys.executable, "-B", "-c", code, str(_PACKAGE.parent), *args],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize(
    "code",
    [
        "import retriever.flow; assert 'retriever.rt' not in sys.modules; assert 'torch' not in sys.modules",
        "import retriever.rt.step; assert 'torch' not in sys.modules; assert 'numpy' not in sys.modules",
        "import retriever.flow; import retriever.rt.step",
        "import retriever.rt.step; import retriever.flow",
    ],
    ids=["flow", "step", "flow-then-step", "step-then-flow"],
)
def test_import_boundaries_in_a_fresh_interpreter(code):
    _run_python("import sys; sys.path.insert(0, sys.argv[1]); " + code)


def _public_modules():
    modules = {"retriever"}
    for path in _PACKAGE.rglob("*.py"):
        parts = path.relative_to(_PACKAGE).with_suffix("").parts
        if parts[-1] == "__init__":
            parts = parts[:-1]
        if not any(part.startswith("_") for part in parts):
            modules.add(".".join(("retriever", *parts)))
    return sorted(modules)


@pytest.mark.parametrize("module", _public_modules())
def test_public_module_imports_independently(module):
    _run_python(
        "import importlib, sys; sys.path.insert(0, sys.argv[1]); importlib.import_module(sys.argv[2])",
        module,
    )


def test_step_exports_use_the_public_module_path():
    definitions = {
        "step_program": program.step_program,
        "StepProgram": program.StepProgram,
        "StepState": _types.StepState,
        "BatchState": _types.BatchState,
        "FirstTicks": _types.FirstTicks,
        "Masked": _types.Masked,
        "StepCompileError": _types.StepCompileError,
        "step_parity": parity.step_parity,
        "StepParity": parity.StepParity,
    }
    assert set(step.__all__) == set(definitions)
    assert len(step.__all__) == len(definitions)
    for name, definition in definitions.items():
        assert getattr(step, name) is definition
        assert definition.__module__ == "retriever.rt.step"
        assert pickle.loads(pickle.dumps(definition)) is definition
        assert not hasattr(flow, name)
        assert not hasattr(rt, name)
