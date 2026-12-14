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


def test_step_exports_use_the_original_definitions():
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
    for name, definition in definitions.items():
        assert getattr(step, name) is definition
        assert pickle.loads(pickle.dumps(definition)) is definition
        assert not hasattr(flow, name)
        assert not hasattr(rt, name)


def test_step_star_import_in_a_fresh_interpreter():
    _run_python("""
import sys
sys.path.insert(0, sys.argv[1])
from retriever.rt import step

namespace = {}
exec("from retriever.rt.step import *", namespace)
del namespace["__builtins__"]
assert namespace == {
    "IOStep": step.IOStep,
    "IOView": step.IOView,
    "step_program": step.step_program,
    "StepProgram": step.StepProgram,
    "StepState": step.StepState,
    "BatchState": step.BatchState,
    "FirstTicks": step.FirstTicks,
    "Masked": step.Masked,
    "StepCompileError": step.StepCompileError,
    "StepInputError": step.StepInputError,
    "StepInputTypeError": step.StepInputTypeError,
    "step_parity": step.step_parity,
    "StepParity": step.StepParity,
}
""")


def test_step_parity_type_hints_in_a_fresh_interpreter():
    _run_python("""
import sys
from typing import Literal, get_type_hints
sys.path.insert(0, sys.argv[1])
from retriever.rt.step import StepParity

assert get_type_hints(StepParity)["status"] == Literal["match", "mismatch", "incomplete"]
""")


@pytest.mark.parametrize("name", ["StepProgram", "StepParity", "Masked", "StepState", "BatchState", "FirstTicks"])
def test_step_class_source_in_a_fresh_interpreter(name):
    _run_python("""
import inspect
import sys
sys.path.insert(0, sys.argv[1])
from retriever.rt import step

name = sys.argv[2]
assert inspect.getsource(getattr(step, name)).startswith(f"class {name}")
""", name)


def test_step_states_round_trip_through_pickle():
    state = step.StepState(1.5, (2, None))
    for value in (state, step.BatchState(state, ("row",))):
        restored = pickle.loads(pickle.dumps(value))
        assert type(restored) is type(value)
        assert restored == value
