# SPDX-License-Identifier: Apache-2.0
"""verify imports temporal, temporal imports flow, and never the other way round."""

import ast
import re
from importlib.util import resolve_name
from pathlib import Path

import pytest

import retriever.flow

FLOW = Path(retriever.flow.__file__).parent
TEMPORAL = FLOW.parent / "temporal"
ABOVE_TEMPORAL = re.compile(r"retriever\.(?!(flow|types|temporal)\b)\w+(\.\w+)*")
ABOVE_FLOW = re.compile(r"retriever\.(temporal|verify)(\.\w+)*")


def imported(source, package="retriever.temporal"):
    """Every module path a source file names, also inside functions and strings."""
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            yield from (alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            name = "." * node.level + (node.module or "")
            base = resolve_name(name, package) if node.level else name
            yield base
            yield from (f"{base}.{alias.name}" for alias in node.names)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            yield node.value


@pytest.mark.parametrize(
    "root,modules,refused",
    [
        (TEMPORAL, {"_evaluator.py", "_jax.py"}, ABOVE_TEMPORAL),
        (FLOW, {"types.py"}, ABOVE_FLOW),
    ],
)
def test_a_package_never_imports_a_higher_one(root, modules, refused):
    # Parse the files, so optional backends are covered without installing them.
    files = sorted(root.rglob("*.py"))
    assert modules <= {path.name for path in files}
    found = {
        path.name: names
        for path in files
        if (
            names := [
                name
                for name in imported(path.read_text(), f"retriever.{root.name}")
                if refused.fullmatch(name)
            ]
        )
    }
    assert found == {}


@pytest.mark.parametrize(
    "source",
    [
        "import retriever.verify",
        "import retriever.verify.table as t",
        "from retriever import verify",
        "from .. import verify",
        "from ..verify._protocol import scan",
        "def f():\n    from retriever.verify.table import StageResult",
        "import_module('retriever.verify.table')",
    ],
)
def test_the_check_sees_every_import_form(source):
    assert any(ABOVE_TEMPORAL.fullmatch(name) for name in imported(source))
