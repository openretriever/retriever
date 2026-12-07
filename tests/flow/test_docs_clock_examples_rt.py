"""Docs clock examples parse and construct; ``...`` placeholders skipped."""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

from retriever.flow.clock import Hybrid, Rate, Synchronized, Tick, Trigger

REPO_ROOT = Path(__file__).resolve().parents[2]
DOCS_ROOT = REPO_ROOT / "docs-site" / "src" / "content" / "docs"

CLOCKS = {
    "Rate": Rate,
    "Tick": Tick,
    "Trigger": Trigger,
    "Hybrid": Hybrid,
    "Synchronized": Synchronized,
}

_FENCE = re.compile(r"^```(\w*)[^\n]*\n(.*?)^```", re.S | re.M)
_INLINE = re.compile(r"`([^`\n]+)`")
_INLINE_CLOCK = re.compile(r"^(?:@\s*)?(%s)\(.*\)$" % "|".join(CLOCKS))


def _clock_calls(tree: ast.AST):
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in CLOCKS
        ):
            yield node


def _has_placeholder(node: ast.AST) -> bool:
    return any(
        isinstance(n, ast.Constant) and n.value is Ellipsis for n in ast.walk(node)
    )


def _literal_args(call: ast.Call) -> bool:
    try:
        for arg in [*call.args, *(kw.value for kw in call.keywords)]:
            ast.literal_eval(arg)
    except ValueError:
        return False
    return all(kw.arg is not None for kw in call.keywords)


def _collect_examples():
    """(location, source) per concrete clock expression."""
    examples = []
    for path in sorted(DOCS_ROOT.rglob("*.md*")):
        rel = path.relative_to(REPO_ROOT)
        text = path.read_text(encoding="utf-8")

        for fence in _FENCE.finditer(text):
            if fence.group(1) not in ("python", "py"):
                continue
            line = text.count("\n", 0, fence.start(2)) + 1
            block = fence.group(2)
            try:
                tree = ast.parse(block)
            except SyntaxError as exc:
                examples.append((f"{rel}:{line + (exc.lineno or 1) - 1}", block))
                continue
            for call in _clock_calls(tree):
                if _has_placeholder(call) or not _literal_args(call):
                    continue
                examples.append(
                    (
                        f"{rel}:{line + call.lineno - 1}",
                        ast.get_source_segment(block, call),
                    )
                )

        prose = _FENCE.sub(lambda m: "\n" * m.group(0).count("\n"), text)
        for span in _INLINE.finditer(prose):
            expr = span.group(1).strip().lstrip("@").strip()
            if not _INLINE_CLOCK.match(expr) or "..." in expr:
                continue
            line = prose.count("\n", 0, span.start()) + 1
            examples.append((f"{rel}:{line}", expr))
    return examples


EXAMPLES = _collect_examples()


def test_docs_contain_clock_examples():
    assert DOCS_ROOT.is_dir()
    names = {src.split("(", 1)[0] for _, src in EXAMPLES}
    assert {"Rate", "Trigger", "Hybrid"} <= names


@pytest.mark.parametrize(
    ("location", "source"), EXAMPLES, ids=[loc for loc, _ in EXAMPLES]
)
def test_docs_clock_example_constructs(location: str, source: str):
    try:
        code = compile(source, location, "eval")
    except SyntaxError as exc:
        pytest.fail(f"{location}: clock example does not parse: {source!r} ({exc.msg})")
    clock = eval(code, {"__builtins__": {}}, dict(CLOCKS))
    assert isinstance(clock, tuple(CLOCKS.values())), f"{location}: {source!r}"
