from __future__ import annotations

import os
import re
import subprocess
import sys
from importlib.util import find_spec
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
TUTORIAL_ROOT = REPO_ROOT / "examples" / "tutorial"
HAS_TORCH = find_spec("torch") is not None


@pytest.mark.parametrize(
    ("number", "slug"),
    [
        (1, "behaviors_and_events"),
        (2, "step_program_live"),
        (3, "replay_and_parity"),
        (4, "step_flow_in_pipeline"),
        pytest.param(
            5, "torch_batch_rows",
            marks=pytest.mark.skipif(not HAS_TORCH, reason="PyTorch is not installed"),
        ),
        (6, "rule_live_and_recorded"),
    ],
)
def test_stream_program_tutorial_matches_expected_output(number: int, slug: str) -> None:
    script = TUTORIAL_ROOT / "i_stream_programs" / f"{number:02d}_{slug}.py"
    # The simulator tutorial has number 046.
    page = number + 40 if number < 6 else number + 41
    expected_file = TUTORIAL_ROOT / "expected_outputs" / f"{page:03d}_{slug}.md"
    console_blocks = re.findall(
        r"^```text\n(.*?)^```$",
        expected_file.read_text(encoding="utf-8"),
        flags=re.MULTILINE | re.DOTALL,
    )
    assert console_blocks, f"No console output in {expected_file.name}"
    if number == 2 and not HAS_TORCH:
        console_blocks = console_blocks[:1]  # The second block is the Torch diagnostic.

    result = subprocess.run(
        [sys.executable, "-B", str(script)],
        cwd=REPO_ROOT,
        env={**os.environ, "PYTHONPATH": str(REPO_ROOT / "src")},
        text=True,
        capture_output=True,
        check=False,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout == "".join(console_blocks)
