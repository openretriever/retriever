from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
TUTORIAL_ROOT = REPO_ROOT / "examples" / "tutorial"


def test_simulator_live_loop_tutorial_matches_expected_output() -> None:
    expected_file = TUTORIAL_ROOT / "expected_outputs" / "046_simulator_live_loop.md"
    console_blocks = re.findall(
        r"^```text\n(.*?)^```$",
        expected_file.read_text(encoding="utf-8"),
        flags=re.MULTILINE | re.DOTALL,
    )
    assert console_blocks, f"No console output in {expected_file.name}"

    result = subprocess.run(
        [sys.executable, "-B", str(TUTORIAL_ROOT / "d_closed_loop_state_feedback" / "20_simulator_live_loop.py")],
        cwd=REPO_ROOT,
        env={**os.environ, "PYTHONPATH": str(REPO_ROOT / "src")},
        text=True,
        capture_output=True,
        check=False,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout == "".join(console_blocks)
