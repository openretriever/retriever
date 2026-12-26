from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "examples" / "tutorial" / "e_resource_and_sync" / "02_synchronization.py"
BUNDLE = re.compile(r"\[Native\] Bundled! det=obj_(\d+) @ ([\d.]+) seg=mask_(\d+) @ ([\d.]+)")


def test_synchronization_tutorial_bundles_pairs_with_equal_stamps() -> None:
    result = subprocess.run(
        [sys.executable, "-B", str(SCRIPT)],
        cwd=REPO_ROOT,
        env={**os.environ, "PYTHONPATH": str(REPO_ROOT / "src")},
        text=True,
        capture_output=True,
        check=False,
        timeout=60,
    )
    # The runtime writes the lines that a node prints to its log on stderr.
    output = result.stdout + result.stderr
    assert result.returncode == 0, output

    # A crashed node does not change the exit code, so count the bundles. The
    # count depends on the start-up time. The tutorial makes about 5 in 3 seconds.
    bundles = BUNDLE.findall(output)
    assert len(bundles) >= 2, output
    assert output.count("Bundled!") == len(bundles), output

    for det_id, det_stamp, seg_id, seg_stamp in bundles:
        assert det_id == seg_id, output
        assert det_stamp == seg_stamp, output

    # Every frame gives one bundle, in order.
    assert [int(det_id) for det_id, *_ in bundles] == list(range(1, len(bundles) + 1)), output
