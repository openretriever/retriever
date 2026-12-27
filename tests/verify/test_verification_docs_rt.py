# SPDX-License-Identifier: Apache-2.0
"""The verification pages run as written."""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SITE = ROOT / "docs-site/src/content/docs/concepts"
GUIDES = (ROOT / "docs/guide_verify.md", SITE / "temporal-verification.mdx")


@pytest.mark.parametrize("page", GUIDES, ids=lambda path: path.name)
def test_every_python_block_runs(page):
    blocks = re.findall(r"^```python\n(.*?)^```", page.read_text("utf-8"), re.S | re.M)
    assert blocks
    for block in blocks:
        exec(compile(block, page.name, "exec"), {})
