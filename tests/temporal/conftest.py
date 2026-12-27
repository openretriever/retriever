# SPDX-License-Identifier: Apache-2.0
import sys

import pytest


@pytest.fixture(autouse=True, scope="module")
def free_compiled_rules():
    """JAX keeps each compiled rule, and these tests compile more than a thousand."""
    yield
    if "jax" in sys.modules:
        sys.modules["jax"].clear_caches()
