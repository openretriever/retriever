# SPDX-License-Identifier: Apache-2.0
"""A batch needs 64-bit floats, and JAX reads this setting when it is imported."""

import os

os.environ.setdefault("JAX_ENABLE_X64", "1")
