# SPDX-License-Identifier: Apache-2.0
"""Optional JAX transforms for stage tables. Import only for JAX arrays."""

import jax
import jax.numpy as jnp

from retriever.temporal._array import Arrays
from retriever.temporal._jax import _register

from ._protocol import ProtocolSummary
from .table import CompiledSpecTable, StageResult

_register(
    CompiledSpecTable,
    "task_names",
    "predicate_names",
    "stage_names",
    "rule_names",
    "robot_names",
)
_register(StageResult)
_register(ProtocolSummary, "rule_names", "stage_names", "robot_names")


@jax.jit
def predicates(table, samples, ids):
    return table._predicates(Arrays(jnp), samples, ids)


@jax.jit
def scan_table(table, samples, ids):
    """Vectorize the same state update used by the eager reference."""
    a = Arrays(jnp)
    return jax.vmap(lambda lane, k: table._run(a, lane, k))(samples, ids)
