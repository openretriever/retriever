# SPDX-License-Identifier: Apache-2.0
"""Optional JAX transforms. All rule and transition semantics live in shared code."""

from dataclasses import dataclass, fields
from functools import lru_cache

import jax
import jax.numpy as jnp
import numpy as np

from ._array import Arrays
from ._clock import Clock
from ._result import TemporalBatchResult
from ._truth import TruthArray


def _check_version(runtime):
    if getattr(runtime, "__version_info__", ())[:3] < (0, 10, 2):
        raise ImportError(f"JAX >= 0.10.2 is required, found {runtime.__version__}")


_check_version(jax)


@dataclass(frozen=True, slots=True, eq=False)
class _StaticNode:
    """Keep bound nodes alive and compare by identity, as the evaluator does.

    Behavior equality builds another expression. A bare expr still contains
    symbolic operands and cannot distinguish two explicitly bound leaves.
    """

    node: object

    def __hash__(self):
        return id(self.node)

    def __eq__(self, other):
        return isinstance(other, _StaticNode) and self.node is other.node


def device(value):
    if value is None or isinstance(value, jax.Device):
        return value
    platform, _, index = str(value).partition(":")
    if platform not in ("gpu", "cuda", "cpu", "tpu") or (
        index and not index.isdecimal()
    ):
        raise ValueError("expected a JAX device such as jax:gpu:0")
    return jax.devices("gpu" if platform == "cuda" else platform)[int(index or 0)]


def _register(cls, *static):
    jax.tree_util.register_dataclass(
        cls,
        data_fields=[f.name for f in fields(cls) if f.name not in static],
        meta_fields=static,
    )


jax.tree_util.register_pytree_node(
    TruthArray, lambda x: ((x.codes,), None), lambda _, xs: TruthArray._wrap(xs[0])
)
_register(TemporalBatchResult, "rule_names", "backend")


# A clock without a host copy stays inside one evaluation, so it is never flattened.
# Never retain compiled window plans here.
jax.tree_util.register_pytree_node(
    Clock,
    lambda clock: ((clock._times,), clock._host.tobytes()),
    lambda data, xs: Clock._wrap(xs[0], np.frombuffer(data)),
)


def evaluate(rules, keys, reductions, temperature, types, values, times, active, held):
    """Only names and Boolean-comparable graph keys cross the static boundary."""
    program = _program(
        tuple((name, _StaticNode(node)) for name, node in rules),
        tuple(k if isinstance(k, str) else _StaticNode(k) for k in keys),
        reductions,
        temperature,
        types,
    )
    return program(values, times, active, held)


@lru_cache(maxsize=32, typed=True)
def _program(rules, keys, reductions, temperature, types):
    """Lower scalar constants into the program, even on direct array calls.

    This cache holds the returned function, and that function holds the rules. JAX keeps
    its compiled programs while the function lives. So without a limit, a caller that
    builds new rules for each call would run out of memory. The key is typed, because a
    temperature of np.longdouble(1) equals 1.0, but JAX refuses it.
    An equal rule that is built again compiles again. A key from the structure of a rule
    would need proof that two different rules never share it: a bound stream is known only
    by its identity, and 1, 1.0 and True, or 0.0 and -0.0, are equal in Python.
    """
    from ._evaluator import _execute

    rules = {name: key.node for name, key in rules}
    keys = [k.node if isinstance(k, _StaticNode) else k for k in keys]

    @jax.jit
    def run(values, times, active, held):
        return _execute(
            Arrays(jnp),
            rules,
            dict(zip(keys, values, strict=True)),
            times,
            active,
            dict(reductions),
            temperature,
            dict(types),
            held,
        )

    return run
