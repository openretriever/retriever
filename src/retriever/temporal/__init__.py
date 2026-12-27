# SPDX-License-Identifier: Apache-2.0
"""Rules over time, for a live stream and for a finished recording.

These rules read the samples so far. Use them live or in a batch: ``always``,
``eventually``, ``implies``, ``since``, ``once_within``, ``held_for``,
``sustained_until``, ``sequence`` and ``in_order``.

``until``, ``first`` and ``first_before`` need the finished recording.
``evaluate_batch`` checks every rule on recordings, which ``input_signal`` names.

Without NumPy this package can still be imported, but every rule needs NumPy to run.
"""

from retriever.flow.types import Behavior, always, sequence

from ._rules import eventually, implies, in_order, once_within, since, sustained_until

held_for = Behavior.held_for
del Behavior

__all__ = [
    "TemporalBatchResult",
    "TruthArray",
    "always",
    "evaluate_batch",
    "eventually",
    "first",
    "first_before",
    "held_for",
    "implies",
    "in_order",
    "input_signal",
    "once_within",
    "prepare_clock",
    "sequence",
    "since",
    "sustained_until",
    "until",
]

try:
    from ._clock import prepare_clock
    from ._evaluator import evaluate_batch
    from ._expressions import first, first_before, input_signal, until
    from ._result import TemporalBatchResult
    from ._truth import TruthArray
except ModuleNotFoundError as error:
    if error.name != "numpy":
        raise
    _absent = [name for name in __all__ if name not in globals()]
    # A star import then gives the live rules.
    __all__ = [name for name in __all__ if name not in _absent]

    def __getattr__(name):
        if name in _absent:
            raise ImportError(
                f"retriever.temporal.{name} needs NumPy. "
                "Install it with `pip install 'retriever-core[temporal]'`."
            )
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
