"""Simulator values as Retriever streams, for check programs.

A program reads simulator state only through a :class:`Binding`: named
accessors (``sim.device(name).key``, ``sim.body(name).pose``, ...) that return
leaf :class:`~retriever.flow.types.Behavior` streams on one evaluation
schedule. The leaves read their values from :class:`~retriever.storage.Storage`
columns and record their series path in ``expr.params["source"]``, so
:func:`sources` lists what an expression reads::

    from retriever.sim import Binding, pos, sources

    sim = Binding.from_series(times, {"body/b1/pose": poses, "joint/j1/q": q})
    up = (pos(sim.body("b1").pose)[2] > 0.1) & (sim.joint("j1").q > 0.5)
    sources(up)                       # ("body/b1/pose", "joint/j1/q")
    ref, ready = sim.reference(sim.body("b1").pose, after=1.0)   # captured 1 s after reset

Clock helpers (:mod:`retriever.sim.clock`) take ticks explicitly; a binding
supplies the ticks of a named clock (``"rows"``, ``"frames"``, or one an
adapter registers with :meth:`Binding.add_clock`).

Event alignment (:mod:`retriever.sim.events`) pairs a reference event list
with a derived one, kind by kind, with a latency and a time tolerance per kind.

The binding needs numpy.
"""

from retriever.sim.binding import (
    Binding,
    Constant,
    EventLog,
    Group,
    InputNotAvailable,
    LogEvent,
    Sparse,
    UnknownName,
    ang,
    lin,
    pos,
    quat,
)
from retriever.sim.clock import Reference, elapsed, frozen_after_reset, previous_sample, rate_ticks, reference
from retriever.sim.source import SimAdapter, SimEffects, SimSample, SimSource
from retriever.sim._flow import SimFlow
from retriever.storage import sources

__all__ = [
    "Binding",
    "Constant",
    "EventLog",
    "Group",
    "InputNotAvailable",
    "LogEvent",
    "Reference",
    "SimAdapter",
    "SimEffects",
    "SimFlow",
    "SimSample",
    "SimSource",
    "Sparse",
    "UnknownName",
    "ang",
    "elapsed",
    "frozen_after_reset",
    "lin",
    "pos",
    "previous_sample",
    "quat",
    "rate_ticks",
    "reference",
    "sources",
]
