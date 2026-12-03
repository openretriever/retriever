"""Simulator values as Retriever streams, for task and check programs.

A program reads simulator state only through a :class:`Binding`: named
accessors (``sim.device(name).key``, ``sim.body(name).pose``, ...) that return
leaf :class:`~retriever.flow.types.Behavior` streams on one evaluation
schedule. The leaves read their values from :class:`~retriever.storage.Storage`
columns and record their series path in ``expr.params["source"]``, so
:func:`sources` lists what an expression reads::

    from retriever.sim import Binding, pos, sources

    sim = Binding.from_series(times, {"body/box/pose": poses, "joint/lid/q": q})
    up = (pos(sim.body("box").pose)[2] > 0.1) & (sim.joint("lid").q > 0.5)
    sources(up)                       # ("body/box/pose", "joint/lid/q")

The binding needs numpy.
"""

from retriever.sim.binding import (
    KEYLESS,
    KINDS,
    Binding,
    Constant,
    Events,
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
from retriever.storage import sources

__all__ = [
    "Binding",
    "Constant",
    "Events",
    "Group",
    "InputNotAvailable",
    "KEYLESS",
    "KINDS",
    "LogEvent",
    "Sparse",
    "UnknownName",
    "ang",
    "lin",
    "pos",
    "quat",
    "sources",
]
