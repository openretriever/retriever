"""Simulator values bound as Retriever streams: :class:`Binding`.

A binding maps *series paths* to leaf streams. A program reads a binding only
through named accessors, so the same program runs on an in-memory series dict
(:meth:`Binding.from_series`) and on a :class:`~retriever.storage.Storage`
(:meth:`Binding.from_storage`)::

    sim = Binding.from_series(times, {"joint/j1/q": q, "body/b1/pose": pose})
    sim = Binding.from_storage(store)                 # columns "joint.j1.q", "body.b1.pose", ...

    lifted = sim.joint("j1").q > 0.5                 # a Behavior on the binding's schedule
    above = pos(sim.body("b1").pose)[2] > 0.1

Accessors and their series paths (``/`` for :meth:`~Binding.from_series`;
:meth:`~Binding.from_storage` uses the storage's dotted column names):

| Accessor | Series path |
|---|---|
| ``sim.device(name).<key>`` | ``device/<name>/<key>`` |
| ``sim.device(name).items(key, names, field=None, default=None)`` | ``device/<name>/<key>``, one dict per time |
| ``sim.device(name).events(kind, optional=False)`` | ``events/<name>/<kind>`` |
| ``sim.events(*, devices=None, kinds=None, optional=False)`` | every ``events/...`` path, merged |
| ``sim.object(name).pose`` | ``object/<name>/pose`` |
| ``sim.body(name).pose`` / ``.vel`` | ``body/<name>/pose``, ``body/<name>/vel`` |
| ``sim.group(kind, name)[key]`` | ``<kind>/<name>/<key>`` |
| ``sim.joint(name).q`` / ``.qd`` | ``joint/<name>/q``, ``joint/<name>/qd`` |
| ``sim.contact(a, b).force`` | ``contact/<a>|<b>/force`` |
| ``sim.observer(name).<key>`` | ``observer/<name>/<key>`` |
| ``sim.value(kind, name)`` | ``<kind>/<name>`` (no key) |

A name or key that the binding does not have raises :class:`UnknownName` at
once, with the valid names of that kind.

Values. A series is an array with a leading time axis (one entry per time), a
:class:`Sparse` ``(rows, values)`` for a value recorded only at some rows
(missing at the other rows), a scalar or :class:`Constant` for a constant, or a
list of ``(time, payload)`` pairs for events. Every leaf reads its values from
a storage column, so the missing-value rule is the one of
:meth:`Storage.behavior <retriever.storage.Storage.behavior>`: NaN in a float
array and null (masked) elements are missing. A pose is a 7-vector
``(px, py, pz, qx, qy, qz, qw)`` (scalar-last quaternion); a velocity is a
6-vector ``(vx, vy, vz, wx, wy, wz)`` (linear first). :func:`pos`,
:func:`quat`, :func:`lin` and :func:`ang` take their parts.

Device state keyed by item. A device key whose value at each time is a dict
keyed by an item name (optionally a dict of fields per item) is read with
:meth:`Group.items`: the signal has a leading item axis in the order of
``names``. An absent item (or field) gives ``default`` (``None``: missing); a
``None`` value is missing; a time with no dict makes every item missing.

Event logs. ``events(kind)`` raises :class:`UnknownName` when the kind never
fired; with ``optional=True`` it gives an empty stream (the device must
exist). ``sim.events(...)`` merges several devices and kinds into one stream of
``(time, LogEvent(device, kind, payload))`` in emit order: by time, then by the
recorded order (``event_order``), else by the order of the event paths in the
series dict and the order within each list.

One evaluation schedule. ``on`` chooses the times at which every leaf of the
binding is scheduled, that is, when memory operations (``held_for``,
``latch``, ...) sample: ``"rows"`` (every time), ``"frames"`` (the rows that
hold sparse values) or a sorted array of times. Values do not depend on
``on``: the value at time ``t`` is the entry of the last row at or before
``t`` (missing for a sparse value if that row has none).

Named clocks. A rule that needs a clock of its own (a reference captured at
the first sample after a settle time, the previous sample, a reference frozen
after reset) calls :meth:`Binding.reference`, :meth:`Binding.previous_sample`
or :meth:`Binding.frozen_after_reset` with a clock *name*. ``"rows"`` and
``"frames"`` are built in; an adapter adds the clocks of its source with
:meth:`Binding.add_clock`. The helpers are in :mod:`retriever.sim.clock`.
Elapsed time since reset is ``t - reset_time``, or whole ticks over
``tick_rate`` when the binding has one (:func:`retriever.sim.clock.elapsed`).

Sources. Every leaf records its series path in ``expr.params["source"]``
(:meth:`Group.items` also records ``items`` and ``field``; a sparse leaf
records ``sparse=True``), and an event list (:class:`EventLog`) has
``.source``. :func:`retriever.storage.sources` lists the paths an expression
reads; :meth:`Binding.reads_frames` tells whether it reads a sparse leaf of
that binding.
A kind listed in ``unavailable`` binds every path of that kind to an input
that raises :class:`InputNotAvailable` when it is sampled.

The binding needs numpy.
"""

from __future__ import annotations

from collections import abc
from itertools import chain, repeat
import operator
from types import MappingProxyType
from typing import Any, Callable, Iterable, Mapping, NamedTuple, Optional, Sequence

import numpy as np

import retriever
from retriever.flow import _behavior_values as _bv
from retriever.flow._stream_walk import walk_streams
from retriever.flow.types import Behavior, StreamExpr, TimedBuffer
from retriever.sim.clock import (Reference, _hz, _leaf_types, _real_scalar, _real_times, _real_values, _ticks,
                                 frozen_after_reset, previous_sample, rate_ticks, reference)
from retriever.sim.events import _event_time
from retriever.storage import Column, Storage

__all__ = [
    "Binding",
    "Constant",
    "EventLog",
    "Group",
    "InputNotAvailable",
    "LogEvent",
    "Sparse",
    "UnknownName",
    "ang",
    "lin",
    "pos",
    "quat",
]


# -- pose and velocity parts ---------------------------------------------------


def pos(pose: Any) -> Any:
    """Position ``(px, py, pz)`` of a pose 7-vector."""
    return pose[0:3]


def quat(pose: Any) -> Any:
    """Quaternion ``(qx, qy, qz, qw)``, scalar last, of a pose 7-vector."""
    return pose[3:7]


def lin(vel: Any) -> Any:
    """Linear velocity ``(vx, vy, vz)`` of a velocity 6-vector."""
    return vel[0:3]


def ang(vel: Any) -> Any:
    """Angular velocity ``(wx, wy, wz)`` of a velocity 6-vector."""
    return vel[3:6]


# -- errors and series entries ---------------------------------------------------


class UnknownName(KeyError, AttributeError):
    """A name that the binding does not have. The message lists the valid names."""

    def __str__(self) -> str:
        return str(self.args[0]) if self.args else ""


class InputNotAvailable(LookupError):
    """A value that this binding does not contain (for example a kind listed as unavailable)."""


class Sparse(NamedTuple):
    """A value recorded only at some rows: ``values[k]`` belongs to row ``rows[k]``."""

    rows: Any
    values: Any


class Constant(NamedTuple):
    """A constant series entry (an array or dict too): the same value at every time."""

    value: Any


class LogEvent(NamedTuple):
    """One entry of a merged event log (:meth:`Binding.events`)."""

    device: str
    kind: str
    payload: Any


class EventLog(TimedBuffer):
    """An event list (``TimedBuffer``) that records where its events come from.

    ``source`` is the event path (``events/<device>/<kind>``), or a tuple of
    paths for a merged log. ``map`` and ``filter`` keep the source; the events
    themselves are unchanged.
    """

    def __init__(self, data: Any = None, source: Any = None) -> None:
        super().__init__(data)
        object.__setattr__(self, "source", source)

    def map(self, fn: Any) -> "EventLog":  # type: ignore[override]
        return EventLog(super().map(fn), self.source)

    def filter(self, pred: Any) -> "EventLog":  # type: ignore[override]
        return EventLog(super().filter(pred), self.source)


_ABSENT = object()


# -- helpers -----------------------------------------------------------------------


def _sourced(value: Behavior, source: str, **extra: Any) -> Behavior:
    """``value`` with ``source`` (and ``extra``) recorded in its expression's params.

    The sample function and the schedule object are kept, so values and
    schedules do not change; so are the operation, the operands, ``dtype``
    and ``shape``.
    """
    e = value.expr
    params = dict(e.params) if e is not None else {}
    params.update(source=source, **extra)
    expr = StreamExpr(e.op if e is not None else "input", e.operands if e is not None else (),
                      MappingProxyType(params), dtype=value.dtype, shape=value.shape)
    return Behavior(value.sample, schedule=value.schedule, expr=expr, dtype=value.dtype, shape=value.shape)


def _item_value(entry: Any, name: str, field: Optional[str], default: Any) -> Any:
    value = entry.get(name, _ABSENT)
    if field is not None and value is not _ABSENT:
        value = value.get(field, _ABSENT) if isinstance(value, dict) else _ABSENT
    if isinstance(value, np.ndarray) and value.ndim == 0:
        value = value[()]                         # a 0-d array is its scalar
    return default if value is _ABSENT else value


_BOOLS = (bool, np.bool_)


def _is_number_type(t: type) -> bool:
    """Python and numpy integers and floats, not bools (numpy makes timedelta64 an integer: not one)."""
    return issubclass(t, (int, float, np.integer, np.floating)) and not issubclass(t, (bool, np.bool_, np.timedelta64))


def _vectors(present: list) -> Any:
    """The values as one array ``[k, ...]``, or None.

    Every value must be a list, tuple or array (also an object array) of one
    shape. A bool array when every scalar inside is a bool; a float array when
    every scalar is a number (not a bool); None otherwise, so ``[True, 2]`` is
    never turned into numbers.
    """
    try:
        arr = np.asarray(present)
    except (TypeError, ValueError, OverflowError):
        return None                                   # values of several shapes
    if arr.ndim < 2:
        return None
    if any(np.ma.isMaskedArray(value) for value in present):
        # np.asarray discards element masks. Combine them independently of
        # numeric type inference (including mixed bool/int checks below).
        mask = np.stack([np.ma.getmaskarray(value) for value in present])
        if mask.any():
            arr = np.ma.array(arr, mask=mask)
    if arr.dtype.kind == "O":                         # object arrays among the values: the scalars they hold
        if np.ma.isMaskedArray(arr):
            scalars = arr.compressed()
            # A masked object may itself be unconvertible; do not cast it.
            arr = np.ma.array(arr.filled(0), mask=arr.mask)
        else:
            scalars = arr.ravel()
        types = set(map(type, scalars.tolist()))
        if types and types <= set(_BOOLS):
            return arr.astype(bool)
        if all(map(_is_number_type, types)):          # (lists inside an object array are not numbers)
            try:
                return arr.astype(float)
            except (OverflowError, TypeError, ValueError):  # an integer too large for a float
                return None
        return None
    if arr.dtype.kind not in "biuf":
        return None
    leaves = _leaf_types(present)
    if arr.dtype.kind == "b":
        return arr if leaves <= set(_BOOLS) else None
    return arr.astype(float) if all(map(_is_number_type, leaves)) else None


def _item_array(rows: list) -> Any:
    """Per-time lists of item values as one array ``[times, items, ...]``; ``None`` is masked.

    - every value a bool (Python or numpy): a bool array ``[times, items]``;
    - every value a number (Python or numpy integer or float, not a bool): a
      float array ``[times, items]``;
    - every value a list, tuple or array (also an object array) of one shape
      holding only bools: a bool array ``[times, items, ...]``; holding only
      numbers: a float array ``[times, items, ...]``;
    - anything else (strings, dicts, values of several shapes, a list that
      mixes bools and numbers such as ``[True, 2]``, bool lists at some items
      and number lists at others): an object array ``[times, items]`` that
      holds the values as given.

    A ``None`` value is masked (a whole vector for vector values); in a float
    array NaN is missing too.
    """
    n_t = len(rows)
    n = len(rows[0]) if rows else 0
    flat = [v for row in rows for v in row]
    missing = np.fromiter(map(operator.is_, flat, repeat(None)), bool, len(flat))
    present = [v for v in flat if v is not None]
    if not present:
        return np.ma.masked_all((n_t, n))
    keep = ~missing
    types = set(map(type, present))
    values = None
    if types <= set(_BOOLS):
        values = np.fromiter(present, bool, len(present))
    elif all(map(_is_number_type, types)):
        try:
            values = np.fromiter(present, float, len(present))
        except (OverflowError, TypeError, ValueError):   # an integer too large for a float
            values = None
    elif all(issubclass(t, (list, tuple, np.ndarray)) for t in types):
        values = _vectors(present)
    if values is not None:
        shape = values.shape[1:]
        data = np.zeros((n_t * n,) + shape, dtype=values.dtype)
        data[keep] = np.ma.getdata(values)
        if not missing.any() and not np.ma.isMaskedArray(values):
            return _values(data.reshape((n_t, n) + shape))
        mask = np.broadcast_to(missing.reshape((-1,) + (1,) * len(shape)), data.shape).copy()
        if np.ma.isMaskedArray(values):
            mask[keep] = np.ma.getmaskarray(values)
        data = data.reshape((n_t, n) + shape)
        if mask.any():
            data = np.ma.array(data, mask=mask.reshape(data.shape))
        return _values(data)
    data = np.empty((n_t, n), dtype=object)
    for k, row in enumerate(rows):
        for i, v in enumerate(row):
            data[k, i] = v
    return data


def _array_input(value: Any) -> Any:
    """Use the CPU DLPack protocol when a producer has no NumPy array protocol."""
    if (hasattr(value, "__dlpack__") and not hasattr(value, "__array__")
            and not hasattr(value, "__array_interface__")):
        return np.from_dlpack(value)
    return value


def _values(array: Any) -> Any:
    """Mask NaN elements and retain existing masks and infinities."""
    if not np.ma.isMaskedArray(array):
        array = np.asarray(_array_input(array))
    if array.dtype.kind == "f":
        nan = np.isnan(np.ma.getdata(array))
        if nan.any():
            # Combine in the new mask, not in the caller's masked array.
            np.logical_or(nan, np.ma.getmask(array), out=nan)
            return np.ma.array(np.ma.getdata(array), mask=nan, copy=False)
    return array


def _is_constant(entry: Any) -> bool:
    """A constant series entry: :class:`Constant`, scalar, or mapping (never an array-like or sequence)."""
    if isinstance(entry, Constant):
        return True
    if isinstance(entry, (Column, Sparse, list, tuple, np.ndarray)):
        return False
    if isinstance(entry, (str, bytes, abc.Mapping, np.generic)):
        return True
    if isinstance(entry, (abc.Sequence, abc.Collection)):
        return False
    if hasattr(entry, "__array__") or hasattr(entry, "__array_interface__") or hasattr(entry, "__dlpack__"):
        return False
    if hasattr(entry, "__len__") and hasattr(entry, "__getitem__"):
        return False
    return True


def _row_indices(what: str, rows: Any, n_rows: int) -> Any:
    """``rows`` as a 1-D ``int64`` array of row indices in ``[0, n_rows)``; checked before any cast.

    An index is an integer, or a float that is finite and exactly integral
    (``2.0``). A bool, a fractional or non-finite float, a negative index (it
    would count from the end), an index ``>= n_rows`` and a value that is not
    a real number raise ``ValueError``. A bool raises also among integers
    (``[True, 0]``, which ``np.asarray`` would turn into ``[1, 0]``), and a
    bool mask is not accepted.
    """
    array = _real_values(what, rows, "row indices")     # before np.asarray turns True into 1
    if array.ndim != 1:
        raise ValueError(f"{what} must be a 1-D array of row indices")
    if array.dtype.kind == "O":
        # _real_values retains exact integers and Fractions when conversion
        # to float would round them. Check before converting to an index.
        for value in array:
            try:
                integer = int(value)
            except (ValueError, OverflowError):
                raise ValueError(f"{what} must be row indices, got a non-finite value") from None
            if value != integer:
                raise ValueError(f"{what} must be row indices, got a fractional value")
    if array.dtype.kind == "f" and array.size:
        if not np.all(np.isfinite(array)):
            raise ValueError(f"{what} must be row indices, got a non-finite value")
        if np.any(array != np.floor(array)):
            raise ValueError(f"{what} must be row indices, got a fractional value")
    if array.size and (array.min() < 0 or array.max() >= n_rows):
        raise ValueError(f"{what} must be indices of the {n_rows} times (0 to {n_rows - 1})")
    return array.astype(np.int64)


def _sorted_sparse(path: str, entry: Sparse, n_rows: int) -> Sparse:
    """``entry`` with its rows sorted (values move with them); rows must be distinct indices below ``n_rows``."""
    entry = Sparse(entry.rows, _array_input(entry.values))
    if len(entry.rows) != len(entry.values):
        raise ValueError(f"{path}: {len(entry.values)} values for {len(entry.rows)} rows")
    rows = _row_indices(f"{path}: Sparse rows", entry.rows, n_rows)
    if np.all(rows[1:] > rows[:-1]):
        return Sparse(rows, entry.values)
    order = np.argsort(rows, kind="stable")
    rows = rows[order]
    if np.any(rows[1:] == rows[:-1]):
        raise ValueError(f"{path}: Sparse rows must be distinct (row {int(rows[1:][rows[1:] == rows[:-1]][0])} repeats)")
    values = entry.values
    values = values[order] if isinstance(values, np.ndarray) else [values[int(k)] for k in order]
    return Sparse(rows, values)


_NDIM = operator.attrgetter("ndim")
_DTYPE = operator.attrgetter("dtype")


# Python ints and numpy's integer scalars: reading them as indices runs no code of the caller.
_INTEGERS = frozenset({int, *(np.dtype(c).type for c in np.typecodes["AllInteger"])})
_INT = frozenset({int})


def _is_index(t: type) -> bool:
    """Instances of ``t`` are integers for ``event_order``: Python and numpy integers, not bools or timedeltas."""
    return issubclass(t, (int, np.integer)) and not issubclass(t, (bool, np.timedelta64))


def _check_indices(path: str, items: Any) -> set:
    """The types of ``items``; raise for the first item that is not an integer index (see :func:`_is_index`)."""
    types = set(map(type, items))
    if not all(map(_is_index, types)):
        v = next(v for v in items if not _is_index(type(v)))
        if isinstance(v, (np.datetime64, np.timedelta64)):    # numpy's repr can raise (a unit multiple, no unit)
            raise ValueError(f"event_order[{path!r}] must hold integers, got a {v.dtype} scalar")
        rule = " (not bools)" if isinstance(v, (bool, np.bool_)) else ""
        try:
            got = repr(v)
        except Exception:                             # a value whose repr fails (one holding such a scalar)
            got = f"a {type(v).__name__}"
        raise ValueError(f"event_order[{path!r}] must hold integers{rule}, got {got}")
    return types


def _order_indices(path: str, order: Any, count: Optional[int], counts: Mapping[str, int]) -> Any:
    """One ``event_order`` item checked, as a new list of Python ints or a copy of a 1-D integer array
    (see :func:`_event_order`); a sequence is copied by :func:`_sequence_indices`."""
    if count is None:
        raise ValueError(f"event_order: {path!r} is not an event path of the series (event paths: {sorted(counts)})")
    if isinstance(order, np.ndarray):
        if isinstance(order, np.ma.MaskedArray):
            raise TypeError(f"event_order[{path!r}] must be a sequence of integers, got MaskedArray "
                            "(a masked item has no index)")
        if order.ndim != 1:
            raise TypeError(f"event_order[{path!r}] must be a sequence of integers, got {type(order).__name__}")
        kind = order.dtype.kind
        if kind in "iu":                              # integers by dtype, as in the batch: no item is read
            if len(order) != count:
                raise ValueError(f"event_order[{path!r}] has {len(order)} indices for {count} events")
            return order.copy() if type(order) is np.ndarray else np.array(order)
        if kind in "mM":
            raise ValueError(f"event_order[{path!r}] must hold integers, got an array of {order.dtype}")
        items = _sequence_indices(path, order.tolist())
    elif isinstance(order, abc.Sequence) and not isinstance(order, (str, bytes)):
        items = _sequence_indices(path, order)
    else:
        raise TypeError(f"event_order[{path!r}] must be a sequence of integers, got {type(order).__name__}")
    if len(items) != count:
        raise ValueError(f"event_order[{path!r}] has {len(items)} indices for {count} events")
    return items


def _sequence_indices(path: str, order: Any) -> list:
    """The items of the sequence ``order`` checked (:func:`_check_indices`), as a new list of Python ints.

    The list is made from exactly the items that were checked. A plain list
    or tuple whose items are Python ints or numpy integer scalars is read in
    place and copied after the check, since reading it runs no code of the
    caller. Any other sequence, and a plain one holding another integer type
    (whose ``__index__`` may be the caller's), is iterated once into a copy
    that is then checked: its ``__iter__`` and ``__len__`` need not give the
    same items twice.
    """
    if type(order) is list or type(order) is tuple:
        types = _check_indices(path, order)
        if types <= _INT:
            return list(order)
        if types <= _INTEGERS:
            return list(map(operator.index, order))
    items = list(order)
    types = _check_indices(path, items)
    return items if types <= _INT else list(map(operator.index, items))


def _event_order(event_order: Any, counts: Mapping[str, int]) -> dict:
    """``event_order`` checked: event paths of the series, each with one integer index per event.

    ``counts`` maps each event path of the series to its number of events. A
    key that is not one of them, an item that is not an integer (a bool, a
    float, a timedelta), an array of datetimes or timedeltas, a masked array,
    and a sequence whose length differs from the number of events (``zip``
    would drop the extra events) raise; the first key that fails, in key
    order, names the error. Each item is kept as a copy: a new list of Python
    ints or, for a 1-D array of integers, a new array, so a later change to
    the caller's sequence or array changes nothing.
    When every item is a 1-D array of integers (checked by dtype: no item
    is read), or every item is a plain list or tuple (checked by the types
    of all their items at once), the items are checked together; any other
    case is checked key by key (:func:`_order_indices`). The copy holds
    exactly the items that were checked: a sequence other than a plain list
    or tuple is iterated once, and its copy is what is checked.
    """
    if not isinstance(event_order, abc.Mapping):
        raise TypeError(f"event_order must be a mapping from event paths to indices, got {type(event_order).__name__}")
    paths, orders = list(event_order), list(event_order.values())
    kinds = set(map(type, orders))
    if kinds == {np.ndarray}:
        wanted = list(map(counts.get, paths))         # the keys are hashed before an item is read
        if (set(map(_NDIM, orders)) == {1} and all(d.kind in "iu" for d in set(map(_DTYPE, orders)))
                and list(map(len, orders)) == wanted):
            return dict(zip(paths, list(map(np.ndarray.copy, orders)), strict=True))   # integers by dtype
    elif kinds <= {list, tuple} and list(map(counts.get, paths)) == (sizes := list(map(len, orders))):
        # The keys are hashed first; the items are read in place, as in _sequence_indices.
        if sum(sizes) >= 256 * len(orders):           # long values: the types of each value
            each = [set(map(type, o)) for o in orders]
            types = each[0] if len(each) == 1 else set().union(*each)
        else:                                         # many short values: one pass over all items
            each, types = None, set(map(type, chain.from_iterable(orders)))
        if types <= _INTEGERS:
            if types <= _INT:
                copies = list(map(list, orders))
            elif each is None:
                copies = [list(map(operator.index, o)) for o in orders]
            else:
                copies = [list(o) if t <= _INT else list(map(operator.index, o))
                          for o, t in zip(orders, each, strict=True)]
            return dict(zip(paths, copies, strict=True))     # all copied before a key is hashed
    return {path: _order_indices(path, order, counts.get(path), counts)
            for path, order in zip(paths, orders, strict=True)}


def _check_name(name: str, valid: Any, what: str) -> None:
    if name not in valid:
        raise UnknownName(f"unknown {what} {name!r} in this binding. Valid names: {sorted(valid)}")


def _readonly_times(times: Any) -> Any:
    t = np.asarray(times, dtype=float).view()
    t.flags.writeable = False
    return t


def _column(times: Any, path: str, values: Any) -> Behavior:
    """The sampled leaf of one column: ``Storage.behavior`` over ``times`` (records ``source``).

    A series path always holds a separator, so it never clashes with the time column ``"time"``.
    """
    return Storage.from_numpy(times, {path: values}, time="time").behavior(path)


def reads_sparse(value: Any) -> bool:
    """True when a sparse leaf affects the sampled value, not just its schedule."""
    for b in walk_streams((value,), include_metadata_clock=False):
        e = getattr(b, "expr", None)
        if e is not None and e.params.get("sparse") is True:
            return True
    return False


# -- binding -----------------------------------------------------------------------


class Group:
    """The values of one named thing (a device, body, ...): ``group.<key>`` or ``group[key]``."""

    def __init__(self, sim: "Binding", kind: str, name: str, keys: Any) -> None:
        self._sim, self._kind, self._name, self._keys = sim, kind, name, keys

    @property
    def keys(self) -> list:
        if self._keys is None:
            raise InputNotAvailable(self._sim._join(self._kind, self._name))
        return sorted(self._keys)

    def __getitem__(self, key: str) -> Behavior:
        self._sim._component(key, "key")
        if self._keys is not None:
            _check_name(key, self._keys, f"key of {self._kind} {self._name!r}")
        return self._sim._signal(self._sim._join(self._kind, self._name, key))

    def __getattr__(self, key: str) -> Behavior:
        if key.startswith("_"):
            raise AttributeError(key)
        return self[key]

    def items(self, key: str, names: Iterable[str], field: Optional[str] = None, default: Any = None) -> Behavior:
        """A per-item value as a signal with a leading item axis, in the order of ``names``.

        ``key`` names a value whose entry at each time is a dict keyed by item
        name. With ``field``, each item's value is itself a dict and ``field``
        is read from it. An absent item (or field) gives ``default``
        (``None``: missing); a ``None`` value is missing; a time with no dict
        makes every item missing.
        """
        self._sim._component(key, "key")
        if self._keys is not None:
            _check_name(key, self._keys, f"key of {self._kind} {self._name!r}")
        return self._sim._items(self._sim._join(self._kind, self._name, key), tuple(names), field, default)

    def events(self, kind: str, optional: bool = False) -> EventLog:
        """The events of this kind as ``(time, payload)`` pairs, in time order (devices only).

        A kind that never fired raises :class:`UnknownName`; with
        ``optional=True`` it gives an empty stream.
        """
        if self._kind != "device":
            raise ValueError("event logs are available only on device groups")
        self._sim._component(kind, "event kind")
        events = self._sim._tree.get("events", {}).get(self._name, {})
        source = self._sim._join("events", self._name, kind)
        if "events" in self._sim._unavailable or (
            "device" in self._sim._unavailable and self._name not in self._sim.names("device")
        ):
            raise InputNotAvailable(source)
        if optional and kind not in events:
            return EventLog([], source)
        _check_name(kind, events, f"event kind of {self._name!r}")
        return EventLog(events[kind], source)


class Binding:
    """Simulator values as leaf streams on one evaluation schedule (see the module text).

    ``times`` is the finite sorted row clock and ``series`` maps paths to entries.
    ``frame_rows`` are the rows that hold sparse values (default: the union of
    the :class:`Sparse` rows). ``unavailable`` lists kinds whose values this
    binding lacks. ``event_order`` gives, per
    event path, the recorded index of each event (for merging): a mapping from
    event paths of ``series`` to one integer (not a bool) per event of that
    path; another key, item or length raises. ``reset_time`` is the episode
    origin (default: the first row). ``tick_rate`` (ticks per second, default
    ``None``) makes :meth:`reference` count elapsed time in whole ticks since
    the origin (:func:`~retriever.sim.clock.elapsed`); without it, elapsed
    time is ``t - reset_time``. ``sep`` separates the parts of a path.
    ``default_clock`` is the clock the reference helpers use when none is
    named (see :meth:`add_clock`).

    The first component is the kind, the last is the key, and the intervening
    name may contain separators. A two-component path is keyless. For kinds
    declared in ``keyless=``, everything after the kind is the name.

    A :class:`Sparse` entry may list its rows in any order; they are sorted
    with their values. Its rows must be distinct indices of ``times``.
    A dense :class:`~retriever.storage.Column` must have the same row times
    as ``times``. Its values are read only when the column is bound.

    A row index (in ``frame_rows`` or :class:`Sparse` rows) is an integer, or
    a finite float that is exactly integral, in ``[0, len(times))``. A
    negative, fractional, non-finite or out-of-range index, or a bool, raises
    ``ValueError`` before any conversion, so ``-1`` never selects the last row.

    ``times`` and an ``on`` array are 1-D arrays of real numbers without NaN,
    sorted as given (checked on the exact values, before they become float64
    times); ``reset_time`` is a finite real number and ``tick_rate`` a
    positive finite one, both within the float range. A bool (also one nested
    in a list), a complex number, a datetime, a timedelta or a string raises
    ``ValueError`` (see :mod:`retriever.sim.clock`).
    """

    def __init__(self, times: Any, series: Mapping[str, Any], on: Any = "rows", *,
                 frame_rows: Any = None, unavailable: Iterable[str] = (),
                 event_order: Optional[Mapping[str, Sequence[int]]] = None,
                 reset_time: Optional[float] = None, sep: str = "/",
                 default_clock: str = "rows", tick_rate: Optional[float] = None,
                 keyless: Iterable[str] = ()) -> None:
        self.rows = _real_times("times", times)
        if not np.isfinite(self.rows).all():
            raise ValueError("binding row times must be finite")
        if not isinstance(sep, str) or not sep:
            raise ValueError("sep must be a non-empty string")
        self.sep = sep
        self._reset_time = None if reset_time is None else _real_scalar("reset_time", reset_time)
        self.tick_rate = None if tick_rate is None else _hz(tick_rate, "tick_rate")
        """Ticks per second for :meth:`reference`, or ``None`` (elapsed time is ``t - reset_time``)."""
        self._times = _readonly_times(self.rows)
        self._schema_placeholder = False
        self._unavailable = self._kind_names(unavailable, "unavailable")
        self._keyless = self._kind_names(keyless, "keyless")
        if "events" in self._keyless:
            raise ValueError("events require an event kind as the final path component")
        self._series = dict(series)
        self._tree: dict = {}
        counts: dict = {}                          # event path -> its number of events
        raw_events: dict = {}                      # event path -> (parsed pairs, (name, key))
        checked_column_axes: set[int] = set()
        for path, entry in list(self._series.items()):
            kind, name, key = self._split(path)
            keys = self._tree.get(kind, {}).get(name, {})
            if keys and ("" in keys) != (key == ""):
                raise ValueError(f"{path}: mixed keyed and keyless paths for {kind!r}/{name!r}")
            if kind == "events" and (not key or isinstance(entry, Sparse)):
                raise ValueError(f"{path}: events require a key and a sequence of event pairs")
            if isinstance(entry, Sparse):
                entry = self._series[path] = _sorted_sparse(path, entry, len(self.rows))
                self._tree.setdefault(kind, {}).setdefault(name, {})[key] = entry
            elif kind == "events":
                if isinstance(entry, (str, bytes)):
                    raise TypeError(f"{path}: event log must be a sequence of (time, payload) pairs, "
                                    f"got {type(entry).__name__}")
                parsed = []
                try:
                    items = iter(entry)
                except TypeError as exc:
                    raise TypeError(f"{path}: event log must be iterable") from exc
                for item in items:
                    if not isinstance(item, tuple) or len(item) != 2:
                        raise TypeError(f"{path}: event must be a (time, payload) pair, got {item!r}")
                    parsed.append((_event_time(item[0], f"{path}: event time"), item[1]))
                counts[path] = len(parsed)
                raw_events[path] = (parsed, (name, key))
            else:
                if not _is_constant(entry):
                    try:
                        n_rows = len(entry)
                    except TypeError:
                        arr = np.asarray(_array_input(entry))
                        if arr.ndim == 0:
                            raise ValueError(f"{path}: 0-D value is not a per-time series; wrap in Constant(...)"
                                             ) from None
                        entry = self._series[path] = arr
                        n_rows = len(arr)
                    if n_rows != len(self.rows):
                        raise ValueError(f"{path}: leading length {n_rows}, expected {len(self.rows)} (one per time)")
                if isinstance(entry, Column):
                    storage = entry._storage
                    if storage.time_name is None:
                        raise ValueError(f"{path}: a Column must have row times")
                    axis = storage.times
                    if id(axis) not in checked_column_axes:
                        if axis is not times and not np.array_equal(axis, self.rows):
                            raise ValueError(f"{path}: Column row times must match the binding row times")
                        checked_column_axes.add(id(axis))
                self._tree.setdefault(kind, {}).setdefault(name, {})[key] = entry
        if frame_rows is None:
            sparse = [np.asarray(e.rows) for e in self._series.values() if isinstance(e, Sparse)]
            frame_rows = np.unique(np.concatenate(sparse)) if sparse else None
        self.frame_rows = None if frame_rows is None else _row_indices("frame_rows", frame_rows, len(self.rows))
        self.frames = None if self.frame_rows is None else np.sort(self.rows[self.frame_rows])
        """Times of the rows that hold sparse values."""
        self.on = on if isinstance(on, str) else "times"
        self.schedule = self._schedule_times(on)
        """The evaluation schedule: the times at which every leaf of this binding is scheduled."""
        self._clock = retriever.stream(np.zeros(len(self.schedule)), times=self.schedule, kind="behavior")
        self._signals: dict = {}
        self._sparse_leaves: dict = {}             # id -> leaf: the sparse leaves of this binding
        self._sparse_rows: dict = {}               # id -> sorted recorded row indices of that leaf
        self._clocks: dict = {}
        self.default_clock = default_clock
        self._event_order = {} if event_order is None else _event_order(event_order, counts)
        seq = 0
        for path, count in counts.items():
            self._event_order.setdefault(path, range(seq, seq + count))
            seq += count
        self._event_paths = {path: i for i, path in enumerate(counts)}
        for path, (items, (name, key)) in raw_events.items():
            if len(items) > 1:
                ord_seq = self._event_order[path]
                keys = [(t, int(ord_seq[i])) for i, (t, _) in enumerate(items)]
                if any(keys[i] > keys[i + 1] for i in range(len(keys) - 1)):
                    perm = sorted(range(len(items)), key=keys.__getitem__)
                    items = [items[i] for i in perm]
                    if isinstance(ord_seq, np.ndarray):
                        self._event_order[path] = ord_seq[perm]
                    else:
                        self._event_order[path] = [ord_seq[i] for i in perm]
            self._tree.setdefault("events", {}).setdefault(name, {})[key] = items

    # Construction ------------------------------------------------------------------

    @classmethod
    def from_series(cls, times: Any, series: Mapping[str, Any], on: Any = "rows", **options: Any) -> "Binding":
        """An in-memory binding: ``series`` maps ``/`` paths to entries over ``times``.

        The first component is the kind, the last is the key, and the intervening
        name may contain separators. A two-component path is keyless. For kinds
        declared in ``keyless=``, everything after the kind is the name.
        """
        binding = cls(times, series, on, **options)
        binding._schema_placeholder = len(binding.rows) <= 1
        return binding

    @classmethod
    def from_storage(cls, store: Storage, on: Any = "rows", *, frame_rows: Any = None,
                     sparse: Iterable[str] = (), events: Optional[Mapping[str, Any]] = None,
                     constants: Optional[Mapping[str, Any]] = None, paths: Optional[Mapping[str, str]] = None,
                     extra_series: Optional[Mapping[str, Any]] = None, sep: str = ".", **options: Any) -> "Binding":
        """A binding over the columns of ``store``, whose names are dotted paths.

        The first component is the kind, the last is the key, and the intervening
        name may contain separators. A two-component path is keyless. For kinds
        declared in ``keyless=``, everything after the kind is the name.

        Every column except the time column is one series path
        (``device.<name>.<key>``, ``body.<name>.pose``, ...). A column named in
        ``sparse`` holds values only at ``frame_rows`` (the other rows are
        missing). ``events`` maps ``events.<device>.<kind>`` paths to
        ``(time, payload)`` lists, and ``constants`` maps paths to constant
        values. Each leaf's ``expr.params["source"]`` is its column name.

        An adapter can supply ``paths`` (selected column names to binding paths)
        and the corresponding path separator. The bound leaf records the
        binding path above the original storage source. ``extra_series`` provides additional entries,
        such as ``Sparse`` samples from a separate frame file.
        """
        sparse = set(sparse)
        if sparse and frame_rows is None:
            raise ValueError("from_storage: sparse columns need frame_rows")
        rows = None if frame_rows is None else _row_indices("frame_rows", frame_rows, len(store.times))
        columns = {name: name for name in store.names if name != store.time_name} if paths is None else dict(paths)
        if store.time_name in columns:
            raise ValueError("from_storage: time column cannot be a series")
        if len(set(columns.values())) != len(columns):
            raise ValueError("from_storage: column paths must be unique")
        missing = sparse - set(columns)
        if missing:
            raise KeyError(f"from_storage: no columns {sorted(missing)}")
        series: dict = {}
        for name, path in columns.items():
            column = store.column(name)
            series[path] = Sparse(rows, column.numpy()[rows]) if name in sparse else column
        if extra_series:
            overlap = series.keys() & extra_series.keys()
            if overlap:
                raise ValueError(f"from_storage: extra series shadow columns {sorted(overlap)}")
            series.update(extra_series)
        series.update({k: Constant(v) for k, v in (constants or {}).items()})
        series.update(events or {})
        return cls(store.times, series, on, frame_rows=rows, sep=sep, **options)

    # Paths and schedule ---------------------------------------------------------------

    def _kind_names(self, values: Iterable[str], label: str) -> tuple:
        if isinstance(values, (str, bytes)):
            raise TypeError(f"{label} requires an iterable of kind names")
        names = []
        for kind in values:
            if not isinstance(kind, str):
                raise TypeError(f"{label} entries must be strings")
            self._component(kind, label)
            if kind not in names:
                names.append(kind)
        return tuple(names)

    def _component(self, value: str, label: str) -> None:
        if not isinstance(value, str) or not value.strip() or self.sep in value:
            raise ValueError(f"{label} must be a non-empty string without {self.sep!r}: {value!r}")

    def _access(self, kind: str, name: str) -> None:
        self._component(kind, "kind")
        if kind == "events":
            raise ValueError("read event logs with device(name).events(kind) or sim.events()")
        if not isinstance(name, str) or not all(p.strip() for p in name.split(self.sep)):
            raise ValueError(f"invalid name {name!r}")

    def _split(self, path: str) -> tuple:
        if not isinstance(path, str):
            raise TypeError(f"series key must be a string, got {path!r}")
        parts = path.split(self.sep)
        if len(parts) < 2 or not all(p.strip() for p in parts):
            raise ValueError(f"invalid series path {path!r}")
        if len(parts) == 2 or parts[0] in self._keyless:
            return parts[0], self.sep.join(parts[1:]), ""
        return parts[0], self.sep.join(parts[1:-1]), parts[-1]

    def _join(self, kind: str, name: str, key: str = "") -> str:
        return self.sep.join((kind, name, key)) if key else self.sep.join((kind, name))

    def _schedule_times(self, on: Any) -> Any:
        if isinstance(on, str):
            if on == "rows":
                return self.rows
            if on == "frames":
                if self.frames is None:
                    raise InputNotAvailable("on='frames' needs values recorded at frames (sparse values)")
                return self.frames
            raise ValueError(f"on must be 'rows', 'frames' or an array of times (got {on!r})")
        return _real_times("on", on)

    # Episode origin --------------------------------------------------------------------

    def reset_reference(self) -> tuple:
        """The episode origin and the evidence for it: ``(time, text)``."""
        if self._reset_time is not None:
            return self._reset_time, "given reset_time"
        return (float(self.rows[0]) if len(self.rows) else 0.0), "first row"

    @property
    def reset_time(self) -> float:
        """The episode origin, in the same clock as ``rows``."""
        return self.reset_reference()[0]

    def at_reset(self, value: Behavior) -> Behavior:
        """``value`` captured at the reset row only. A later row cannot replace it.

        The capture is missing when no row is at the origin, or when the
        origin is only assumed (its evidence text starts with ``"assumed"``).
        """
        origin, evidence = self.reset_reference()
        ticks = self.rows[self.rows == origin] if not evidence.startswith("assumed") else self.rows[:0]
        return value.on(ticks).captured_at(0.0, origin=origin)

    # Accessors --------------------------------------------------------------------------

    def names(self, kind: str) -> list:
        """The names this binding has for one kind (``device`` includes devices with events only)."""
        self._component(kind, "kind")
        kinds = sorted(set(self._tree) | set(self._unavailable) | {"device", "events"})
        _check_name(kind, kinds, "kind")
        names = set(self._tree.get(kind, {}))
        if kind == "device":
            names |= set(self._tree.get("events", {}))
        return sorted(names)

    def group(self, kind: str, name: str) -> Group:
        """The :class:`Group` of one name of one kind."""
        self._access(kind, name)
        if "" in self._tree.get(kind, {}).get(name, {}):
            raise ValueError(f"{kind!r}/{name!r} is a value; use value(kind, name)")
        if kind in self._unavailable:
            return Group(self, kind, name, None)
        _check_name(name, self.names(kind), kind)
        return Group(self, kind, name, self._tree.get(kind, {}).get(name, {}))

    def device(self, name: str) -> Group:
        return self.group("device", name)

    def has_device(self, name: str, key: Optional[str] = None) -> bool:
        """True when device ``name`` (and state ``key``, if given) is in this binding.

        When ``"device"`` is in ``unavailable``, returns ``True`` to align with
        :meth:`device` (whose keys raise :class:`InputNotAvailable` when sampled).
        """
        if "device" in self._unavailable:
            return True
        dev = self._tree.get("device", {}).get(name)
        if key is None:
            return name in self.names("device")       # a device with events only counts, as in names()
        return dev is not None and key in dev

    def object(self, name: str) -> Group:
        return self.group("object", name)

    def body(self, name: str) -> Group:
        return self.group("body", name)

    def joint(self, name: str) -> Group:
        return self.group("joint", name)

    def contact(self, a: str, b: str) -> Group:
        return self.group("contact", f"{a}|{b}")

    def observer(self, name: str) -> Group:
        return self.group("observer", name)

    def value(self, kind: str, name: str) -> Behavior:
        """Read the value at a two-component path."""
        self._access(kind, name)
        keys = self._tree.get(kind, {}).get(name)
        if (keys is not None and "" not in keys) or (keys is None and kind == "device" and name in self._tree.get("events", {})):
            raise ValueError(f"{kind!r}/{name!r} is a group; use group(kind, name)")
        if kind not in self._unavailable:
            _check_name(name, self.names(kind), kind)
        return self._signal(self._join(kind, name))

    def events(self, *, devices: Optional[Iterable[str]] = None, kinds: Optional[Iterable[str]] = None,
               optional: bool = False) -> EventLog:
        """One merged event log: ``(time, LogEvent(device, kind, payload))`` in emit order.

        ``devices`` and ``kinds`` (``None``: all) choose the events (keyword-only;
        pass iterables of strings, never a bare string). An unknown device raises
        :class:`UnknownName`; so does a kind that never fired on any chosen device,
        unless ``optional=True``.
        """
        if isinstance(devices, (str, bytes)):
            raise TypeError("devices must be an iterable of device names, not a single string")
        if isinstance(kinds, (str, bytes)):
            raise TypeError("kinds must be an iterable of event kind names, not a single string")
        tree = self._tree.get("events", {})
        known = self.names("device")
        chosen = known if devices is None else list(devices)
        kinds = None if kinds is None else list(kinds)
        for name in chosen:
            if not isinstance(name, str):
                raise TypeError(f"device must be a string, got {name!r}")
        for kind in kinds or ():
            self._component(kind, "event kind")
        chosen = list(dict.fromkeys(chosen))
        for name in chosen:
            if name not in known and "device" in self._unavailable:
                raise InputNotAvailable(self._join("events", name, kinds[0] if kinds else "*"))
            _check_name(name, known, "device")
        if "events" in self._unavailable:
            if devices is None and kinds is None:
                raise InputNotAvailable(self._join("events", "*"))
            name = chosen[0] if devices is not None and chosen else "*"
            raise InputNotAvailable(self._join("events", name, kinds[0] if kinds else "*"))
        fired = {kind for name in chosen for kind in tree.get(name, {})}
        if kinds is not None and not optional:
            for kind in kinds:
                _check_name(kind, fired, f"event kind of {chosen}")
        wanted = None if kinds is None else set(kinds)
        log, source = [], []
        for name in chosen:
            for kind, entries in tree.get(name, {}).items():
                if wanted is not None and kind not in wanted:
                    continue
                path = self._join("events", name, kind)
                source.append(path)
                order = self._event_order[path]
                if isinstance(order, np.ndarray):
                    order = order.tolist()            # Python ints: compared exactly across paths
                path_rank = self._event_paths[path]
                log.extend((t, seq, path_rank, LogEvent(name, kind, payload))
                           for (t, payload), seq in zip(entries, order))
        log.sort(key=lambda e: e[:3])
        return EventLog([(t, event) for t, _, _, event in log], tuple(source))

    # Leaves ---------------------------------------------------------------------------------

    def scheduled(self, value: Behavior) -> Behavior:
        """``value`` on this binding's evaluation schedule (unchanged if it is already on it).

        For an evaluator: a value on another schedule (an event fold) or on
        none (a mix of schedules) is put on the binding's schedule. Values do
        not change.
        """
        mine = self._clock.schedule
        if value.schedule is not None and (value.schedule is mine or value.schedule == mine):
            return value
        return value.on(self._clock)

    def _sparse_leaf_ids(self, value: Any) -> list[int]:
        """IDs of sparse leaves belonging to this binding reachable from ``value``."""
        found: list[int] = []
        for b in walk_streams((value,), include_metadata_clock=False):
            if self._sparse_leaves.get(id(b)) is b:
                found.append(id(b))
        return found

    def reads_frames(self, value: Behavior) -> bool:
        """True when ``value`` reads a sparse leaf of this binding (recorded only at frames, or unavailable).

        It walks the recorded expression (operands and stream parameters such
        as ``hold`` and ``fold_timed``); an opaque function (``map``, ``lift2``)
        hides its inputs, so build programs with operators and ``apply``. A
        sparse leaf of another binding does not count; see :func:`reads_sparse`
        for any sparse leaf.
        """
        return bool(self._sparse_leaf_ids(value))

    def _signal(self, path: str) -> Behavior:
        if path not in self._signals:
            kind = self._split(path)[0]
            if kind in self._unavailable:
                self._signals[path] = self._sparse_leaf(self._missing_input(path), path)
            else:
                self._signals[path] = self._bind(self._series[path], path)
        return self._signals[path]

    def _bind(self, entry: Any, path: str) -> Behavior:
        """The leaf of one series path; its expression records the path (``source``)."""
        if isinstance(entry, Sparse):
            return self._sparse_leaf(self._at_rows_of(entry, path), path, rows=entry.rows)
        if _is_constant(entry):
            value = entry.value if isinstance(entry, Constant) else entry
            return _sourced(retriever.stream(value, kind="behavior"), path)      # a constant: no schedule
        leaf = entry.behavior() if isinstance(entry, Column) else _column(self._times, path, _values(entry))
        return self._sourced_input(leaf.on(self._clock), path)

    def _sourced_input(self, leaf: Behavior, path: str, **params: Any) -> Behavior:
        if self._schema_placeholder:
            params["_schema_placeholder"] = True
        return _sourced(leaf, path, **params)

    def _items(self, path: str, names: tuple, field: Optional[str], default: Any) -> Behavior:
        if self._split(path)[0] in self._unavailable:  # as a direct read: raises InputNotAvailable when sampled
            return self._sparse_leaf(self._missing_input(path), path, items=len(names), field=field)
        entry = self._series[path]
        if isinstance(entry, Column):
            entry = entry.numpy()
        if isinstance(entry, Sparse):                 # values only at some rows: read each recorded value
            rows = [[None] * len(names) if not isinstance(d, dict) else
                    [_item_value(d, name, field, default) for name in names] for d in entry.values]
            sparse = Sparse(entry.rows, _item_array(rows))
            return self._sparse_leaf(self._at_rows_of(sparse, path), path, rows=sparse.rows,
                                     items=len(names), field=field)
        entry = _array_input(entry)
        constant = _is_constant(entry)
        entries = [entry.value if isinstance(entry, Constant) else entry] if constant else entry
        rows = [[None] * len(names) if not isinstance(d, dict) else
                [_item_value(d, name, field, default) for name in names] for d in entries]
        values = _item_array(rows)
        if constant:
            return _sourced(retriever.stream(values[0], kind="behavior"), path, items=len(names), field=field)
        return self._sourced_input(_column(self._times, path, values).on(self._clock),
                                   path, items=len(names), field=field)

    def _at_rows_of(self, entry: Sparse, path: str) -> Behavior:
        """The entry of the last row at or before ``t`` when that row has one, else missing.

        The values are a storage column over the times of the entry's rows
        (sorted); a gate on the binding's rows makes the rows without an entry
        missing.
        """
        rows = self.rows
        kept = np.asarray(entry.rows, dtype=np.int64)
        has_entry = np.zeros(len(rows), dtype=bool)
        has_entry[kept] = True
        leaf = _column(_readonly_times(rows[kept]), path, _values(entry.values))

        def sample(t: float) -> Any:
            r = int(rows.searchsorted(t, side="right")) - 1
            return leaf.at(t) if r >= 0 and has_entry[r] else None

        return Behavior(sample)

    @staticmethod
    def _missing_input(path: str) -> Behavior:
        def sample(t: float) -> Any:
            raise InputNotAvailable(f"{path} is not in this binding")

        return Behavior(sample)

    def _sparse_leaf(self, raw: Behavior, path: str, *, rows: Optional[np.ndarray] = None,
                     **extra: Any) -> Behavior:
        raw = Behavior(raw.sample, schedule=_bv.FixedTimes(self.rows))
        source = _sourced(raw, path, sparse=True, **extra)
        leaf = self._sourced_input(source.on(self._clock), path, sparse=True, **extra)
        self._sparse_leaves[id(leaf)] = leaf
        self._sparse_rows[id(leaf)] = np.empty(0, dtype=np.int64) if rows is None else rows
        return leaf

    # Clocks -------------------------------------------------------------------------------------

    def clock(self, *, period: float, on: Any = None, after: Optional[float] = None, tol: Optional[float] = None) -> Any:
        """Times of a clock that runs every ``period`` seconds over the rows (:func:`~retriever.sim.clock.rate_ticks`).

        The first row is a tick; then a row at time ``t`` is a tick when
        ``t + tol >= next`` and sets ``next = t + period``. ``tol`` absorbs
        float error in row times. Its default is max(1e-9, four spacings at abs(t)) seconds. With ``on`` (sorted times), only the ticks
        in ``on`` are kept. With ``after``, the clock starts strictly after
        that time.
        """
        return rate_ticks(self.rows, period=period, tol=tol, after=after, on=on)

    def add_clock(self, name: str, ticks: Callable[[], Any]) -> None:
        """Register a named clock: ``ticks()`` gives its sorted times, read when a helper needs them.

        ``"rows"`` and ``"frames"`` are built in. An adapter registers the
        clocks of its source (for example the times at which a recorded
        checker took its samples), so programs use them by name only through
        :meth:`reference`, :meth:`previous_sample` and :meth:`frozen_after_reset`.
        """
        if name in ("rows", "frames"):
            raise ValueError(f"clock {name!r} is built in")
        self._clocks[name] = ticks

    def ticks(self, clock: Optional[str] = None) -> Any:
        """The times of a named clock (see :meth:`add_clock`); ``None`` is :attr:`default_clock`."""
        clock = self.default_clock if clock is None else clock
        if clock == "rows":
            return self.rows
        if clock == "frames":
            if self.frames is None:
                raise InputNotAvailable("clock 'frames' needs values recorded at frames (sparse values)")
            return self.frames
        if clock not in self._clocks:
            raise UnknownName(f"unknown clock {clock!r} in this binding. Valid names: "
                              f"{sorted(['rows', 'frames', *self._clocks])}")
        return _ticks(self._clocks[clock](), f"clock {clock!r}")

    def reference(self, value: Behavior, *, after: float, eps: float = 0.0, clock: Optional[str] = None) -> Reference:
        """``value`` captured at the first tick of ``clock`` at least ``after - eps`` seconds after reset.

        See :func:`retriever.sim.clock.reference`; the origin is :attr:`reset_time`
        and the frequency is :attr:`tick_rate`.
        """
        return reference(value, self.ticks(clock), after=after, origin=self.reset_time, eps=eps,
                         hz=self.tick_rate)

    def previous_sample(self, value: Behavior, *, clock: Optional[str] = None) -> Reference:
        """``value`` at the previous tick of ``clock`` (:func:`retriever.sim.clock.previous_sample`)."""
        return previous_sample(value, self.ticks(clock))

    def frozen_after_reset(self, value: Behavior, seconds: float, *, clock: Optional[str] = None) -> Reference:
        """``value`` frozen ``seconds`` after reset, and whether that time's tick of ``clock`` holds it.

        For a value read from sparse leaves (:meth:`reads_frames`), ``ready``
        is False before the first clock tick or when the sampled row at the
        cutoff lacks an entry on any read sparse leaf (including an unavailable leaf).
        Otherwise ``ready`` is True. The origin is :attr:`reset_time` and the
        frequency is :attr:`tick_rate`. See
        :func:`retriever.sim.clock.frozen_after_reset`.
        """
        ticks = self.ticks(clock)
        leaf_ids = self._sparse_leaf_ids(value)
        options = dict(origin=self.reset_time, ticks=ticks, hz=self.tick_rate)
        frozen = frozen_after_reset(value, seconds, **options)
        if not leaf_ids:
            return frozen
        common = self._sparse_rows[leaf_ids[0]]
        for lid in leaf_ids[1:]:
            common = np.intersect1d(common, self._sparse_rows[lid], assume_unique=True)
        recorded = np.zeros(len(self.rows), dtype=bool)
        recorded[common] = True
        # Sampling this row flag selects the same last row as _at_rows_of,
        # including repeated times and cutoffs between two named clock ticks.
        coverage = Behavior.sampled(self.rows, recorded, initial=False)
        # No reference can be ready before its clock has started.
        clock_started = Behavior.sampled(ticks, np.ones(len(ticks), dtype=bool), initial=False)
        ready = frozen_after_reset(coverage & clock_started, seconds, **options)
        return Reference(frozen.value, ready.value)
