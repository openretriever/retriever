# SPDX-License-Identifier: Apache-2.0
"""The one place that reads a number from outside.

It looks at each number in its own type, then converts it once to a 64-bit float. Flags
can stay Boolean. A calculation, a cast or a stack of rows before this look can hide
what it must refuse.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import inf
from typing import Any

import numpy as np

from retriever.types import TriBool

LARGE = 2**53  # from here on, a float rounds an integer
SMALLEST = 1e-200  # a calculation with such times and durations stays far above zero

# These wrap around in a live calculation with an array.
WRAPS = frozenset(("int8", "int16", "uint8", "uint16", "uint32", "uint64"))
# The accepted types. b is a flag, i an integer and f a float.
_TYPES = {"bool": "b"} | dict.fromkeys(("int", "int32", "int64", *WRAPS), "i")
_TYPES |= dict.fromkeys(("float", "float16", "float32", "float64"), "f")
_FLOATS = (float, np.floating)
_PYTHON = {bool: "bool", TriBool: "bool", int: "int", float: "float"}
# A live rule reads these as one Python number or flag.
_CONSTANTS = frozenset((bool, np.bool_, int, np.int64, float, np.float64))


@dataclass(frozen=True, eq=False)
class Readings:
    """Numbers that passed the gate.

    ``values`` is an array on a device, or a host array of flags or of floats with NaN
    for a gap. ``kinds`` holds b, i or f for each type of the raw numbers, and the name
    of each type in WRAPS. A gap on the host has no type.
    """

    values: Any
    kinds: frozenset[str] = frozenset()


def _kinds(name, label):
    if name not in _TYPES:
        raise TypeError(
            f"{label} holds a value of the type {name}. A batch calculates in 64-bit "
            "floats, so use bool, int, float, int32, int64, float16, float32 or float64"
        )
    return frozenset((_TYPES[name], name) if name in WRAPS else (_TYPES[name],))


def _wrong_type(value, label, types):
    name = type(value).__name__
    return TypeError(
        f"{label} has the type {name}. Write one number of the type {types}"
    )


def number(value, label):
    """Read a parameter that must be one number, such as a duration or a tolerance."""
    if type(value) not in (int, float, np.float64):
        raise _wrong_type(value, label, "int or float, as in float(x) or int(x)")
    size = abs(value)
    if not size < inf or 0 < size < SMALLEST or type(value) is int and size >= LARGE:
        raise ValueError(
            f"{label} is {value!r}. It must be finite, 0 or at least {SMALLEST} in size, "
            "and an integer must be below 2**53"
        )
    return value


def literal(value, label):
    """Read a limit, another constant or the initial value of prev() as a Python number."""
    if type(value) not in _CONSTANTS:
        raise _wrong_type(
            value,
            label,
            "bool, int, float, np.bool_, np.int64 or np.float64, as in float(limit) or "
            "int(limit), or pass a signal if the limit differs by lane or time",
        )
    value = value.item() if isinstance(value, np.generic) else value
    if type(value) is int and abs(value) >= LARGE:
        _refuse_large(value)
    if abs(value) == inf:
        raise ValueError(
            f"{label} is infinite. Use a finite number, or leave out the limit, as in "
            "x.between(lo=0)"
        )
    return value


def gate(raw, label):
    """Read samples or times. ``label`` names them in an error."""
    from ._array import array_kind

    if isinstance(raw, Readings):
        return raw
    if array_kind(raw) == "numpy":
        return _host(raw, label)
    # Only the device knows these numbers, so look at their type.
    return Readings(raw, _kinds(getattr(raw.dtype, "name", str(raw.dtype)[6:]), label))


def _is_plain(kind):
    return kind in _PYTHON or kind is type(None) or issubclass(kind, np.generic)


def _is_row(value):
    if isinstance(value, Sequence):
        return not isinstance(value, (str, bytes))
    return getattr(value, "ndim", 0) > 0


def _host(raw, label):
    if isinstance(raw, np.ndarray) and raw.dtype != object:
        return _typed(raw, label)
    if isinstance(raw, np.ndarray):
        cells = np.ma.getdata(raw, subok=False).ravel().tolist()
        if np.ma.is_masked(raw):
            hidden = np.ma.getmaskarray(raw).flat
            cells = [None if h else v for h, v in zip(hidden, cells, strict=True)]
        return _cells(cells, raw.shape, label)
    if not _is_plain(type(raw)):
        if isinstance(raw, memoryview) or hasattr(raw, "__array__"):
            return _host(np.asarray(_on_host(raw, label)), label)
        if _is_row(raw):
            return _rows(raw, label)
    return _cells([raw], (), label)


def _rows(raw, label):
    odd = {kind for kind in set(map(type, raw)) if not _is_plain(kind)}
    if not any(type(v) in odd and _is_row(v) for v in raw if odd):
        return _cells(list(raw), (len(raw),), label)
    rows = [_host(row, label) for row in raw]
    if len(shapes := {row.values.shape for row in rows}) > 1:
        raise ValueError(
            f"the rows of {label} need equal lengths, not {sorted(shapes)}"
        )
    kinds = frozenset().union(*(row.kinds for row in rows))
    return Readings(np.stack([row.values for row in rows]), kinds)


def _typed(raw, label):
    """Read an array of one type. A hidden number has no type and no size."""
    data, hidden = np.ma.getdata(raw, subok=False), None
    kinds = _kinds(data.dtype.name, label)
    shown = data
    if np.ma.is_masked(raw):
        hidden = np.ma.getmaskarray(raw)
        shown = data[~hidden]
    if "i" in kinds:
        for value in shown[np.abs(shown.astype(np.float64)) >= LARGE][:1]:
            _refuse_large(value)
    if "b" not in kinds or hidden is not None:
        data = data.astype(np.float64, copy=False)
    if hidden is not None:
        data = np.where(hidden, np.nan, data)
    empty = not shown.size or "f" in kinds and np.isnan(shown).all()
    return Readings(data, frozenset() if empty else kinds)


def _cells(cells, shape, label):
    """Read numbers that can each have another type."""
    types = set(map(type, cells))
    if not all(map(_is_plain, types)):
        cells = [unpack(cell, label) for cell in cells]
        types = set(map(type, cells))
    kinds = set()
    for kind in types - {type(None)}:
        name = _PYTHON.get(kind)
        if name is None and issubclass(kind, np.generic):
            dtype = np.dtype(kind)
            name = dtype.name if dtype.type is kind else None
        # A subclass of a number can calculate in its own way.
        kinds |= _kinds(name or f"{kind.__qualname__} (from {kind.__module__})", label)
    if "i" in kinds:
        for value in cells:
            if isinstance(value, (int, np.integer)) and abs(int(value)) >= LARGE:
                _refuse_large(value)
    if TriBool in types:
        cells = [v.to_optional() if isinstance(v, TriBool) else v for v in cells]
        types = set(map(type, cells))
    flags = kinds == {"b"} and type(None) not in types
    data = np.array(cells, dtype=bool if flags else np.float64)
    if "f" in kinds and np.isnan([v for v in cells if isinstance(v, _FLOATS)]).all():
        kinds.remove("f")
    return Readings(data.reshape(shape), frozenset(kinds))


def _on_host(value, label):
    """Refuse a PyTorch or JAX array in a list. Live, it calculates in its own type."""
    from ._array import array_kind

    if (kind := array_kind(value)) != "numpy":
        raise TypeError(
            f"{label} holds a {kind} array, and a live rule calculates in the way of "
            "that library. Convert it to a number or a NumPy array"
        )
    return value


def unpack(cell, label):
    """Give the number of an array without a dimension, in the type of the array."""
    if _is_plain(type(cell)) or not hasattr(cell, "__array__"):
        return cell
    cell = np.asanyarray(_on_host(cell, label))
    if cell.ndim:
        raise ValueError(f"{label} holds an array in place of one number")
    return None if np.ma.is_masked(cell) else np.ma.getdata(cell)[()]


def _refuse_large(value):
    raise ValueError(
        f"the integer {value} is too large for a calculation in float64, scale or shift "
        "it before the check"
    )
