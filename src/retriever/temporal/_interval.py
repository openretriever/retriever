# SPDX-License-Identifier: Apache-2.0
"""The set of values that each stream can have, and the reading of samples."""

from __future__ import annotations

from functools import reduce
from math import inf, nan
from operator import or_
from typing import Any, NamedTuple

import numpy as np

from ._array import array_kind, is_zero
from ._gate import WRAPS

TINY = float(np.finfo(np.float64).tiny)


class Signal(NamedTuple):
    """The set of values that a stream can have at each time.

    It holds the value of the live rule, and the value for each reading that can
    be in place of a gap. A number is between ``lo`` and ``hi``. A flag is surely
    true where ``lo`` is, and possibly true where ``hi`` is. If the live value is
    missing, every value is possible. An exact value has one array as both ends.
    """

    lo: Any
    hi: Any


def exact(x):
    return Signal(x, x)


def flip(x):
    """Swap the ends, for an argument in which a function decreases."""
    return Signal(x.hi, x.lo)


def monotone(fn, *xs):
    """Apply an increasing function. It gives the ends of the result from the ends."""
    lo = fn(*(x.lo for x in xs))
    if all(x.lo is x.hi for x in xs):
        return exact(lo)
    return Signal(lo, fn(*(x.hi for x in xs)))


def scan_ends(a, fn, *xs):
    """Apply an increasing scan. JAX compiles one scan for both ends."""
    if not a.jax or all(x.lo is x.hi for x in xs):
        return monotone(fn, *xs)
    return Signal(*a.vmap(fn)(*(a.xp.stack(x) for x in xs)))


def is_flag(a, x):
    return x.lo.dtype == a.boolean


def gaps(a, x):
    """Find where every value is possible. An exact signal gives None."""
    if x.lo is x.hi:
        return None
    if is_flag(a, x):
        return x.hi & ~x.lo
    return (x.lo == -inf) & (x.hi == inf)


def widen(a, x, *masks):
    """Make every value possible where one of the masks holds."""
    masks = [mask for mask in masks if mask is not None]
    if not masks:
        return x
    mask = reduce(or_, masks)
    if a.xp is np and not mask.any():
        return x
    if is_flag(a, x):
        return Signal(x.lo & ~mask, x.hi | mask)
    return Signal(a.where(mask, -inf, x.lo), a.where(mask, inf, x.hi))


def open_large(a, x):
    """Make every value possible where a finite end of an integer is 2**53 or more.

    A live integer is exact there, and a float is rounded.
    """
    ends = [x.lo] if x.lo is x.hi else x
    return widen(a, x, *((abs(v) >= 2.0**53) & a.xp.isfinite(v) for v in ends))


def lost(a, value, nonzero):
    """Find where JAX gave zero for a result that is not zero but smaller than TINY."""
    return (a.xp.abs(value) < TINY) & nonzero


def open_lost(a, x, masks, size=TINY):
    """Make the values nearer to zero than ``size`` possible where a mask holds."""
    mask, low, high = reduce(or_, masks), a.xp.minimum, a.xp.maximum
    return Signal(
        a.where(mask, low(x.lo, -size), x.lo), a.where(mask, high(x.hi, size), x.hi)
    )


def as_number(a, x):
    """A flag is the number 1 or 0."""
    return widen(a, exact(a.cast(x.lo, a.real)), gaps(a, x))


def as_margin(a, x):
    """A true flag has the margin inf, and a false one -inf."""
    if not is_flag(a, x):
        return x
    return monotone(lambda v: a.where(v, a.full((), inf), -inf), x)


def declared(x, flag, label):
    """Compare readings with the type that a rule declares for them."""
    v = x.values
    if flag:
        # Live, a dwell of the numbers 1 and 0 is a margin, and ~ counts -inf as true.
        if x.kinds - {"b"}:
            raise TypeError(
                f"{label} holds numbers, but it is declared with dtype=bool. Declare a "
                "number signal and write x != 0, or convert the readings with "
                "astype(bool) if none is missing"
            )
        known = array_kind(v) == "numpy" and not np.isnan(v).any()
        return v == 1 if known else v
    if "b" in x.kinds:
        raise TypeError(
            f"{label} holds flags, but it is declared as a number. Use dtype=bool"
        )
    if v.ndim and x.kinds & WRAPS:
        raise TypeError(
            f"{label} has the type {min(x.kinds & WRAPS)}, which wraps around if "
            "a live rule reads a whole array. Convert it to int64 or float"
        )
    return v


def samples(a, x, flag, label, stage=None):
    """Put readings on the device. Tell if the host knows that each one is a normal number."""
    v = declared(x, flag, label)
    if array_kind(v) != "numpy":
        return v, False
    known = bool((np.isfinite(v) & ((np.abs(v) >= TINY) | (v == 0))).all())
    dtype = a.boolean if v.dtype == bool else a.real
    if not v.ndim:
        # A scalar is no reading of a device, so it can be made there.
        return a.full((), v.item(), dtype), known
    return (stage or a.array)(v, dtype), known


def constant(a, value, flag):
    """Put one number of a rule on the device, or None for a gap. It tells what samples() does."""
    value = nan if value is None else float(value)
    if flag and value == value:
        return a.full((), value == 1, a.boolean), True
    return a.full((), value), value == 0 or abs(value) >= TINY


def read(a, x, shape, flag, known=False):
    """Turn checked samples into a signal. NaN and an infinite number are gaps."""
    x = a.xp.broadcast_to(x, shape)
    if x.dtype == a.boolean:
        return exact(x)
    if flag:
        return Signal(x == 1, x != 0)
    real = a.cast(x, a.real)
    if known:
        return exact(real)
    value = widen(a, exact(real), ~a.xp.isfinite(real))
    if "int" in str(x.dtype):
        # The host refuses a large integer. An error here would need a device read.
        return open_large(a, value)
    if a.jax:
        size = float(a.xp.finfo(x.dtype).tiny)
        value = open_lost(a, value, [lost(a, real, ~is_zero(a, x))], size)
    return value
