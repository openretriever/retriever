# SPDX-License-Identifier: Apache-2.0
"""Operators with memory. Each one is increasing, so the ends of a set give the ends."""

from __future__ import annotations

from math import inf, nan

from ._interval import exact, gaps, is_flag, monotone, scan_ends, widen
from ._scan import log_item, log_sum, log_value, scan


def _decided(a, x):
    """The end that decides the sign, NaN if both signs are possible."""
    return a.where(x.lo >= 0, x.lo, a.where(x.hi < 0, x.hi, nan))


def extreme(a, x, y, minimum, temp=None):
    """The smaller or larger of two streams, missing if one of them is."""
    if temp and not is_flag(a, x):
        items = (log_item(a, _decided(a, v), minimum) for v in (x, y))
        return exact(log_value(a, log_sum(a, temp)(*items), minimum, temp))
    result = monotone(lambda u, v: a.extreme(u, v, minimum), x, y)
    return widen(a, result, gaps(a, x), gaps(a, y))


def _soft_fold(a, x, minimum, window, temp):
    state, join = log_item(a, _decided(a, x), minimum), log_sum(a, temp)
    if window is None:
        state = scan(a, state, join)
    else:
        n = x.lo.shape[:-1]
        state = window.reduce(a, state, join, (a.full(n, -inf), a.full(n, 0.0)))
    return exact(log_value(a, state, minimum, temp))


def fold(a, x, minimum, window=None, temp=None):
    """The extreme of all samples so far, or of a trailing window.

    A gap makes a window of numbers missing. Without a window, a live extreme skips
    the gap, so one end stays known.
    """
    flag = is_flag(a, x)
    if temp and not flag:
        return _soft_fold(a, x, minimum, window, temp)
    if window is None:
        return scan_ends(a, lambda v: a.prefix(v, minimum), x)

    def reduce(v, low):
        identity = low if v.dtype == a.boolean else inf if low else -inf
        return window.reduce(
            a,
            (v,),
            lambda left, right: (a.extreme(left[0], right[0], low),),
            (a.full(v.shape[:-1], identity, v.dtype),),
            lambda xs, reverse: (a.prefix(xs[0], low),),
        )[0]

    result = scan_ends(a, lambda v: reduce(v, minimum), x)
    missing = None if flag else gaps(a, x)
    if missing is not None:
        missing = reduce(missing, False)
    if window.resident or window.ready:
        # The lowest value stands for a dwell that is not complete.
        full = window.ready
        if not window.resident:
            full = a.ticks(x.lo.shape[-1]) >= full
        lowest = False if flag else -inf
        result = monotone(lambda v: a.where(full, v, lowest), result)
    return widen(a, result, missing)


def held(a, on, clock, threshold):
    """A run of flags starts immediately after its last sample that is not true."""
    times = clock._times
    if not len(times):
        return on
    i = a.ticks(len(times))
    last = a.prefix(a.where(on, -1, i), False)
    start = a.clip(last + 1, 0, len(times) - 1)
    return on & ((times - times[start]) >= threshold)


def latch(a, on, keep=None):
    """True since the last ``on`` if ``keep`` held at each later sample."""
    if keep is None:
        return a.prefix(on, False)
    i = a.ticks(on.shape[-1])
    start = a.prefix(a.where(on, i, -2), False)
    end = a.prefix(a.where(keep, -1, i), False)
    return start >= end


def previous(a, x, initial):
    if not x.lo.shape[-1]:
        return x
    return monotone(lambda v, first: a.cat((first, v[:, :-1])), x, initial)
