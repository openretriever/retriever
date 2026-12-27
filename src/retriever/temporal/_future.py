# SPDX-License-Identifier: Apache-2.0
"""Finite-trace, future-time strong until, including delayed witnesses."""

from __future__ import annotations

import numpy as np

from ._array import Arrays
from ._clock import rounding
from ._interval import scan_ends
from ._scan import blocks, queue, reach, resident_ranges, scan


def _ranges(clock, low, high):
    """Compute monotone witness endpoints and prove fixed offsets if possible."""
    cached = ("until", low, high)
    if cached in clock._plans:
        return clock._plans[cached]
    host = clock._host is not None
    a = Arrays() if host else Arrays.infer([clock._times])
    t = clock._host if host else clock._times
    n = len(t)
    i = a.ticks(n)
    start = i
    if low:
        # A witness with the time of the current sample is not a later one.
        later = a.search(t, t, right=True)
        start = a.xp.maximum(later, a.search(t, t + low - rounding(a, t, low, low)))
    if high is None:
        stop = a.full((n,), n, a.index)
    else:
        stop = a.search(t, t + high + rounding(a, t, high, high), right=True)
    tile = None
    if host:
        delay, width = int(np.max(start - i)), int(np.max(stop - start))
        if np.array_equal(start, np.minimum(i + delay, n)) and np.array_equal(
            stop, np.minimum(start + width, n)
        ):
            tile = delay, width
    result = start, stop, tile
    clock._plans[cached] = result
    return result


def _fixed(a, p, q, delay, width):
    """Reverse the time axis and the ordered join to reuse trailing blocks."""
    n = p.shape[1]
    if width == 0 or delay >= n:
        return a.full(p.shape, False, p.dtype)
    pair = a.flip(p), a.flip(q)

    def join(left, right):
        return reach(a, right, left)

    result = a.flip(blocks(a, pair, width, join)[1])
    if delay:
        # Witnesses start later, but the guard starts now.
        before = blocks(
            a,
            (pair[0],),
            delay,
            lambda lft, rgt: (a.xp.minimum(lft[0], rgt[0]),),
            lambda xs, reverse: (a.prefix(xs[0], True),),
        )[0]
        shifted = a.cat((result[:, delay:], a.full((len(p), delay), False, p.dtype)))
        result = a.xp.minimum(a.flip(before), shifted)
    return result


def future(a, clock, p, q, start, stop):
    n = p.lo.shape[1]
    if not n:
        return q
    unlimited = start == 0 and stop is None
    if not unlimited:
        first, last, tile = _ranges(clock, start, stop)
        if tile is None and a.jax and clock._host is not None:
            first, last = (a.stage(index, a.index) for index in (first, last))

    def witness(guard, goal):
        if unlimited:
            state = scan(a, (a.flip(guard), a.flip(goal)), lambda x, y: reach(a, y, x))
            return a.flip(state[1])
        if tile is not None:
            return _fixed(a, guard, goal, *tile)
        ident = (
            a.full((len(guard),), True, guard.dtype),
            a.full((len(guard),), False, guard.dtype),
        )
        reduce = queue if clock._host is not None and not a.jax else resident_ranges
        found = reduce(
            a, (guard, goal), first, last, lambda x, y: reach(a, x, y), ident
        )[1]
        if not start:
            return found
        ticks = range(n) if reduce is queue else a.ticks(n)
        before = reduce(
            a,
            (guard,),
            ticks,
            first,
            lambda x, y: (a.xp.minimum(x[0], y[0]),),
            ident[:1],
        )[0]
        return before & found

    return scan_ends(a, witness, p, q)
