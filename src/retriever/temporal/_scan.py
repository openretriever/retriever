# SPDX-License-Identifier: Apache-2.0
"""Associative scans and ordered sliding reductions along the last axis.

An element is a tuple of arrays. The binary operation may be noncommutative
or non-idempotent. In particular a full block must never be counted twice.
"""

from __future__ import annotations


def scan(a, items, join):
    """Inclusive parallel prefix, linear total work and logarithmic depth."""
    n = items[0].shape[-1]
    if n < 2:
        return items
    if a.jax:
        from jax import lax

        return lax.associative_scan(join, items, axis=-1)
    even = tuple(x[..., : n - 1 : 2] for x in items)
    odd = tuple(x[..., 1::2] for x in items)
    pairs = scan(a, join(even, odd), join)
    if n == 2:
        return tuple(a.cat((x[..., :1], y)) for x, y in zip(items, pairs, strict=True))
    # All odd answers are known. Each remaining even answer needs one join.
    prev = tuple(y[..., : (n - 1) // 2] for y in pairs)
    more = join(prev, tuple(x[..., 2::2] for x in items))
    out = []
    for x, y, z in zip(items, pairs, more, strict=True):
        tail = a.stack((y[..., : z.shape[-1]], z)).reshape(
            *x.shape[:-1], 2 * z.shape[-1]
        )
        out.append(a.cat((x[..., :1], tail, y[..., z.shape[-1] :])))
    return tuple(out)


def blocks(a, items, width, join, prefix=None):
    """Van Herk trailing windows. Leading partial windows start at zero."""
    n = items[0].shape[-1]
    if n < 2 or width <= 1:
        return items
    if prefix is None:

        def prefix(parts, reverse):
            return scan(a, parts, (lambda x, y: join(y, x)) if reverse else join)

    if width >= n:
        return prefix(items, False)
    pad = -n % width
    length = n + pad
    tiles = tuple(
        (a.cat((x, x[..., :pad])) if pad else x).reshape(
            *x.shape[:-1], length // width, width
        )
        for x in items
    )
    head = tuple(
        x.reshape(*items[0].shape[:-1], length)[..., :n] for x in prefix(tiles, False)
    )
    # The queried suffix always ends at a full block. Padding is never selected.
    tail = tuple(
        a.flip(x).reshape(*items[0].shape[:-1], length)[..., : n - width + 1]
        for x in prefix(tuple(a.flip(x) for x in tiles), True)
    )
    combined = join(tail, tuple(x[..., width - 1 :] for x in head))
    aligned = a.ticks(n - width + 1) % width == 0
    return tuple(
        a.cat((x[..., : width - 1], a.where(aligned, x[..., width - 1 :], y)))
        for x, y in zip(head, combined, strict=True)
    )


def queue(a, items, start, stop, join, identity):
    """Ordered reduction on monotone half-open ranges with two stacks.

    Indices are clock metadata on the host. Columns and aggregates stay on
    their input device. Each column enters and leaves each stack at most once.
    """
    if not len(start):
        return items
    front, back, result = [], [], []
    left = right = 0
    agg = identity
    for lo, hi in zip(start, stop, strict=True):
        while right < hi:
            col = tuple(x[..., right] for x in items)
            back.append(col)
            agg = join(agg, col)
            right += 1
        while left < lo:
            if not front:
                while back:
                    front.append(join(back.pop(), front[-1] if front else identity))
                agg = identity
            front.pop()
            left += 1
        result.append(join(front[-1], agg) if front else agg)
    return tuple(a.stack(columns) for columns in zip(*result, strict=True))


def resident_ranges(a, items, start, stop, join, identity):
    """Device-only clock fallback. Reduce ordered dyadic interval covers.

    No scalar extraction or data-dependent shapes. Each level stores O(B*T)
    elements or fewer. Prepared clocks use blocks or the linear queue instead.
    """
    left = right = tuple(
        a.xp.broadcast_to(x[..., None], items[0].shape) for x in identity
    )
    while True:
        n = items[0].shape[-1]
        nonempty = start < stop
        take_l, take_r = nonempty & (start % 2 == 1), nonempty & (stop % 2 == 1)
        lval = join(left, tuple(x[..., a.clip(start, 0, n - 1)] for x in items))
        rval = join(tuple(x[..., a.clip(stop - 1, 0, n - 1)] for x in items), right)
        left = tuple(a.where(take_l, x, y) for x, y in zip(lval, left, strict=True))
        right = tuple(a.where(take_r, x, y) for x, y in zip(rval, right, strict=True))
        if n == 1:
            return join(left, right)
        items = join(
            tuple(x[..., : n - 1 : 2] for x in items),
            tuple(x[..., 1::2] for x in items),
        )
        start, stop = (start + 1) // 2, stop // 2


def log_sum(a, temperature):
    """Combine log weights represented by a shift and a shifted positive sum."""

    def combine(left, right):
        x, u = left
        y, v = right
        peak = a.xp.maximum(x, y)
        # Avoid differentiating inf - inf in empty windows.
        base = a.where((u + v) > 0, peak, 0.0)
        return peak, u * a.xp.exp((x - base) / temperature) + v * a.xp.exp(
            (y - base) / temperature
        )

    return combine


def log_item(a, x, minimum):
    valid = a.xp.isfinite(x)
    return a.where(valid, -x if minimum else x, -float("inf")), a.cast(valid, a.real)


def log_value(a, state, minimum, temperature):
    shift, total = state
    value = shift + temperature * a.xp.log(a.where(total > 0, total, 1.0))
    return a.where(total > 0, -value if minimum else value, float("nan"))


def reach(a, left, right):
    """Summary for 'guard until target', composed in chronological order."""
    g, seen = left
    h, next_seen = right
    return a.xp.minimum(g, h), a.xp.maximum(seen, a.xp.minimum(g, next_seen))
