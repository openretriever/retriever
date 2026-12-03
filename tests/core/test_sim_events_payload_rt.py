"""retriever.sim.events.payload_diff against its exact reference comparison, on random and exhaustive payloads.

payload_diff compares numeric arrays and lists with a vectorized fast path. The
reference (``events._same(a, b, tol, fast=False)``) is the exact comparison
alone. A seeded generator draws pairs of related payloads of every kind (0-d
arrays, numpy scalars, lists against arrays, mixed lists, every datetime and
timedelta unit, NaN and infinities, integers beyond 64 bits) and checks that
payload_diff equals the reference, both ways round. Numeric pairs are also
checked against a separate rule written here with fractions.
"""

from __future__ import annotations

import datetime as dt
import itertools
import math
import random
import warnings
from decimal import Decimal
from fractions import Fraction

import pytest

np = pytest.importorskip("numpy")

import retriever.sim.events as events  # noqa: E402
from retriever.sim.events import payload_diff  # noqa: E402

UNITS = ("Y", "M", "W", "D", "h", "m", "s", "ms", "us", "ns", "ps", "fs", "as")
INT_TYPES = (np.int8, np.int16, np.int32, np.int64, np.uint8, np.uint16, np.uint32, np.uint64)
TOLS = (0, 0.0, 1e-9, 1e-6, 0.5, 1.0, 1e3, 10**400, 2**1024 + 1, 2**1025, math.inf, Fraction(1, 3))
N_PAIRS = 24000


def fast(a, b, tol=0.0):
    return payload_diff({"x": a}, {"x": b}, ("x",), tol=tol) == {}


def reference(a, b, tol=0.0):
    return events._same(a, b, events._tolerance(tol), False)


def fast_raw(a, b, tol=0.0):
    """The fast comparison without payload_diff's guard, so an exception inside it fails the test."""
    return events._same(a, b, events._tolerance(tol), True)


# -- a rule for flat numeric sequences, written separately with fractions --------------------------------


def _number(v):
    """``("bool", b)``, ``("nan",)``, ``("inf", sign)``, or ``("num", Fraction, is_integer)``."""
    if isinstance(v, (bool, np.bool_)):
        return ("bool", bool(v))
    if isinstance(v, (int, np.integer)):
        return ("num", Fraction(int(v)), True)
    if isinstance(v, Fraction):
        return ("num", v, False)
    if np.isnan(v):
        return ("nan",)
    if np.isinf(v):
        return ("inf", 1 if v > 0 else -1)
    return ("num", Fraction(*v.as_integer_ratio()), False)


def numeric_rule(a, b, tol):
    """The payload rules for two flat sequences of numbers and bools, or None when they are not that."""
    def items(x):
        if isinstance(x, np.ma.MaskedArray):
            return None
        if isinstance(x, np.ndarray):
            return list(x) if x.ndim == 1 and x.dtype.kind in "biuf" else None
        if isinstance(x, list) and all(isinstance(v, (bool, int, float, Fraction, np.bool_, np.integer, np.floating))
                                       and not isinstance(v, np.timedelta64) for v in x):   # an np.integer
            return x
        return None
    xa, xb = items(a), items(b)
    if xa is None or xb is None:
        return None
    if len(xa) != len(xb):
        return False
    for u, v in zip(xa, xb):
        p, q = _number(u), _number(v)
        if p[0] != q[0]:
            return False
        if p[0] != "num":
            if p != q:
                return False
        elif p[1] != q[1]:
            if (p[2] and q[2]) or tol == 0:
                return False
            if tol != math.inf and abs(p[1] - q[1]) > Fraction(tol):
                return False
    return True


# -- the generator ------------------------------------------------------------------------------------------


class Gen:
    """Random related payload pairs; ``pair()`` gives ``(a, b, tol)``."""

    def __init__(self, seed):
        self.r = random.Random(seed)

    def pick(self, options):
        return options[self.r.randrange(len(options))]

    # integers and floats, and their representations

    def int_value(self):
        r = self.r
        return self.pick([
            lambda: r.randint(-5, 5),
            lambda: r.randint(-10**6, 10**6),
            lambda: 2**53 + r.randint(-3, 3),
            lambda: 2**63 - 1 - r.randint(0, 3),
            lambda: -2**63 + r.randint(0, 3),
            lambda: 2**64 - 1 - r.randint(0, 3),
            lambda: self.pick([10**30, -10**400, 2**100 + 1]),
        ])()

    def int_repr(self, v):
        options = [v, v, Fraction(v)]
        options += [t(v) for t in INT_TYPES if np.iinfo(t).min <= v <= np.iinfo(t).max]
        if abs(v) <= 2**53:
            options.append(float(v))
        return self.pick(options)

    def float_value(self):
        r = self.r
        return self.pick([
            lambda: r.uniform(-10, 10),
            lambda: float(r.randint(-100, 100)),
            lambda: self.pick([0.1, 0.2, 0.3, 1.1, -0.0, 0.0, 5e-324, 2.2250738585072014e-308,
                               1.7976931348623157e308, -1.7976931348623157e308, 0.5, 2.0**-30]),
            lambda: math.ldexp(r.random(), r.randint(-1074, 1023)),
            lambda: float(2**53 + 2 * r.randint(-3, 3)),
            lambda: float(2**63 + 2**11 * r.randint(-2, 2)),
            lambda: self.pick([math.nan, math.inf, -math.inf]),
            lambda: r.uniform(-1e18, 1e18),
        ])()

    def float_repr(self, f):
        options = [f, f, np.float64(f), np.longdouble(f)]
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for t in (np.float32, np.float16):
                if math.isnan(f) or float(t(f)) == f:
                    options.append(t(f))
        if math.isfinite(f):
            options.append(Fraction(f))
            if f == int(f):
                options.append(int(f))
        return self.pick(options)

    def nudge_float(self, f, tol):
        """``f`` moved by about ``tol`` (or one float step), to land near the ``|a - b| <= tol`` boundary."""
        if not math.isfinite(f):
            return f
        t = float(tol) if isinstance(tol, (int, float, Fraction)) and tol < 1e300 else 1.0
        g = self.pick([f, f, math.nextafter(f, math.inf), math.nextafter(f, -math.inf), f + t, f - t,
                       f + math.nextafter(t, 0.0), f + math.nextafter(t, math.inf), f + 2 * t, f * (1 + 2**-52)])
        return g if math.isfinite(g) else f

    def real_pair(self, tol):
        r = self.r
        if r.random() < 0.4:
            v = self.int_value()
            w = v + self.pick([0, 0, 1, -1, 2])
            b = self.int_repr(w) if r.random() < 0.6 or abs(w) > 1e300 else self.float_repr(float(w))
            return self.int_repr(v), b
        f = self.float_value()
        return self.float_repr(f), self.float_repr(self.nudge_float(f, tol))

    # datetimes and timedeltas of every unit

    def time_value(self):
        r = self.r
        unit, kind = self.pick(UNITS), self.pick(["datetime64", "timedelta64"])
        if r.random() < 0.06:
            return getattr(np, kind)("NaT", unit)
        count = self.pick([0, 1, -1, r.randint(-1000, 1000), r.randint(-2**40, 2**40), 2**62, -2**62, 2**63 - 1])
        return getattr(np, kind)(count, unit)

    def time_twin(self, x):
        """The same instant or duration in another unit when numpy converts it exactly, or a Python object."""
        r = self.r
        if r.random() < 0.3:
            try:
                if isinstance(x, np.datetime64) and not np.isnat(x):
                    return x.astype("datetime64[us]").item() if r.random() < 0.5 else x.astype("datetime64[D]").item()
                if isinstance(x, np.timedelta64) and not np.isnat(x):
                    return x.astype("timedelta64[us]").item()
            except (OverflowError, ValueError, TypeError):
                pass
        unit = self.pick(UNITS)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                y = x.astype(f"{x.dtype.kind}8[{unit}]")
            except (TypeError, ValueError, OverflowError):
                return x
        return y if r.random() < 0.7 else y + self.pick([np.timedelta64(1, unit), np.timedelta64(-1, unit)])

    def python_time(self):
        r = self.r
        d = dt.datetime(r.randint(1, 9999), r.randint(1, 12), r.randint(1, 28), r.randint(0, 23), r.randint(0, 59),
                        r.randint(0, 59), self.pick([0, r.randint(0, 999999)]))
        return self.pick([d, d.date(), dt.timedelta(days=r.randint(-10**6, 10**6), microseconds=r.randint(0, 10**6))])

    # other scalars

    def other_scalar(self):
        r = self.r
        return self.pick([
            lambda: self.pick([True, False, np.bool_(True), np.bool_(False)]),
            lambda: self.pick([None, "a", "b", np.str_("a"), b"a", np.bytes_(b"a")]),
            lambda: self.pick([complex(1, 0), complex(1, 2), np.complex64(1 + 2j), np.complex128(0.1 + 0j),
                               Decimal("1"), Decimal("0.1"), Decimal("NaN"), complex(math.nan, 0)]),
            lambda: Fraction(r.randint(-9, 9), self.pick([1, 2, 3, 2**60])),
        ])()

    def scalar(self):
        r = self.r
        kind = r.random()
        if kind < 0.3:
            return self.int_repr(self.int_value())
        if kind < 0.6:
            return self.float_repr(self.float_value())
        if kind < 0.75:
            return self.time_value()
        if kind < 0.8:
            return self.python_time()
        return self.other_scalar()

    def scalar_twin(self, x, tol):
        """A value related to ``x``: the same value in another type, a nudged value, or something else."""
        r = self.r
        if r.random() < 0.1:
            return self.scalar()
        if isinstance(x, (np.datetime64, np.timedelta64)):
            return self.time_twin(x)
        if isinstance(x, (dt.date, dt.timedelta)):
            if isinstance(x, dt.timedelta):
                return np.timedelta64(x) if r.random() < 0.5 else x + dt.timedelta(microseconds=1)
            return np.datetime64(x) if r.random() < 0.7 else x
        if isinstance(x, (bool, np.bool_)):
            return self.pick([bool(x), np.bool_(x), int(x), not x])
        if isinstance(x, (int, np.integer)):
            v = int(x) + self.pick([0, 0, 1, -1])
            return self.int_repr(v) if r.random() < 0.7 or abs(v) > 1e300 else self.float_repr(float(v))
        if isinstance(x, (float, np.floating)):
            return self.float_repr(self.nudge_float(float(x), tol))
        if isinstance(x, Fraction):
            return self.pick([x, float(x) if abs(x) < 1e300 else x, x + Fraction(1, 10**30)])
        return self.pick([x, self.other_scalar()])

    # arrays and lists

    def array(self):
        r = self.r
        shape = self.pick([(), (0,), (1,), (3,), (5,), (2, 3), (0, 2), (4, 1), (48,)])
        size = math.prod(shape)
        kind = self.pick(["int", "uint", "float", "float", "bool", "complex", "time", "str"])
        if kind == "int":
            t = self.pick(INT_TYPES[:4])
            lo, hi = np.iinfo(t).min, np.iinfo(t).max
            values = [self.pick([r.randint(lo, hi), r.randint(-3, 3), hi, lo + 1]) for _ in range(size)]
            return np.array(values, dtype=t).reshape(shape)
        if kind == "uint":
            t = self.pick(INT_TYPES[4:])
            hi = np.iinfo(t).max
            return np.array([self.pick([r.randint(0, hi), r.randint(0, 3), hi]) for _ in range(size)],
                            dtype=t).reshape(shape)
        if kind == "float":
            t = self.pick([np.float64, np.float64, np.float32, np.float16])
            with np.errstate(all="ignore"):
                return np.array([self.float_value() for _ in range(size)], dtype=np.float64).astype(t).reshape(shape)
        if kind == "bool":
            return np.array([r.random() < 0.5 for _ in range(size)], dtype=bool).reshape(shape)
        if kind == "complex":
            return (np.array([r.uniform(-2, 2) for _ in range(size)])
                    + 1j * np.array([self.pick([0.0, 1.0]) for _ in range(size)])).reshape(shape)
        if kind == "time":
            dtype = f"{self.pick(['M8', 'm8'])}[{self.pick(UNITS)}]"
            values = [self.pick([r.randint(-1000, 1000), -2**63, 2**62]) for _ in range(size)]
            return np.array(values, dtype=np.int64).view(dtype).reshape(shape)
        return np.array([self.pick(["a", "b", "cd"]) for _ in range(size)]).reshape(shape)

    def array_twin(self, x, tol):
        r = self.r
        variant = self.pick(["copy", "list", "list", "tuple", "nested_tuple", "astype", "perturb", "replace",
                             "reshape", "object", "nan", "masked", "zero_d", "int_float"])
        if variant == "copy":
            return x.copy()
        if variant == "list":
            return x.tolist() if x.dtype.kind not in "Mm" else list(x.ravel())
        if variant == "tuple" and x.ndim:
            return tuple(x.tolist()) if x.dtype.kind not in "Mm" else tuple(x)
        if variant == "nested_tuple" and x.ndim == 2:
            return [tuple(row) for row in x.tolist()]
        if variant == "astype":
            t = self.pick(["int64", "uint64", "float64", "float32", "float16", "bool", "complex128", "object",
                           "longdouble", "clongdouble"])
            with np.errstate(all="ignore"), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    return x.astype(t)
                except (TypeError, ValueError, OverflowError):
                    return x
        if variant == "perturb" and x.dtype.kind in "iuf" and x.size:
            with np.errstate(all="ignore"), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                y = x.astype(np.float64).ravel().copy()
                k = r.randrange(y.size)
                y[k] = self.nudge_float(float(y[k]), tol)
                return y.reshape(x.shape)
        if variant == "replace" and x.size:
            items = x.ravel().tolist() if x.dtype.kind not in "Mm" else list(x.ravel())
            k = r.randrange(len(items))
            items[k] = self.scalar_twin(items[k], tol) if r.random() < 0.7 else self.scalar()
            return items                                  # flat: for a 2-D array, also a shape change
        if variant == "reshape" and x.size > 1:
            return x.reshape(-1) if x.ndim > 1 else x.reshape(1, -1)
        if variant == "object":
            return x.astype(object) if x.dtype.kind not in "Mm" else np.array(list(x.ravel()), dtype=object)
        if variant == "nan" and x.dtype.kind == "f" and x.size:
            y = x.copy().ravel()
            y[r.randrange(y.size)] = np.nan
            return y.reshape(x.shape)
        if variant == "masked" and x.size:
            mask = np.zeros(x.shape, dtype=bool)
            mask.ravel()[r.randrange(x.size)] = r.random() < 0.5
            return np.ma.masked_array(x, mask=mask)
        if variant == "zero_d" and x.size:
            return np.array(x.ravel()[0])
        if variant == "int_float" and x.dtype.kind in "iu":
            with np.errstate(all="ignore"):
                return x.astype(np.float64)
        return x.copy()

    def mixed_list(self):
        return [self.scalar() if self.r.random() < 0.5 else self.pick([1, 0.5, True, None, math.nan, 2**64, "a"])
                for _ in range(self.r.randint(0, 6))]

    # nested payloads

    def value(self, depth=0):
        r = self.r
        kind = r.random()
        if depth >= 2 or kind < 0.35:
            return self.scalar()
        if kind < 0.65:
            return self.array()
        if kind < 0.75:
            return self.mixed_list()
        if kind < 0.85:
            return [self.value(depth + 1) for _ in range(r.randint(0, 3))]
        if kind < 0.9:
            return tuple(self.value(depth + 1) for _ in range(r.randint(0, 3)))
        return {self.pick(["a", "b", 1, 2.0, (1, 2)]): self.value(depth + 1) for _ in range(r.randint(0, 3))}

    def twin(self, v, tol):
        r = self.r
        if isinstance(v, np.ndarray):
            return self.array_twin(v, tol)
        if isinstance(v, dict):
            items = [(k, self.twin(x, tol)) for k, x in v.items()]
            r.shuffle(items)
            if items and r.random() < 0.1:
                k, x = items[0]
                items[0] = (self.pick([k, "z", 1.0, True]), x)
            return dict(items)
        if isinstance(v, (list, tuple)):
            items = [self.twin(x, tol) if r.random() < 0.5 else x for x in v]
            if r.random() < 0.2:
                try:
                    return np.array(items)
                except (TypeError, ValueError, OverflowError):
                    pass
            container = type(v) if r.random() < 0.9 else (tuple if isinstance(v, list) else list)
            return container(items)
        return self.scalar_twin(v, tol)

    def pair(self):
        r = self.r
        tol = self.pick(TOLS)
        kind = r.random()
        if kind < 0.25:
            a, b = self.real_pair(tol)
        elif kind < 0.35:
            a = self.time_value()
            b = self.time_twin(a)
        elif kind < 0.45:
            a = self.mixed_list()
            b = [self.scalar_twin(x, tol) if r.random() < 0.3 else x for x in a]
            if r.random() < 0.3:
                try:
                    b = np.array(b)
                except (TypeError, ValueError, OverflowError):
                    pass
        else:
            a = self.value()
            b = self.twin(a, tol)
        if r.random() < 0.1 and not isinstance(a, np.ndarray):
            try:
                a = np.array(a, dtype=object)             # an object array (0-d for a scalar)
            except (TypeError, ValueError):
                pass
        return a, b, tol


def test_payload_diff_equals_the_exact_reference_on_random_pairs(monkeypatch):
    gen = Gen(20261203)
    used = []
    real_fast_same = events._fast_same

    def counting(*args):
        result = real_fast_same(*args)
        used.append(result is not None)
        return result

    monkeypatch.setattr(events, "_fast_same", counting)
    checked = equal = by_rule = 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")              # the generator's own casts
        for _ in range(N_PAIRS):
            a, b, tol = gen.pair()
            want = reference(a, b, tol)
            assert reference(b, a, tol) == want, (a, b, tol)
            got, back = fast(a, b, tol), fast(b, a, tol)
            assert got == want and back == want, (a, b, tol, got, back, want)
            assert fast_raw(a, b, tol) == want, (a, b, tol)
            rule = numeric_rule(a, b, tol)
            if rule is not None:
                assert want == rule, (a, b, tol, want, rule)
                by_rule += 1
            checked += 1
            equal += want
    assert checked == N_PAIRS
    assert 0.2 * N_PAIRS < equal < 0.8 * N_PAIRS                # both outcomes are common
    assert sum(used) > 4000 and by_rule > 2000                  # the fast path and the fraction rule both ran


def test_numeric_boundary_pairs_agree_with_the_reference_and_the_fraction_rule():
    rng = np.random.default_rng(7)
    big = 2**60
    for tol in (1e-9, 1e-6, 0.5, 1.0, 2.0**-30, 3.0, Fraction(1, 3), 10**400, math.inf):
        t = float(tol) if tol != 10**400 else 1.0
        for x in (rng.normal(size=64), rng.normal(size=64) * 1e18, np.arange(64) + 0.5, np.zeros(64),
                  np.full(64, 5e-324), rng.integers(-10**6, 10**6, 64).astype(float)):
            for y in (x + t, x - t, np.nextafter(x + t, np.inf), np.nextafter(x + t, -np.inf), x * (1 + 2**-52), x):
                for a, b in ((x, y), (x.tolist(), y), (x.astype(np.float32), y), (x, y.tolist())):
                    want = reference(a, b, tol)
                    assert fast(a, b, tol) == want == fast(b, a, tol), (a, b, tol)
                    assert numeric_rule(list(np.asarray(a)), list(np.asarray(b)), tol) == want
        ints = np.array([big + 1, big - 1, 2**63 - 1, -2**63, 7], dtype=np.int64)
        for f in (ints.astype(np.float64), ints.astype(np.float64) + t, np.nextafter(ints.astype(np.float64), np.inf)):
            for a in (ints, ints.tolist()):
                want = reference(a, f, tol)
                assert fast(a, f, tol) == want == fast(f, a, tol), (a, f, tol)
                assert numeric_rule(list(ints), list(f), tol) == want
        u = np.array([2**64 - 1, 2**63, 0], dtype=np.uint64)
        for f in (u.astype(np.float64), u.astype(np.float64) - t):
            assert fast(u, f, tol) == reference(u, f, tol) == numeric_rule(list(u), list(f), tol)


def _numpy_equal(x, y):
    """numpy's own ``x == y`` for two datetime64 (or two timedelta64) scalars, or None when it may overflow."""
    try:
        unit = np.datetime_data(np.promote_types(x.dtype, y.dtype))[0]
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            fx, fy = x.astype(f"{x.dtype.kind}8[{unit}]"), y.astype(f"{y.dtype.kind}8[{unit}]")
            if fx.astype(x.dtype) != x or fy.astype(y.dtype) != y:
                return None                              # the common unit wraps one of them
    except (OverflowError, TypeError, ValueError, RuntimeWarning, DeprecationWarning):
        return None
    return bool(fx == fy)


@pytest.mark.parametrize("kind", ["datetime64", "timedelta64"])
def test_every_unit_pair_compares_without_raising_and_matches_numpy_where_numpy_is_exact(kind):
    counts = (0, 1, -1, 7, 2**40, -2**40, 2**62, 2**63 - 1)
    checked = 0
    with warnings.catch_warnings():
        warnings.simplefilter("error")                   # no numpy overflow warning either
        for u, v in itertools.product(UNITS, UNITS):
            code = "M8" if kind == "datetime64" else "m8"
            a = np.array(counts, dtype=np.int64).view(f"{code}[{u}]")
            b = np.array(counts, dtype=np.int64).view(f"{code}[{v}]")
            for x, y in itertools.product(a, b):          # scalars: every count against every count
                want = reference(x, y)
                assert fast(x, y) == want == fast(y, x)
                calendar = kind == "timedelta64" and (u in "YM" or v in "YM")
                expected = None if calendar and u != v else _numpy_equal(x, y)
                if calendar and u == v:
                    expected = int(x.astype(np.int64)) == int(y.astype(np.int64))
                if expected is not None:
                    assert want == expected, (x, y)
                    checked += 1
            for x, y in ((a, b), (list(a), b), (a, list(b)), (list(a), list(b))):
                assert fast(x, y) == reference(x, y) == fast(y, x)
            assert fast(a, a.copy()) and fast(list(a), a)                # the same values in one unit
    assert checked > 13 * 13 * 8                                        # numpy is exact for many pairs


def test_extended_precision_floats_are_never_rounded():
    one = np.longdouble(1)
    x = one + np.ldexp(one, -60)      # 1 + 2**-60 where a long double holds it; exactly 1 where it is a double
    held = bool(x != one)
    for a, b in ((x, 1.0), (np.array([x]), [1.0]), (np.array([x, 2]), np.array([1.0, 2.0])),
                 (np.clongdouble(x), complex(1)), (np.array([x], dtype=np.clongdouble), np.array([1 + 0j]))):
        assert fast(a, b) is not held and fast(b, a) is not held and fast(a, a)
    if held:
        assert fast(x, 1.0, tol=2.0**-60) and not fast(x, 1.0, tol=2.0**-61)
        assert fast(np.array([x]), np.array([1.0]), tol=np.longdouble(2.0) ** -60)
        assert not fast(np.array([x]), [1.0], tol=2.0**-61)
    assert fast(1.0, 1.0 + 2.0**-52, tol=np.longdouble(2.0) ** -52)
    # where a long double is 64 bits, its arrays take the fast path; values near tol are re-checked exactly
    near = np.array([-3.5, 1000.5, -np.inf], dtype=np.longdouble)
    assert fast_raw(near, [-4.0, 0.5, -np.inf], tol=1000) and fast_raw([-4.0], near[:1], tol=0.5)
    assert not fast_raw(near[1:2], np.array([0.5]), tol=999.75) and fast_raw(near, near.astype(object), tol=1e-9)


def test_calendar_units_are_converted_by_the_calendar():
    # 2020 is a leap year; 1900 is not; 2000 is
    assert fast(np.datetime64("2020", "Y"), np.datetime64("2020-01-01T00:00", "m"))
    assert fast(np.datetime64("2020-03", "M"), np.datetime64("2020-02-29", "D") + np.timedelta64(1, "D"))
    assert fast(np.datetime64("1900-03", "M"), np.datetime64("1900-02-28", "D") + np.timedelta64(1, "D"))
    assert fast(np.datetime64("2000-03", "M"), np.datetime64("2000-02-29", "D") + np.timedelta64(1, "D"))
    assert fast(np.datetime64("1969-12", "M"), np.datetime64("1969-12-01", "D"))   # before 1970
    assert fast(np.datetime64("-0001", "Y"), np.datetime64("-0001-01-01", "D"))   # astronomical year -1
    assert fast(np.array([2], dtype="M8[3M]")[0], np.datetime64("1970-07", "M"))  # a unit of 3 months
    far = np.datetime64(10**15, "Y")                     # beyond every finer unit: never wrapped
    assert not fast(far, np.datetime64(1, "as")) and not fast(far, np.datetime64(0, "D"))
    assert fast(far, np.array([10**15 * 12], dtype="M8[M]")[0])
    week = np.datetime64(1, "W")
    assert fast(week, np.datetime64("1970-01-08", "D")) and fast(week, dt.datetime(1970, 1, 8))


def test_python_datetimes_are_the_same_kind_as_numpy_datetimes():
    assert fast(dt.datetime(2020, 1, 1, 12, 30, 0, 250), np.datetime64("2020-01-01T12:30:00.000250"))
    assert fast(dt.date(2020, 1, 1), np.datetime64("2020-01-01"))
    assert fast(dt.date(2020, 1, 1), dt.datetime(2020, 1, 1))              # a date is its midnight
    assert not fast(dt.datetime(2020, 1, 1, 0, 0, 1), dt.date(2020, 1, 1))
    assert fast([dt.date(2020, 1, 1)], np.array(["2020-01-01"], dtype="M8[D]"))
    assert fast(dt.timedelta(seconds=5, microseconds=1), np.timedelta64(5000001, "us"))
    assert fast(dt.timedelta(days=-1), np.timedelta64(-24, "h"))
    assert not fast(dt.timedelta(0), dt.datetime(1970, 1, 1))              # a duration is not an instant
    utc = dt.timezone.utc
    plus1 = dt.timezone(dt.timedelta(hours=1))
    assert fast(dt.datetime(2020, 1, 1, 1, tzinfo=plus1), dt.datetime(2020, 1, 1, tzinfo=utc))
    assert not fast(dt.datetime(2020, 1, 1, tzinfo=utc), dt.datetime(2020, 1, 1))    # aware never equals naive
    assert not fast(dt.datetime(2020, 1, 1, tzinfo=utc), np.datetime64("2020-01-01"))


def test_pandas_times_keep_nanoseconds_and_nat_equals_nothing():
    pd = pytest.importorskip("pandas")
    ts = pd.Timestamp("2020-01-01 00:00:00.000000001")
    assert fast(ts, np.datetime64("2020-01-01T00:00:00.000000001"))
    assert not fast(ts, pd.Timestamp("2020-01-01"))
    assert fast(pd.Timedelta(1, "ns"), np.timedelta64(1, "ns"))
    assert not fast(pd.NaT, pd.NaT) and not fast(pd.NaT, np.datetime64("NaT"))


def test_durations_in_years_or_months_equal_only_the_same_unit_and_count():
    assert fast(np.timedelta64(1, "Y"), np.timedelta64(1, "Y"))
    assert not fast(np.timedelta64(1, "Y"), np.timedelta64(12, "M"))
    assert not fast(np.timedelta64(1, "M"), np.timedelta64(30, "D"))
    assert not fast(np.timedelta64(1, "Y"), dt.timedelta(days=365))
    assert fast(np.array([3], dtype="m8[2M]")[0], np.timedelta64(6, "M"))     # count of whole months
    assert fast(np.array([1, 2], dtype="m8[M]"), [np.timedelta64(1, "M"), np.timedelta64(2, "M")])
    assert fast(np.timedelta64(5), np.timedelta64(5))                          # no unit: the count only
    assert not fast(np.timedelta64(5), np.timedelta64(5, "s"))
    assert fast(np.timedelta64(1, "W"), np.timedelta64(7 * 86400 * 10**6, "us"))


def test_nat_equals_nothing_in_every_unit_and_container():
    for unit in UNITS:
        for kind in ("datetime64", "timedelta64"):
            nat = getattr(np, kind)("NaT", unit)
            assert not fast(nat, nat) and not fast(np.array([nat]), np.array([nat]))
            assert not fast([nat], np.array([nat])) and not fast([nat], [nat])
            assert not fast({"t": nat}, {"t": nat})


def test_scalar_never_equals_a_one_item_sequence():
    for x in (5, 2.5, True, None, "a", b"a", np.int64(5), np.float32(2.5), np.datetime64("2020-01-01"),
              np.timedelta64(1, "s"), complex(1), Decimal(1), Fraction(1, 3), dt.date(2020, 1, 1), np.array(5)):
        for wrap in (lambda v: [v], lambda v: (v,), lambda v: np.array([v])):
            assert not fast(x, wrap(x)) and not fast(wrap(x), x), x
    assert not fast(np.array(3), np.array([3]))
    assert fast(np.array(3), 3) and fast(np.array([3]), [3])


def test_non_real_numbers_keep_exact_equality_among_themselves():
    assert fast(Decimal("1"), complex(1)) and fast(Decimal("0.5"), np.complex64(0.5))
    assert not fast(Decimal("0.1"), complex(0.1))         # 0.1 as a float is not one tenth
    assert fast(Decimal("1.0"), Decimal("1.00")) and fast(Decimal("-0"), complex(0.0))
    assert not fast(Decimal("NaN"), Decimal("NaN")) and not fast(complex(math.nan, 1), complex(math.nan, 1))
    assert not fast(Decimal("sNaN"), Decimal("sNaN"))     # never raises InvalidOperation
    assert fast(Decimal("Infinity"), complex(math.inf, 0)) and not fast(Decimal("-Infinity"), complex(math.inf))
    assert fast(Decimal("1e999999999"), Decimal("10e999999998"))           # no huge integer is built
    assert not fast(Decimal("1e999999999"), Decimal("1e999999998"))
    assert not fast(Decimal(1), 1) and not fast(complex(1), 1.0) and not fast(complex(1), True)
    assert not fast(Decimal("1.5"), Decimal("1.0"), tol=1.0)                # tol does not apply
    assert fast(np.array([1 + 2j, 3j]), [1 + 2j, 3j]) and not fast(np.array([1 + 0j]), np.array([1.0]))


def test_tol_takes_any_real_without_overflow():
    assert fast(1.0, 2.0, tol=10**400) and fast(1e308, -1e308, tol=2**1025)
    assert not fast(10**400, 0.0, tol=2**1025)            # exact: 10**400 > 2**1025
    assert fast(10**400, 0.0, tol=math.inf) and not fast(math.inf, 1.0, tol=math.inf)
    assert not fast(5, 6, tol=10**400)                    # two integers: exact
    h = 2.0**1023                                         # h - (-h) is 2**1024, beyond every float
    assert fast(np.array([1.0, -h]), np.array([2.0, h]), tol=2**1024 + 1) and fast([-h], [h], tol=2**1024)
    assert not fast(np.array([-h]), np.array([h]), tol=np.finfo(np.float64).max)
    assert not fast(np.array([1e308]), np.array([-1e308]), tol=2**1024 + 1)  # 2e308 > 2**1024 + 1
    assert fast(np.array([1e308]), np.array([-1e308]), tol=2**1025)
    assert fast(0.1, 0.2, tol=Fraction(1, 10)) is False   # 0.2 - 0.1 exceeds one tenth exactly
    assert fast(np.float32(0.5), 0.75, tol=Fraction(1, 4)) and fast(np.array(0.5), 0.75, tol=np.float16(0.25))
    for bad in (-1, -0.5, math.nan, -math.inf, True, np.bool_(False), 1j, Decimal("0.1"), "0.1", None,
                np.timedelta64(1, "s"), np.array([0.5])):
        with pytest.raises(ValueError, match="tol"):
            payload_diff({"x": 1}, {"x": 1}, ("x",), tol=bad)


def test_payload_diff_never_raises():
    class Raises:
        def __eq__(self, other):
            raise RuntimeError("no comparison")

        __hash__ = object.__hash__

    class Broadcasts:
        def __eq__(self, other):
            return np.array([True, True])

    class OneSided:
        def __eq__(self, other):
            return True

    class BadZone(dt.tzinfo):
        def utcoffset(self, d):
            raise RuntimeError("no offset")

    class BadMapping(dict):
        def __contains__(self, key):
            raise RuntimeError("no lookup")

    loop = []
    loop.append(loop)
    deep = []
    for _ in range(3000):
        deep = [deep]
    values = [Raises(), Broadcasts(), OneSided(), loop, deep, {Raises(): 1}, Decimal("sNaN"),
              dt.datetime(2020, 1, 1, tzinfo=BadZone()), np.array([Raises()], dtype=object), BadMapping(x=1),
              np.ma.masked, np.array([1, "a", None], dtype=object), np.zeros(3, dtype=[("a", "i4")]),
              np.datetime64("NaT"), 10**5000, Fraction(1, 10**5000), float("nan"), [math.inf, -math.inf]]
    for a, b in itertools.product(values, repeat=2):
        payload_diff({"x": a}, {"x": b}, ("x",))
        payload_diff(BadMapping(x=a), {"x": b}, ("x", "x.y"), tol=1.0)
    assert not fast(OneSided(), 1) and not fast(Broadcasts(), Broadcasts()) and not fast(Raises(), Raises())
    assert payload_diff({"x": "<absent>"}, {"x": "<absent>"}, ("x",)) == {}        # a real field value, not absence
    assert payload_diff({"x": 1}, {}, ("x",)) == {"x": [1, events.ABSENT]}


def test_mappings_match_keys_exactly_and_values_by_the_rules():
    assert fast({1: "a"}, {1.0: "a"}) and fast({(1, 2.0): 1}, {(1.0, 2): 1})
    assert not fast({True: "a"}, {1: "a"})                 # a bool key is not a number key
    assert fast({"a": 1.0}, {"a": 1.05}, tol=0.1) and not fast({1.0: "a"}, {1.05: "a"}, tol=0.1)
    assert fast({math.nan: 1, float("nan"): 2}, {float("nan"): 1, float("nan"): 2})
    assert fast({dt.date(2020, 1, 1): 1, dt.datetime(2020, 1, 1): 2}, {dt.date(2020, 1, 1): 1, dt.datetime(2020, 1, 1): 2})
    from collections import OrderedDict
    from types import MappingProxyType
    assert fast(OrderedDict(a=np.array([1.0])), {"a": [1.0]}) and fast(MappingProxyType({"a": 1}), {"a": 1})


def test_masked_and_object_arrays_compare_item_by_item():
    assert fast(np.ma.masked_array([1.0, 2.0], mask=[False, True]), [1.0, None])
    assert not fast(np.ma.masked_array([1.0, 2.0], mask=[False, True]), [1.0, 2.0])
    assert fast(np.ma.masked_array([1.0, 2.0], mask=[False, False]), np.array([1.0, 2.0]))
    rows = np.empty(2, dtype=object)
    rows[0], rows[1] = [1, 2], [3, 4]
    assert fast(rows, np.array([[1, 2], [3, 4]])) and fast(rows, [[1, 2], [3, 4]])
    assert not fast(rows, np.array([[1, 2], [3, 5]]))
    assert not fast(np.empty((0,), dtype=object), np.zeros((0, 3))) and fast(np.zeros((2, 0)), [[], []])
    assert not fast([], np.zeros((0, 3))) and fast([], np.zeros(0)) and not fast([], ())
    class Sub(np.ndarray):
        pass

    assert fast(np.array([[1, 2]]).view(Sub), [[1, 2]])  # a subclass is a plain array


def test_uniform_lists_take_the_fast_path_and_mixed_lists_the_exact_one(monkeypatch):
    big = 2**53
    floats = [0.5 * i for i in range(1000)]
    nested = [floats[i:i + 10] for i in range(0, 1000, 10)]
    results = []
    real_fast_same = events._fast_same
    monkeypatch.setattr(events, "_fast_same", lambda *a: results.append(real_fast_same(*a)) or results[-1])

    def path(a, b, tol=0.0):
        results.clear()
        out = fast(a, b, tol)
        return out, results[0] is not None

    assert path(floats, np.array(floats)) == (True, True)
    assert path(floats, list(floats)) == (True, True)                  # list against list
    assert path(nested, np.array(floats).reshape(100, 10)) == (True, True)
    assert path(list(range(1000)), np.arange(1000)) == (True, True)
    assert path([2**63, 2**64 - 1], np.array([2**63, 2**64 - 1], dtype=np.uint64)) == (True, True)
    assert path([True, False], np.array([1, 0])) == (False, True)      # bools never equal numbers
    assert path(np.array(floats) + 1e-9, floats, 1e-6) == (True, True)
    assert path([1, 0.5], np.array([1.0, 0.5])) == (True, False)       # an int among floats: exact path
    assert path([big + 1, 0.5], np.array([float(big), 0.5])) == (False, False)
    assert path([True, 2.0], np.array([1.0, 2.0])) == (False, False)
    assert path([-1, 2**63], np.array([-1, 2**63], dtype=object)) == (True, False)
    assert path([[1.0, 2.0]], [(1.0, 2.0)]) == (False, False)          # a list row against a tuple row
