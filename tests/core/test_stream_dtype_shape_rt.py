"""Static dtype and shape metadata on Stream (Behavior and EventStream).

Metadata describes one sample value, like a tensor's dtype and shape. It is
known for data, declared with retriever.stream(..., dtype=, shape=), and
propagated through the built-in operators without sampling any stream.
"""

from __future__ import annotations

import pytest

np = pytest.importorskip("numpy")

import retriever  # noqa: E402
from retriever import Behavior, EventStream, stream  # noqa: E402
from retriever.flow.types import TimedBuffer  # noqa: E402

MA = np.ma
T3 = np.array([0.0, 1.0, 2.0])


def meta(s):
    """(dtype name or None, shape)."""
    return (None if s.dtype is None else str(s.dtype), s.shape)


def const(v):
    return Behavior.constant(v)


def f32_vec(n=36):
    return Behavior.sampled(T3, np.zeros((3, n), dtype=np.float32))


class NeverCalled:
    """A sample function that fails the test if it is ever called."""

    calls = 0

    def __call__(self, t):
        NeverCalled.calls += 1
        raise AssertionError("metadata must not sample the stream")


# ---------------------------------------------------------------------------
# Known from data
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "value, expected",
    [
        (True, ("bool", ())),
        (3, ("int64", ())),
        (2.5, ("float64", ())),
        (1j, ("complex128", ())),
        (np.float32(1.0), ("float32", ())),
        (np.zeros((2, 3), dtype=np.float32), ("float32", (2, 3))),
        (MA.array([1, 2], mask=[False, True], dtype=np.int16), ("int16", (2,))),
        ([1, 2], ("int64", (2,))),
        ([[True], [False]], ("bool", (2, 1))),
        ([1.0, None], (None, (2,))),  # .at() returns the list: np.asarray gives object
        ([None, None], (None, (2,))),
    ],
)
def test_constant_metadata_from_value(value, expected):
    assert meta(const(value)) == expected
    assert meta(stream(value)) == expected


@pytest.mark.parametrize(
    "value",
    ["idle", {"a": 1}, None, [[1], [2, 3]], np.array(["a", "b"]), 2**70, object()],
    ids=["str", "dict", "none", "ragged", "str_array", "big_int", "object"],
)
def test_constant_metadata_is_none_for_non_numeric_values(value):
    assert meta(const(value)) == (None, None)


def test_sampled_metadata_is_one_row():
    assert meta(f32_vec()) == ("float32", (36,))
    assert meta(Behavior.sampled(T3, [1, 2, 3])) == ("int64", ())
    assert meta(Behavior.sampled(T3, [1.0, None, 3.0])) == ("float64", ())  # a None row is missing
    assert meta(Behavior.sampled(T3, [1, 2.0, 3])) == (None, ())  # rows keep their own types
    assert meta(Behavior.sampled(T3, [[1.0, None], [2.0, 3.0], [4.0, 5.0]])) == (None, (2,))
    masked = MA.array([1, 2, 3], mask=[False, True, False], dtype=np.int32)
    assert meta(Behavior.sampled(T3, masked)) == ("int32", ())
    assert meta(Behavior.sampled(T3, ["a", "b", "c"])) == (None, None)
    assert meta(stream(np.zeros((3, 2, 2)), times=T3)) == ("float64", (2, 2))


def test_sampled_initial_must_match_or_the_part_is_unknown():
    f32 = np.zeros(3, dtype=np.float32)
    assert meta(Behavior.sampled(T3, f32, initial=0.0)) == ("float32", ())  # 0.0 holds in float32
    assert meta(Behavior.sampled(T3, f32, initial=np.float32(0))) == ("float32", ())
    assert meta(Behavior.sampled(T3, f32, initial=0)) == (None, ())  # .at() would return a Python int
    assert meta(Behavior.sampled(T3, f32, initial=0.1)) == (None, ())  # 0.1 is not a float32 value
    assert meta(Behavior.sampled(T3, np.zeros(3, dtype=np.int64), initial=0.5)) == (None, ())
    assert meta(Behavior.sampled(T3, np.zeros((3, 2)), initial=0.0)) == ("float64", None)
    assert meta(Behavior.sampled(T3, f32, initial="none")) == (None, None)


def test_event_stream_from_data():
    assert meta(stream([(0.0, 1.0), (1.0, 2.0)], kind="events")) == ("float64", ())
    # missing values do not count; differing dtypes make dtype unknown
    assert meta(stream([(0.0, 1.0), (1.0, None)], kind="events")) == ("float64", ())
    assert meta(stream([(0.0, 1.0), (1.0, 2)], kind="events")) == (None, ())
    assert meta(stream([(0.0, [1.0]), (1.0, [1.0, 2.0])], kind="events")) == ("float64", None)
    assert meta(stream([], kind="events")) == (None, None)
    assert meta(stream(np.zeros((3, 2), dtype=np.int8), times=T3, kind="events")) == ("int8", (2,))


def test_event_stream_metadata_flows_into_hold():
    ev = stream([(0.0, 1.0), (1.0, 2.0)], kind="events")
    assert meta(ev.hold()) == ("float64", ())
    assert meta(ev.hold(0.0)) == ("float64", ())
    assert meta(ev.hold("off")) == (None, None)
    assert meta(stream(ev, kind="behavior")) == ("float64", ())


def test_unknown_without_data_or_declaration():
    assert meta(Behavior(lambda t: t)) == (None, None)
    assert meta(Behavior.time()) == (None, None)
    assert meta(TimedBuffer([(0.0, 1.0)])) == (None, None)  # a mutable list
    assert meta(EventStream(lambda: TimedBuffer([(0.0, 1.0)]))) == (None, None)
    assert meta(Behavior.hold(0.0, TimedBuffer([(0.0, 1.0)]))) == (None, None)
    assert meta(TimedBuffer([(0.0, 1.0)]).fold_timed(0, lambda a, t, v: a)) == (None, None)


# ---------------------------------------------------------------------------
# Declared with stream(..., dtype=, shape=)
# ---------------------------------------------------------------------------


def test_declared_metadata_for_a_callable_is_not_checked_at_sample_time():
    b = stream(lambda t: "not an array", dtype="float32", shape=36)
    assert meta(b) == ("float32", (36,))
    assert b.dtype == np.dtype(np.float32)
    assert b.at(0.0) == "not an array"  # values are not converted or checked
    assert meta(Behavior(lambda t: t, dtype=np.int16, shape=[2, 3])) == ("int16", (2, 3))


def test_declared_metadata_on_streams():
    b = Behavior(lambda t: t)
    declared = stream(b, dtype="float64", shape=())
    assert declared is not b and meta(declared) == ("float64", ())
    assert declared.at(2.0) == 2.0 and b.dtype is None

    buf = TimedBuffer([(0.0, 1.0)])
    ev = stream(buf, dtype=float, shape=())
    assert type(ev) is EventStream and meta(ev) == ("float64", ())
    assert list(ev.events()) == [(0.0, 1.0)]
    buf.append((1.0, 2.0))
    assert len(ev.events()) == 2  # a lazy view of the buffer

    held = stream(buf, kind="behavior", dtype="float64")
    assert meta(held) == ("float64", None)


def test_declared_metadata_must_match_known_metadata():
    assert meta(stream(1.0, dtype="float32")) == ("float32", ())  # a Python float that holds in float32
    assert meta(stream(np.zeros(3), dtype="float64", shape=(3,))) == ("float64", (3,))
    with pytest.raises(ValueError, match=r"dtype=int64 does not match the value's dtype float64"):
        stream(1.5, dtype="int64")
    with pytest.raises(ValueError, match="dtype=float32 does not match"):
        stream(1, dtype="float32")  # .at() returns the Python int 1
    with pytest.raises(ValueError, match="dtype=float32 does not match"):
        stream(0.1, dtype="float32")  # 0.1 is not a float32 value
    with pytest.raises(ValueError, match=r"shape=\(4,\) does not match the value's shape \(3,\)"):
        stream(np.zeros(3), shape=4)
    with pytest.raises(ValueError, match="dtype=float64 does not match"):
        stream(np.zeros(3, dtype=np.float32), dtype="float64")
    with pytest.raises(ValueError, match="does not match"):
        stream(f32_vec(), shape=(3,))
    with pytest.raises(TypeError, match="not a numpy dtype"):
        stream(lambda t: t, dtype="not-a-dtype")
    with pytest.raises(ValueError, match=">= 0"):
        stream(lambda t: t, shape=(-1,))
    with pytest.raises(TypeError, match="not bool"):
        stream(lambda t: t, shape=True)


# ---------------------------------------------------------------------------
# Pointwise operators
# ---------------------------------------------------------------------------


def test_arithmetic_follows_numpy_result_type():
    x = f32_vec()
    assert meta(x + x) == ("float32", (36,))
    assert meta(x * 2.0) == ("float32", (36,))  # a Python scalar is weak in numpy
    assert meta(2 - x) == ("float32", (36,))
    assert meta(x + np.float64(1.0) * np.ones(36)) == ("float64", (36,))
    assert meta(-x) == ("float32", (36,)) and meta(abs(x)) == ("float32", (36,))
    assert meta(abs(const(np.zeros(2, dtype=np.complex64)))) == ("float32", (2,))
    assert meta(x.maximum(0.0)) == ("float32", (36,))
    assert meta(x.clip(0.0, 1.0)) == ("float32", (36,))


def test_python_scalar_constants_use_python_semantics():
    assert meta(const(1) + const(2)) == ("int64", ())
    assert meta(const(1) / const(2)) == ("float64", ())
    assert meta(const(1) / const(0)) == ("float64", ())  # no error while probing
    assert meta(const(True) + const(True)) == ("int64", ())  # True + True == 2


# ---------------------------------------------------------------------------
# Scalars are weak (regression cases: metadata that disagreed with samples)
# ---------------------------------------------------------------------------

LEGACY = np.lib.NumpyVersion(np.__version__) < "2.0.0"


def scalar(dtype, values=(1, 2, 3)):
    return Behavior.sampled(T3, np.array(values, dtype=dtype))


def vec(dtype, n=3):
    return Behavior.sampled(T3, np.ones((3, n), dtype=dtype))


def test_scalar_arithmetic_is_python_arithmetic():
    i8 = scalar(np.int8, (100, 120, -100))
    s = i8 + i8
    assert meta(s) == ("int64", ()) and s.at(0.0) == 200 and type(s.at(0.0)) is int
    assert meta(i8 + 1) == ("int64", ())
    assert meta(i8 / 2) == ("float64", ())
    assert meta(i8 + const(np.int32(1))) == ("int64", ())  # a numpy scalar acts as a Python int
    u8 = scalar(np.uint8)
    assert meta(-u8) == ("int64", ()) and (-u8).at(0.0) == -1
    b = scalar(bool, (True, False, True))
    assert meta(b + b) == ("int64", ()) and (b + b).at(0.0) == 2
    f32 = scalar(np.float32)
    assert meta(f32 * 2.0) == ("float64", ())  # a Python float product
    assert meta(f32) == ("float32", ()) and type(f32.at(0.0)) is float  # samples stay Python numbers


def test_scalar_with_array_follows_the_array():
    i8 = scalar(np.int8)
    assert meta(i8 + vec(np.int8)) == ("int8", (3,))
    assert (i8 + vec(np.int8)).at(0.0).dtype == np.int8
    # numpy < 2 casts a Python scalar by value: 1e300 * float32 is float64.
    f64 = scalar(np.float64)
    assert meta(f64 * vec(np.float32)) == ((None if LEGACY else "float32"), (3,))
    assert (f64 * vec(np.float32)).at(0.0).dtype == np.float32
    big = Behavior.sampled(T3, np.array([1e300, 1.0, 1.0]))
    assert (big * vec(np.float32)).at(0.0).dtype == (np.float64 if LEGACY else np.float32)
    assert meta(scalar(np.int64) + vec(np.int8)) == ((None if LEGACY else "int8"), (3,))
    assert meta(scalar(np.float32) + vec(np.float16)) == ((None if LEGACY else "float16"), (3,))
    # a constant's value is known, so numpy's rule is exact for it
    assert meta(const(np.float64(2.0)) * vec(np.float32)) == ("float32", (3,))
    assert meta(const(np.array(2.0)) * vec(np.float32)) == ("float32", (3,))
    assert meta(vec(np.int8) + 1000) == ((None if not LEGACY else "int16"), (3,))
    # a bool scalar never widens; a higher kind does
    assert meta(scalar(bool, (True, False, True)) * vec(np.float16)) == ("float16", (3,))
    assert meta(scalar(np.float32) * vec(np.int8)) == ("float64", (3,))


def test_default_casts_and_broadcasts_the_fill():
    late = Behavior.sampled(T3, np.ones((3, 3), dtype=np.float32))
    d = late.default(0)
    assert meta(d) == ("float32", (3,))
    before = d.at(-1.0)
    assert isinstance(before, np.ndarray) and before.dtype == np.float32 and before.shape == (3,)
    assert np.array_equal(before, np.zeros(3))
    f64 = scalar(np.float64, (1.5, 2.5, 3.5))
    assert meta(f64.default(0)) == ("float64", ())
    assert f64.default(0).at(-1.0) == 0.0 and type(f64.default(0).at(-1.0)) is float
    assert meta(scalar(np.int64).default(0.5)) == (None, ())  # 0.5 is not an int: no cast
    assert scalar(np.int64).default(0.5).at(-1.0) == 0.5
    assert meta(scalar(np.int8).default(1000)) == (None, ())  # 1000 does not hold in int8
    assert meta(late.default(np.zeros(3))) == ("float64", (3,))  # an array fill promotes
    assert late.default(np.zeros(3)).at(0.0).dtype == np.float64
    assert meta(late.default(np.zeros(4))) == (None, None)  # does not broadcast


def test_stack_casts_to_the_common_dtype():
    f32 = scalar(np.float32)
    s = Behavior.stack([f32, f32])
    assert meta(s) == ("float32", (2,)) and s.at(0.0).dtype == np.float32
    i8 = scalar(np.int8)
    assert Behavior.stack([i8, i8]).at(0.0).dtype == np.int8
    mixed = Behavior.stack([scalar(np.float64), scalar(np.int64)])
    assert meta(mixed) == ("float64", (2,)) and mixed.at(0.0).dtype == np.float64
    masked = Behavior.stack([vec(np.float32), vec(np.float32)], shape=3)
    assert masked.at(-1.0).dtype == np.float32 and masked.at(-1.0).mask.all()


def test_initial_values_keep_the_dtype_only_when_they_agree():
    f32 = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    assert meta(Behavior.sampled(T3, f32, initial=0)) == (None, ())
    assert meta(stream(f32, times=T3, kind="events").hold(0)) == (None, ())
    assert meta(stream(f32, times=T3, kind="events").hold(0.0)) == ("float32", ())
    x = scalar(np.float32)
    assert meta(x.prev(initial=0)) == (None, ())
    assert meta(x.prev(initial=0.0)) == ("float32", ())
    assert meta(x.last_when(x > 1, initial=-1)) == (None, ())
    assert meta(vec(np.float32).prev(initial=0.0)) == ("float32", None)


# ---------------------------------------------------------------------------
# Property: metadata agrees with every sampled value
# ---------------------------------------------------------------------------

DTYPES = [bool, np.int8, np.uint8, np.int64, np.float16, np.float32, np.float64]
DATA = {
    "b": [True, False, True],
    "i": [100, -100, 120],
    "u": [1, 2, 200],
    "f": [1.5, np.nan, -2.25],
}
TIMES = (-1.0, 0.0, 1.0, 2.0)  # -1.0 is before the first sample: missing


def _data(dtype, rows):
    base = DATA[np.dtype(dtype).kind]
    if rows is None:
        return np.array(base, dtype=dtype)
    return np.array([[v] * rows for v in base], dtype=dtype)


def _operands():
    """Scalar and array streams of every dtype, plus constants."""
    ops = {}
    for d in DTYPES:
        name = np.dtype(d).name
        ops[f"{name}_scalar"] = Behavior.sampled(T3, _data(d, None))
        ops[f"{name}_array"] = Behavior.sampled(T3, _data(d, 4))
    # missing samples after the start: a wholly masked row, and None rows
    rows = np.ma.array(np.ones((3, 4), dtype=np.float32), mask=[[1] * 4, [0, 1, 0, 0], [0] * 4])
    ops["float32_masked_array"] = Behavior.sampled(T3, rows)
    ops["float64_none_scalar"] = Behavior.sampled(T3, [None, 2.5, None])
    ops["float64_none_array"] = Behavior.sampled(T3, [np.ones(4), None, np.ones(4)])
    ops["bool_none_array"] = Behavior.sampled(T3, [None, np.ones(4, bool), np.zeros(4, bool)])
    for v in (True, 3, -2, 1000, 2.5, 1e300, 1j):
        ops[f"py_{v!r}"] = v
    ops["np_float32"] = np.float32(0.5)
    ops["np_int8"] = np.int8(-3)
    return ops


OPERANDS = _operands()


def value_agrees(value, dtype, shape):
    """The metadata rule, as a test sees it (None passes)."""
    if value is None:
        return True
    if shape is not None and np.shape(value) != shape:
        return False
    if dtype is None:
        return True
    if type(value) in (bool, int, float, complex):
        # A scalar sample is a Python number of the dtype's kind that holds a
        # value of the dtype; numpy would read it as the default dtype.
        kind = {bool: "b", int: "iu", float: "f", complex: "c"}[type(value)]
        if dtype.kind not in kind:
            return False
        with np.errstate(all="ignore"):
            try:
                back = np.asarray(value, dtype=dtype).item()
            except OverflowError:
                return False
        return back == value or (value != value and back != back)
    return np.asarray(value).dtype == dtype


def check_all(results):
    """Sample every result at TIMES; return the failures and how many values had metadata."""
    failures, checked = [], 0
    for name, r in results:
        if r.dtype is None and r.shape is None:
            continue
        for t in TIMES:
            try:
                with np.errstate(all="ignore"):
                    v = r.at(t)
            except (TypeError, ValueError, ZeroDivisionError, OverflowError):
                continue  # the operation raises: no value to describe
            checked += 1
            if not value_agrees(v, r.dtype, r.shape):
                failures.append(f"{name} at {t}: meta {r.dtype} {r.shape}, got {v!r}")
    return failures, checked


def _pairs():
    names = list(OPERANDS)
    for a in names:
        for b in names:
            if isinstance(OPERANDS[a], Behavior) or isinstance(OPERANDS[b], Behavior):
                yield a, b


BINARY = {
    "add": lambda a, b: a + b,
    "sub": lambda a, b: a - b,
    "mul": lambda a, b: a * b,
    "truediv": lambda a, b: a / b,
    "lt": lambda a, b: a < b,
    "eq": lambda a, b: a.eq(b) if isinstance(a, Behavior) else b.eq(a),
    "and": lambda a, b: a & b,
    "or": lambda a, b: a | b,
    "maximum": lambda a, b: a.maximum(b) if isinstance(a, Behavior) else None,
    "clip": lambda a, b: a.clip(b, None) if isinstance(a, Behavior) else None,
    "default": lambda a, b: a.default(b) if isinstance(a, Behavior) else None,
    "stack": lambda a, b: Behavior.stack([a, b]),
}


@pytest.mark.parametrize("op", sorted(BINARY))
def test_property_binary_metadata_agrees_with_samples(op):
    fn = BINARY[op]
    results = []
    for a, b in _pairs():
        try:
            with np.errstate(all="ignore"):
                r = fn(OPERANDS[a], OPERANDS[b])
        except (TypeError, ValueError, OverflowError):
            continue
        if r is not None:
            results.append((f"{a} {op} {b}", r))
    failures, checked = check_all(results)
    assert not failures, "\n".join(failures[:20])
    assert checked > 50


UNARY = {
    "neg": lambda a: -a,
    "abs": lambda a: abs(a),
    "invert": lambda a: ~a,
    "is_set": lambda a: a.is_set(),
    "getitem_0": lambda a: a[0],
    "getitem_slice": lambda a: a[1:],
    "getitem_none": lambda a: a[None],
    "getitem_list": lambda a: a[[0, 2]],
    "prev": lambda a: a.prev(),
    "running_max": lambda a: a.running_max(),
    "running_min": lambda a: a.running_min(),
    "latch": lambda a: a.latch(),
    "held_time": lambda a: a.held_time(),
    "held_for": lambda a: a.held_for(0.5),
    "accumulated_when": lambda a: a.accumulated_when(),
    "captured_at": lambda a: a.captured_at(1.0),
    "frozen_after": lambda a: a.frozen_after(1.0),
    "between": lambda a: a.between(0, 1),
    "single": lambda a: a[0:1].single(),
    "stack_one": lambda a: Behavior.stack([a]),
    "stack_dict": lambda a: Behavior.stack({"x": a, "y": a}),
    "events_add": lambda a: (stream(np.array([1.5, 2.5, 3.5]), times=T3, kind="events") + a).hold(),
}
for _k in ("sum", "max", "min", "mean", "norm", "all", "any"):
    UNARY[_k] = (lambda k: lambda a: getattr(a, k)())(_k)
    UNARY[_k + "_axis_none"] = (lambda k: lambda a: getattr(a, k)(axis=None))(_k)


@pytest.mark.parametrize("op", sorted(UNARY))
def test_property_unary_metadata_agrees_with_samples(op):
    fn = UNARY[op]
    results = []
    for name, x in OPERANDS.items():
        if not isinstance(x, Behavior):
            continue
        try:
            with np.errstate(all="ignore"):
                results.append((f"{op}({name})", fn(x)))
        except (TypeError, ValueError):
            continue
    failures, checked = check_all(results)
    assert not failures, "\n".join(failures[:20])
    assert checked > 10


INITIALS = [0, 0.0, -1, 1000, True, 0.1, np.float32(0), np.zeros(4), np.zeros(4, np.float32), [0.0] * 4, "off"]


def test_property_initial_metadata_agrees_with_samples():
    results = []
    for d in DTYPES:
        for rows in (None, 4):
            data = _data(d, rows)
            src = Behavior.sampled(T3, data)
            for init in INITIALS:
                tag = f"{np.dtype(d).name}{'' if rows is None else '_array'} initial={init!r}"
                results.append((f"sampled {tag}", Behavior.sampled(T3, data, initial=init)))
                results.append((f"hold {tag}", stream(data, times=T3, kind="events").hold(init)))
                results.append((f"prev {tag}", src.prev(initial=init)))
                results.append((f"last_when {tag}", src.last_when(src.is_set().all(), initial=init)))
    failures, checked = check_all(results)
    assert not failures, "\n".join(failures[:20])
    assert checked > 100


def test_comparisons_and_logic_give_bool():
    x = f32_vec()
    assert meta(x > 0) == ("bool", (36,))
    assert meta(x.eq(1.0)) == ("bool", (36,))
    assert meta((x > 0) & (x < 1)) == ("bool", (36,))
    assert meta(~(x > 0)) == ("bool", (36,))
    assert meta(x.between(0.0, 1.0)) == ("bool", (36,))
    # a wholly missing vector gives the scalar False / True, so the shape varies
    assert meta(x.is_set()) == ("bool", None) and meta(x.is_missing()) == ("bool", None)
    assert x.is_set().at(-1.0) is False
    s = Behavior.sampled(T3, np.zeros(3, dtype=np.float32))
    assert meta(s.is_set()) == ("bool", ())
    # missing | True is the scalar True, so & and | need operands of one shape
    assert meta((x > 0) | True) == ("bool", None)
    assert ((x > 0) | True).at(-1.0) is True
    assert meta(x.between(0.0, np.zeros(36))) == ("bool", (36,))
    lazy = Behavior(lambda t: t)
    # & | ~ always make bool values; a comparison of unknown values may not
    assert meta(lazy & True) == ("bool", None)
    assert meta(lazy > 1) == (None, None)
    assert meta(const("a") == const("a")) == (None, None)


def test_shapes_broadcast():
    a, b = const(np.zeros((3, 1))), const(np.zeros(4))
    assert meta(a + b) == ("float64", (3, 4))
    assert meta(a > b) == ("bool", (3, 4))
    assert meta(const(np.zeros(3)) + const(np.zeros(4))) == ("float64", None)  # does not broadcast
    assert meta(f32_vec() + Behavior(lambda t: t)) == (None, None)


def test_default_and_single():
    x = f32_vec()
    assert meta(x.default(0.0)) == ("float32", (36,))
    assert meta(const(1.0).default(np.zeros(3))) == (None, None)  # a scalar value or an array fill
    assert meta(const(np.zeros((1, 3))).single()) == ("float64", (3,))
    assert meta(const(1.0).single()) == ("float64", None)


def test_event_stream_operators_propagate():
    ev = stream([(0.0, 1.0), (1.0, 2.0)], kind="events")
    assert meta(ev + 1.0) == ("float64", ())
    assert meta(ev + const(np.zeros(36))) == ("float64", (36,))
    # a float64 scalar event value is weak against a float32 array (numpy < 2: by value)
    assert meta(ev + f32_vec()) == ((None if LEGACY else "float32"), (36,))
    assert meta(ev > 0.5) == ("bool", ())
    assert meta(-ev) == ("float64", ()) and meta(~(ev > 0.5)) == ("bool", ())
    assert meta(TimedBuffer([(0.0, 1.0)]) + const(1.0)) == (None, None)


# ---------------------------------------------------------------------------
# Indexing and reductions
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "key, shape",
    [
        (0, (3,)),
        (slice(1, 3), (2, 3)),
        ((slice(None), 0), (4,)),
        ((Ellipsis, 1), (4,)),
        ((slice(None), slice(0, 2)), (4, 2)),
        (None, (1, 4, 3)),
        ([0, 2], (2, 3)),
        (np.array([True, False, True, True]), (3, 3)),  # a static mask is exact
    ],
    ids=["int", "slice", "tuple", "ellipsis", "tuple_slices", "newaxis", "int_list", "static_mask"],
)
def test_static_index_shape(key, shape):
    assert meta(const(np.zeros((4, 3), dtype=np.float32))[key]) == ("float32", shape)


def test_index_shape_unknown_cases():
    v = const(np.zeros((3, 2)))
    assert meta(v[v[:, 0] > 0]) == ("float64", None)  # a mask that changes over time
    assert meta(v[MA.array([True, False, True], mask=[False, True, False])]) == ("float64", None)
    assert meta(v[const(np.array([0, 2]))]) == ("float64", (2, 2))  # integer key of known shape
    assert meta(v[const(1)]) == ("float64", (2,))
    assert meta(const(1.0)[0]) == (None, None)  # a scalar cannot be indexed
    assert meta(v[5]) == (None, None)  # out of range
    assert meta(Behavior(lambda t: t)[0]) == (None, None)


@pytest.mark.parametrize(
    "method, expected",
    [
        ("sum", ("float32", ())),
        ("max", ("float32", ())),
        ("min", ("float32", ())),
        ("mean", ("float32", ())),
        ("norm", ("float32", ())),
        ("all", ("bool", ())),
        ("any", ("bool", ())),
    ],
)
def test_reductions_default_axis(method, expected):
    assert meta(getattr(f32_vec(), method)()) == expected


def test_reductions_with_axis():
    v = const(np.zeros((4, 3), dtype=np.int32))
    assert meta(v.sum()) == ("int64", (3,))  # numpy sums small ints as int64
    assert meta(v.sum(axis=1)) == ("int64", (4,))
    assert meta(v.max(axis=-1)) == ("int32", (4,))
    assert meta(v.mean(axis=None)) == ("float64", ())
    assert meta(v.norm(axis=0)) == ("float64", (3,))
    assert meta(v.all(axis=1)) == ("bool", (4,))
    assert meta(v.sum(axis=2)) == ("int64", None)  # no such axis
    assert meta(const(np.zeros(3, dtype=bool)).sum()) == ("int64", ())
    assert meta(const(np.zeros(0, dtype=np.int32)).max()) == ("float64", ())  # empty: NaN
    assert meta(const(2.0).sum()) == ("float64", ())  # a scalar is one item
    assert meta(Behavior(lambda t: t).any()) == ("bool", None)
    assert meta(Behavior(lambda t: t).sum()) == (None, None)


def test_stack():
    assert meta(Behavior.stack([const(1.0), const(2)])) == ("float64", (2,))
    v = const(np.zeros(2, dtype=np.float32))
    assert meta(Behavior.stack([v, v, v])) == ("float32", (3, 2))
    assert meta(Behavior.stack({"a": v, "b": v})) == ("float32", (2, 2))
    assert meta(Behavior.stack([v, const(np.zeros(3))])) == ("float64", None)  # shapes differ
    assert meta(Behavior.stack([Behavior(lambda t: t)], shape=(2,))) == (None, (1, 2))
    assert meta(Behavior.stack([v, Behavior(lambda t: t)], shape=2)) == (None, (2, 2))
    assert meta(Behavior.stack([v], shape=3)) == ("float32", None)  # would raise at sample time
    assert meta(Behavior.stack([])) == ("float64", (0,))


# ---------------------------------------------------------------------------
# apply, map and memory
# ---------------------------------------------------------------------------


def test_apply_and_map_are_unknown_unless_declared():
    x = f32_vec()
    assert meta(x.apply(np.sum)) == (None, None)
    assert meta(x.apply(np.sum, dtype="float32", shape=())) == ("float32", ())
    assert meta(x.map(abs)) == (None, None)
    assert meta(x.map(abs, dtype=np.float32, shape=36)) == ("float32", (36,))
    assert meta(Behavior.lift2(max, x, x)) == (None, None)


def test_memory_methods():
    g = Behavior.sampled(T3, np.array([True, False, True]))
    x = f32_vec()
    assert meta(g.held_for(1.0)) == ("bool", ())
    assert meta(g.held_time()) == ("float64", ())
    assert meta(g.accumulated_when()) == ("float64", ())
    assert meta(g.accumulated_when(reset=~g)) == ("float64", ())
    assert meta(g.latch()) == ("bool", ())
    assert meta(g.latch(reset=~g)) == ("bool", ())
    assert meta(g.rising()) == ("bool", ())
    assert meta(x.prev()) == ("float32", (36,))
    assert meta(x.frozen_after(1.0)) == ("float32", (36,))
    assert meta(x.captured_at(1.0)) == ("float32", (36,))
    assert meta(x.last_when(g)) == ("float32", (36,))
    assert meta(x.running_max()) == ("float32", (36,))
    assert meta(x.on([0.0, 5.0])) == ("float32", (36,))
    assert meta(x.prev(initial=0.0)) == ("float32", None)  # a scalar initial for a vector
    assert meta(x.prev(initial="none")) == (None, None)
    assert meta(x.scan(0.0, lambda a, t, dt, v: a)) == (None, None)
    gates = Behavior.sampled(T3, np.zeros((3, 4), dtype=bool))
    assert meta(gates.held_time()) == ("float64", (4,))
    assert meta(gates.latch()) == ("bool", (4,))


def test_metadata_never_samples_the_stream():
    NeverCalled.calls = 0
    lazy = stream(NeverCalled(), dtype="float32", shape=(4, 3)).on(T3)
    e = (lazy[:, 0] * 2.0 + 1).sum() > 0
    assert meta(e) == ("bool", ())
    assert meta(lazy.prev()) == ("float32", (4, 3))
    assert meta(Behavior.stack([lazy, lazy]).mean(axis=1)) == ("float32", (2, 3))
    assert NeverCalled.calls == 0


# ---------------------------------------------------------------------------
# repr and expression nodes
# ---------------------------------------------------------------------------


def test_repr_and_expr_carry_metadata():
    x = f32_vec()
    assert repr(x).startswith("Behavior(sample=")
    assert repr(x).endswith(", dtype=float32, shape=(36,))")
    assert "dtype" not in repr(Behavior(lambda t: t))
    ev = stream([(0.0, 1.0)], kind="events")
    assert repr(ev).startswith("EventStream(events=") and repr(ev).endswith("dtype=float64, shape=())")
    assert repr(TimedBuffer([(0.0, 1.0)])) == "[(0.0, 1.0)]"

    s = x.sum()
    assert s.expr.op == "sum" and s.expr.dtype == np.dtype(np.float32) and s.expr.shape == ()
    assert s.expr.operands[0].expr.shape == (36,)
    assert (Behavior(lambda t: t) + 1).expr.dtype is None
    declared = stream(x, shape=(36,), dtype="float32")
    assert declared.expr.dtype == np.dtype(np.float32)
    assert retriever.stream(lambda t: t, dtype="int8").expr is None


# ---------------------------------------------------------------------------
# Regressions: lists of mixed element types, int64 limit in running extremes,
# indexing a scalar
# ---------------------------------------------------------------------------


def _assert_agrees(s, times=(-1.0, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0)):
    for t in times:
        v = s.at(t)
        assert value_agrees(v, s.dtype, s.shape), (t, v, s.dtype, s.shape)


@pytest.mark.parametrize(
    "build, expected",
    [
        (lambda: const((1, 2.5))[0], (None, ())),
        (lambda: const([True, 2])[0], (None, ())),
        (lambda: const([[1, 2.0], [3, 4]])[-1], (None, (2,))),
        (lambda: const([[1, 2.0], [3, 4]])[1:], (None, (1, 2))),
        (lambda: stream([1, 2.0, 3])[0], (None, ())),
        (lambda: stream([1, 2.0, 3]), (None, (3,))),
        (
            lambda: stream([(0.0, [1, 2.0]), (1.0, [3, 4.0])], kind="events").hold()[0],
            (None, ()),
        ),
        (lambda: const([1, 2.0, 3]).on(T3)[0], (None, ())),
        (lambda: const([1, 2.0, 3]).on(T3).prev()[0], (None, ())),
        (lambda: const([1, 2.0, 3]).on(T3).frozen_after(1.0)[0], (None, ())),
        (lambda: const([np.float32(1), 2.0])[0], (None, ())),
    ],
    ids=[
        "tuple_int_float",
        "bool_int",
        "nested_row",
        "nested_slice",
        "stream_list",
        "stream_list_whole",
        "event_hold",
        "on",
        "prev",
        "frozen_after",
        "numpy_and_python",
    ],
)
def test_mixed_element_lists_have_no_dtype(build, expected):
    # An int or slice key returns list elements as they are, so a list whose
    # elements have more than one type cannot keep np.asarray's dtype.
    s = build()
    assert meta(s) == expected
    _assert_agrees(s)


def test_uniform_lists_keep_the_dtype_after_indexing():
    assert meta(const([1, 2, 3])[0]) == ("int64", ())
    assert meta(const([[1.0, 2.0], [3.0, 4.0]])[-1]) == ("float64", (2,))
    assert meta(const([np.float32(1), np.float32(2)])[0]) == ("float32", ())
    assert meta(const([])) == ("float64", (0,))
    for s in (
        const([1, 2, 3])[0],
        const([[1.0, 2.0], [3.0, 4.0]])[-1],
        const([np.float32(1), np.float32(2)])[0],
    ):
        _assert_agrees(s)


def test_running_extremes_keep_python_ints_outside_int64():
    # A uint64 sample above the int64 range is a Python int; numpy would
    # compare it as uint64, and np.minimum(uint64, int64) is float64.
    u = Behavior.sampled(T3, np.array([2**64 - 1, 2**63, 366], "uint64"))
    lo, hi = u.running_min(), u.running_max()
    assert meta(lo) == meta(hi) == ("uint64", ())
    assert lo.at(2.0) == 366 and type(lo.at(2.0)) is int
    assert hi.at(2.0) == 2**64 - 1 and type(hi.at(2.0)) is int
    _assert_agrees(lo)
    _assert_agrees(hi)
    # abs(-2**63) is the Python int 2**63, outside the int64 metadata of abs:
    # sampling raises (also through the running extreme) instead of returning it.
    big = abs(Behavior.sampled(T3, np.array([-(2**63), -(2**63), 366])))
    assert meta(big.running_min()) == ("int64", ())
    with pytest.raises(OverflowError, match="'abs'"):
        big.running_min().at(2.0)
    neg = (-Behavior.sampled(T3, np.array([-1, -(2**63), -1]))).running_max()
    assert neg.at(0.0) == 1 and type(neg.at(0.0)) is int
    with pytest.raises(OverflowError, match="'neg'"):
        neg.at(1.0)
    # In range: unchanged.
    ok = abs(Behavior.sampled(T3, np.array([-(2**63) + 1, -5, 366]))).running_min()
    assert [ok.at(t) for t in T3] == [2**63 - 1, 5, 5]
    _assert_agrees(ok)


def test_indexing_a_scalar_that_adds_axes_has_unknown_shape():
    # A scalar sample is a Python number (not indexable) or a numpy scalar.
    assert meta(const(1e300)[None]) == ("float64", None)
    i8 = Behavior.sampled(T3, np.array([1, 2, 3], dtype=np.int8))
    assert meta((-1 * i8)[None]) == ("int64", None)
    h = const(np.float16(1.5))[None]
    assert meta(h) == ("float16", None)
    assert h.at(0.0).dtype == np.float16 and h.at(0.0).shape == (1,)
    assert meta(const(np.float16(1.5))[..., 0]) == (None, None)
    assert meta(const(2.0)[...]) == ("float64", ())


# ---------------------------------------------------------------------------
# Regressions: Python ints in maximum / minimum / clip, numpy scalar samples
# in running extremes, norm of a complex scalar, latch with a smaller reset,
# running extremes over scalar and array samples
# ---------------------------------------------------------------------------


def test_maximum_minimum_clip_compare_python_ints():
    # A uint64 sample above the int64 range is a Python int; numpy would turn
    # it into uint64, and np.minimum(int64, uint64) is float64.
    u16 = Behavior.sampled(T3, np.array([5, 6, 7], "uint16"))
    big = Behavior.sampled(T3, np.array([9, 9, 2**64 - 1], "uint64"))
    lo = u16.minimum(big)
    assert meta(lo) == ("int64", ())
    assert [lo.at(t) for t in T3] == [5, 6, 7]
    assert all(type(lo.at(t)) is int for t in T3)
    _assert_agrees(lo)
    hi = u16.maximum(big)
    assert meta(hi) == ("int64", ())
    assert hi.at(1.0) == 9 and type(hi.at(1.0)) is int
    _assert_agrees(hi, times=(-1.0, 0.0, 1.0))
    with pytest.raises(OverflowError, match="'maximum'"):
        hi.at(2.0)  # 2**64 - 1 does not fit the int64 metadata
    c = Behavior.sampled(T3, np.array([0, 5, 0], "int8")).clip(None, big)
    assert meta(c) == ("int64", ())
    assert c.at(2.0) == 0 and type(c.at(2.0)) is int
    _assert_agrees(c)
    flags = Behavior.sampled(T3, np.array([True, False, True]))
    m = flags.maximum(Behavior.sampled(T3, np.array([0, 0, 3], "int8")))
    assert meta(m) == ("int64", ())
    assert m.at(0.0) == 1 and type(m.at(0.0)) is int
    _assert_agrees(m)
    both = flags.maximum(flags)
    assert meta(both) == ("bool", ())
    assert both.at(1.0) is False
    _assert_agrees(both)


def test_running_extremes_of_numpy_scalar_samples():
    ev = stream(
        [(0.0, np.uint64(1)), (1.0, np.uint64(1)), (2.0, np.uint64(252))], kind="events"
    ).hold()
    for s in (ev.running_min(), ev.running_max()):
        assert meta(s) == ("uint64", ())
        assert all(type(s.at(t)) is int for t in T3)
        _assert_agrees(s)
    assert ev.running_min().at(2.0) == 1 and ev.running_max().at(2.0) == 252
    f = stream([(0.0, np.float32(0.5)), (1.0, np.float32(0.25))], kind="events").hold()
    assert meta(f.running_min()) == ("float32", ())
    assert f.running_min().at(1.0) == 0.25
    _assert_agrees(f.running_min())


def test_norm_of_a_complex_scalar_is_float64():
    # A scalar sample is a Python complex, so abs() runs in float64.
    z = Behavior.sampled(T3, np.array([1.5 + 1j, 0.1 - 0.5j, 2j], "complex64"))
    for s in (z.norm(), z.sum(axis=1).norm(axis=-1), z.norm().on([0.0, 1.0])):
        assert meta(s) == ("float64", ())
        _assert_agrees(s)
    assert z.norm().at(0.0) == abs(complex(np.complex64(1.5 + 1j)))
    za = Behavior.sampled(T3, np.ones((3, 2), "complex64"))
    assert meta(za.norm()) == ("float32", ())
    assert meta(za.norm(axis=0)) == ("float32", ())
    _assert_agrees(za.norm())
    assert meta(Behavior.sampled(T3, np.ones(3, "complex128")).norm()) == ("float64", ())
    unknown = stream(lambda t: 1j, dtype="complex64")
    assert meta(unknown.norm()) == (None, None)  # a scalar or an array sample
    assert meta(stream(lambda t: 1j, dtype="complex128").norm()) == ("float64", None)


def test_latch_with_a_smaller_reset_has_the_full_shape():
    g = (
        np.array([3, 3], "uint64") < Behavior.sampled(T3, np.array([1, 3, 0], "uint32"))
    ).captured_at(1.0)
    s = g.latch(Behavior.constant(np.array([False])))
    assert meta(s) == ("bool", (2,))
    for t in (0.0, 0.5, 1.0, 2.0):
        assert s.at(t).shape == (2,)
    _assert_agrees(s, times=(0.0, 0.5, 1.0, 2.0, 3.0))
    gate = Behavior.sampled(T3, np.array([[True, False], [False, False], [True, True]]))
    reset = Behavior.sampled(T3, np.array([[True], [False], [False]]))
    acc = gate.accumulated_when(reset)
    assert meta(acc) == ("float64", (2,))
    _assert_agrees(acc, times=(0.0, 1.0, 2.0, 3.0))


@pytest.mark.parametrize("first", [np.float32(-3.4028234663852886e38), np.float32(-3.0)])
def test_running_extremes_over_scalar_and_array_samples(first):
    # A scalar acc (a Python float holding a float32 value) with a float32
    # array stays float32 on every numpy version.
    ev = stream([(0.0, first), (1.0, np.array([1.5, 1.5], "f4"))], kind="events")
    assert meta(ev) == ("float32", None)
    for s in (ev.hold().running_max(), ev.hold().running_min()):
        assert meta(s) == ("float32", None)
        _assert_agrees(s, times=(0.0, 1.0, 2.0))
        assert s.at(1.0).dtype == np.float32
    rev = stream([(0.0, np.array([1.5, 1.5], "f4")), (1.0, first)], kind="events").hold()
    _assert_agrees(rev.running_max(), times=(0.0, 1.0, 2.0))
    assert rev.running_max().at(1.0).dtype == np.float32


def test_max_min_mean_with_unknown_shape_allow_an_empty_sample():
    # The initial's shape (1, 0) differs from the sample shape (0,), so the
    # shape is unknown; min of an empty sample is NaN, which is not uint64.
    u = Behavior.sampled(
        [0.25, 1.25, 1.75], np.zeros((3, 0), "uint64"), initial=np.zeros((1, 0), "uint64")
    )
    assert meta(u) == ("uint64", None)
    for s in (u.min(axis=0), u.max()):
        assert s.dtype is None
        _assert_agrees(s, times=(0.0, 0.25, 1.0, 2.0))
    assert u.mean(axis=0).dtype == np.float64  # mean of ints is float64 anyway
    _assert_agrees(u.mean(axis=0), times=(0.0, 0.25, 1.0, 2.0))
    assert np.isnan(u.min(axis=0).at(0.25))
    f = Behavior.sampled(
        [0.25, 1.25, 1.75], np.zeros((3, 0), "float32"), initial=np.zeros((1, 0), "float32")
    )
    assert meta(f.max(axis=None)) == ("float32", None)  # a Python float NaN agrees with float32
    assert f.max(axis=0).dtype is None  # may be a float64 array of NaN
    _assert_agrees(f.max(axis=None), times=(0.0, 0.25, 1.0))
    _assert_agrees(f.max(axis=0), times=(0.0, 0.25, 1.0))
    d = Behavior.sampled(
        [0.25, 1.25, 1.75], np.zeros((3, 0), "float64"), initial=np.zeros((1, 0), "float64")
    )
    assert d.max(axis=0).dtype == np.float64
    assert meta(Behavior.sampled(T3, np.zeros((3, 2), "uint64")).min(axis=0)) == ("uint64", ())


@pytest.mark.parametrize("dt", ["float32", "float64", "complex64"])
def test_int_beyond_uint64_with_a_float_array_takes_its_dtype(dt):
    # The Python int 2**64 - 1 has no int64 metadata, so True - (2**64 - 1)
    # has unknown metadata and returns a Python int below -2**63. With a
    # float array it is a weak scalar, not an object array.
    flag = Behavior.sampled(T3, np.array([True, False, True]))
    big = flag - (2**64 - 1)
    assert meta(big) == (None, None)
    assert big.at(0.0) == 1 - (2**64 - 1)
    arr = Behavior.sampled(T3, np.ones((3, 2), dt))
    for s in (big.minimum(arr), big + arr, arr * big, big.maximum(arr)):
        assert s.at(0.0).dtype == np.dtype(dt)
        _assert_agrees(s)
    empty = big.minimum(Behavior.sampled(T3, np.zeros((3, 0), dt)))
    assert empty.at(0.0).dtype == np.dtype(dt)
    _assert_agrees(empty)
    # With uint64 metadata the scalar-only result is reported as int64, so
    # the same value raises instead of being returned.
    known = flag - np.array(2**64 - 1, dtype="uint64")
    assert meta(known) == ("int64", ())
    with pytest.raises(OverflowError, match="'sub'"):
        known.at(0.0)
    with pytest.raises(OverflowError, match="'sub'"):
        (known + arr).at(0.0)


# ---------------------------------------------------------------------------
# Scalar-only int results outside the reported dtype raise OverflowError
# ---------------------------------------------------------------------------

U64 = 2**64 - 1


def _u64():
    return Behavior.sampled(T3, np.array([U64, U64, 1], np.uint64))


def _i64():
    return Behavior.sampled(T3, np.array([-(2**63), 2**63 - 1, 5], np.int64))


def _a64():
    return Behavior.sampled(T3, np.array([[1, 2], [3, 4], [5, 6]], np.int64))


def _abool():
    return Behavior.sampled(T3, np.array([[True, False]] * 3))


def _a32():
    return Behavior.sampled(T3, np.array([[1, 2]] * 3, np.int32))


@pytest.mark.parametrize(
    "build, op",
    [
        (lambda: (_u64() + _u64()) + _a64(), "add"),  # 2**65 - 2 with an int64 array
        (lambda: (_u64() + _u64()) / _a64(), "add"),
        (lambda: (_u64() + _u64()) + _abool(), "add"),
        (lambda: _a64().maximum(_u64() + _u64()), "add"),
        (lambda: -_i64() + _abool(), "neg"),  # 2**63 with a bool array
        (lambda: -_i64() + _a32(), "neg"),
        (lambda: -_i64() + _a64(), "neg"),
        (lambda: const(np.float64(0.5)).clip(_i64() * _i64(), None), "mul"),
        (lambda: _u64() + _u64(), "add"),
        (lambda: -_i64(), "neg"),
        (lambda: abs(_i64()), "abs"),
        (lambda: _i64() - _u64(), "sub"),
        (lambda: _u64() * 3, "mul"),
        (lambda: _u64().maximum(0), "maximum"),
        (lambda: _u64().minimum(_u64()), "minimum"),
        (lambda: scalar(np.uint16).clip(_u64(), _u64()), "clip"),  # three operands
    ],
)
def test_scalar_int_result_outside_its_dtype_raises(build, op):
    s = build()
    with pytest.raises(OverflowError, match=f"'{op}'"):
        s.at(0.0)
    # t = 2.0 has small values: unchanged, and the sample agrees.
    v = s.at(2.0)
    assert value_agrees(v, s.dtype, s.shape), (v, s.dtype, s.shape)


def test_overflow_message_names_the_operation_value_and_dtype():
    with pytest.raises(OverflowError) as info:
        (_u64() + _u64()).at(0.0)
    msg = str(info.value)
    assert "'add'" in msg and str(2 * U64) in msg and "int64" in msg


@pytest.mark.parametrize(
    "build, expected",
    [
        (lambda: const(np.float64(0.5)).clip(const(3), None), 3.0),
        (lambda: Behavior.sampled(T3, np.array([0.5] * 3)).clip(scalar(np.int64, (3, 3, 3)), None), 3.0),
        (lambda: Behavior.sampled(T3, np.array([1, 1, 1])).clip(const(1e200), const(5)), 5.0),
        (lambda: Behavior.sampled(T3, np.array([0.5] * 3)).maximum(scalar(np.int64, (3, 3, 3))), 3.0),
        (lambda: scalar(np.int64, (2**62, 0, 0)) + scalar(np.int64, (2**62 - 1, 0, 0)), 2**63 - 1),
        (lambda: -scalar(np.int64, (-(2**63) + 1, 0, 0)), 2**63 - 1),
        (lambda: scalar(np.uint64, (2**63 - 1, 0, 0)).maximum(0), 2**63 - 1),
        (lambda: scalar(np.int64, (-(2**62), 0, 0)) * 2, -(2**63)),
    ],
)
def test_scalar_int_results_in_range_are_unchanged(build, expected):
    s = build()
    v = s.at(0.0)
    assert v == expected and type(v) is type(expected)
    _assert_agrees(s)


def test_event_stream_scalar_int_overflow_raises():
    ev = stream([(0.0, np.int64(2**63 - 1)), (1.0, np.int64(-(2**63)))], kind="events")
    with pytest.raises(OverflowError, match="'add'"):
        (ev + 1).events()
    with pytest.raises(OverflowError, match="'sub'"):
        (1 - ev).events()
    with pytest.raises(OverflowError, match="'neg'"):
        (-ev).events()
    ok = stream([(0.0, np.int64(2**63 - 2)), (1.0, np.int64(-5))], kind="events")
    assert [v for _, v in (ok + 1).events()] == [2**63 - 1, -4]
    assert [v for _, v in (-ok).events()] == [-(2**63) + 2, 5]
    assert [v for _, v in abs(ok).events()] == [2**63 - 2, 5]


@pytest.mark.parametrize("dt", [np.float16, np.float32])
def test_masked_narrow_floats_keep_dtype_with_weak_scalars(dt):
    # Partially masked and wholly masked float16/float32 arrays keep their
    # dtype across operators and scalar bounds instead of widening to float64.
    rows = MA.array(
        np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]], dtype=dt),
        mask=[[1, 1, 1], [0, 1, 0], [0, 0, 0]],
    )
    x = Behavior.sampled(T3, rows)
    ev = stream(np.array([1.5, 2.5, 3.5]), times=T3, kind="events")
    dtype_name = np.dtype(dt).name
    exprs = [
        x + 2.5,
        2.5 - x,
        x * 3,
        x / 2.0,
        x.maximum(0.0),
        x.minimum(10.0),
        x.clip(0.0, 10.0),
        -x,
        abs(x),
    ]
    for s in exprs:
        assert meta(s) == (dtype_name, (3,))

    # NumPy 1.x scalar-event promotion depends on the value, not only its dtype.
    held_events = (ev + x).hold()
    assert meta(held_events) == (None if LEGACY else dtype_name, (3,))
    for s in (*exprs, held_events):
        _assert_agrees(s, times=(-1.0, 0.0, 1.0, 2.0))
        for t in (0.0, 1.0):
            sample = s.at(t)
            assert isinstance(sample, MA.MaskedArray) and sample.dtype == np.dtype(dt)
