# SPDX-License-Identifier: Apache-2.0
"""Each number that enters a rule has an accepted type, or an error names it.

The first table names each operator of the batch evaluator and each of its number
parameters. A new operator or parameter fails here until the table names it too.
"""

import inspect
from contextlib import nullcontext
from decimal import Decimal
from fractions import Fraction

import numpy as np
import pytest

import retriever.temporal as rt
from retriever import Behavior
from retriever.temporal import _evaluator
from retriever.types import TriBool

BACKENDS = ["numpy", "torch", "jax"]
TIMES = [0.0, 1.0, 2.0]
SIGNALS = {"x": [0.0, 1.0, 2.0], "p": [True, True, True]}
LONG = np.longdouble(1) + np.longdouble(1) / 10**18
WIDE = LONG != 1  # a long double has 64 bits on some machines


class Meters(float):
    """A number that could calculate in its own way."""


class Count(int):
    pass


class Feet(np.float64):
    pass


class Ticks(np.int64):
    pass


# Neither a reading nor a parameter has one of these types.
WRONG = {
    "Fraction": Fraction(1, 3),
    "Decimal": Decimal(1),
    "complex": 1j,
    "complex64": np.complex64(1),
    "str": "1",
    "timedelta64": np.timedelta64(1),
    "Meters": Meters(1),
    "Count": Count(1),
    "Feet": Feet(1),
    "Ticks": Ticks(1),
    "object": object(),
} | ({"longdouble|float128": LONG} if WIDE else {})
# A reading can have one of these types, but a limit or an initial value cannot.
NOT_A_LIMIT = WRONG | {
    "float32": np.float32(1),
    "float16": np.float16(1),
    "int32": np.int32(1),
    "uint8": np.uint8(1),
    "uint64": np.uint64(1),
    "ndarray": np.array(1.0),
    "TriBool": TriBool.TRUE,
    "MaskedConstant": np.ma.masked,
}
# A limit can have one of these types, but a duration or a tolerance cannot.
NOT_A_PARAMETER = NOT_A_LIMIT | {
    "bool": True,
    "bool_|bool": np.True_,
    "int64": np.int64(1),
    "list": [1.0],
    "NoneType": None,
}
PARAMETER = [1, 1.0, np.float64(1), 0, 0.0, 0.5, 2**53 - 1]
LIMIT = [*PARAMETER, -1, np.int64(1), np.int64(-7), np.float64(0.1), 2.0**60]
READING = [*LIMIT, np.float32(0.1), np.float16(1), np.uint8(1), np.uint64(3)]
READING += [np.array(1.0), np.array(0.1, np.float32)]
OUT_OF_RANGE = [float("nan"), float("inf"), -float("inf"), 2**53, -(2**60), 10**400]
TOO_SMALL = [1e-310, -1e-250]

# Each operator, with a rule for each of its number parameters. The other
# parameters are streams.
OPERATORS = {
    **{
        name: {"other": lambda x, p, v, op=name: getattr(x, f"__{op}__")(v) >= 1}
        for name in ("add", "sub", "mul", "truediv", "lt", "le", "gt", "ge", "eq", "ne")
    },
    "neg": {},
    "abs": {},
    "and": {},
    "or": {},
    "not": {},
    "minimum": {"other": lambda x, p, v: x.minimum(v) >= 1},
    "maximum": {"other": lambda x, p, v: x.maximum(v) >= 1},
    "margin_above": {"bound": lambda x, p, v: x.margin_above(v) >= 0},
    "margin_below": {"bound": lambda x, p, v: x.margin_below(v) >= 0},
    "between": {
        "lo": lambda x, p, v: x.between(v, None),
        "hi": lambda x, p, v: x.between(None, v),
        "tol": lambda x, p, v: x.between(1, 1, v),
    },
    "is_set": {},
    "is_missing": {},
    "on": {},
    "prev": {"initial": lambda x, p, v: x.prev(v) >= 1},
    "latch": {},
    "since": {},
    "running_min": {},
    "running_max": {},
    "held_for": {
        "d": lambda x, p, v: p.held_for(v),
        "eps": lambda x, p, v: p.held_for(1.0, v),
    },
    **{
        name: {
            "duration": lambda x, p, v, op=name: getattr(x, op)(v) >= 1,
            "eps": lambda x, p, v, op=name: getattr(x, op)(1.0, v) >= 1,
        }
        for name in ("window_min", "window_max")
    },
    "sustained_for": {
        "d": lambda x, p, v: p.sustained_for(v),
        "eps": lambda x, p, v: p.sustained_for(1.0, v),
    },
    "always": {
        "within": lambda x, p, v: rt.always(x >= 1, v),
        "eps": lambda x, p, v: rt.always(x >= 1, 1.0, v),
    },
    "eventually": {
        "within": lambda x, p, v: rt.eventually(x >= 1, v),
        "eps": lambda x, p, v: rt.eventually(x >= 1, 1.0, v),
    },
    "until": {
        "start": lambda x, p, v: rt.until(p, x >= 1, (v, 2.0**60)),
        "stop": lambda x, p, v: rt.until(p, x >= 1, v),
    },
    "stage_protocol": {},
    "input": {},
    "time": {},
    "constant": {"value": lambda x, p, v: Behavior.constant(v) <= x},
    "sampled": {"values": lambda x, p, v: x >= Behavior.sampled(TIMES, [v, v, v])},
    # These rules consist of the operators above.
    "band_margin": {
        "lo": lambda x, p, v: x.band_margin(lo=v) >= 0,
        "hi": lambda x, p, v: x.band_margin(hi=v) >= 0,
        "tol": lambda x, p, v: x.band_margin(1, 1, v) >= 0,
    },
    "once_within": {
        "within": lambda x, p, v: rt.once_within(x >= 1, v),
        "eps": lambda x, p, v: rt.once_within(x >= 1, 1.0, v),
    },
    "sustained_until": {
        "within": lambda x, p, v: rt.sustained_until(p, x >= 1, v),
        "eps": lambda x, p, v: rt.sustained_until(p, x >= 1, 1.0, v),
    },
}
PLACES = {
    f"{op}.{name}": rule
    for op, rules in OPERATORS.items()
    for name, rule in rules.items()
}
# A live rule converts these to a float too, so both calculate with the same number.
CONVERTED = {
    place
    for place in PLACES
    if place.startswith(
        ("window_", "sustained_", "always", "eventually", "once_within")
    )
}
LIMITS = {
    place
    for place in PLACES
    if place not in CONVERTED
    and not place.startswith(("held_for", "until", "between.tol"))
}
HOLDS = {"constant", "sampled", "prev"}
# Not a number.
OTHER = {"has_lo", "has_hi", "schedule", "source", "times"}
OTHER |= {"table", "binary", "mixed", "fused"}
STREAMS = {"self", "expr", "p", "q", "guard", "goal", "reset", "schedule", "times"}


def test_the_table_names_each_operator_and_each_parameter():
    known = (
        _evaluator._TESTS
        | _evaluator._NUMERIC
        | _evaluator._FLOATS
        | _evaluator._SELECTIONS
        | _evaluator._PRESENCE
        | _evaluator._pointwise(_evaluator.Arrays()).keys()
        | {"input", "time", "sampled", "constant", "prev"}
    )
    composed = {"band_margin", "once_within", "sustained_until"}
    assert known == OPERATORS.keys() - composed
    x, p = rt.input_signal("x"), rt.input_signal("p", dtype=bool)
    found = {op: set() for op in OPERATORS}

    def visit(node):
        if node.expr is not None:
            found[node.expr.op] |= node.expr.params.keys() - OTHER
            for child in node.expr.operands:
                visit(child)

    for rule in PLACES.values():
        visit(rule(x, p, 1.0))
    for op, names in found.items():
        # The limits of between() are operands. sampled() needs no initial value.
        assert names - {"initial"} <= OPERATORS[op].keys(), op
    assert _evaluator._PARAMETERS == set().union(
        *(names for op, names in found.items() if op not in HOLDS)
    )
    for op, rules in OPERATORS.items():
        method = getattr(rt, op, None) or getattr(Behavior, op, None)
        if method is None or op in ("input", "time", "until", "sampled"):
            continue
        names = inspect.signature(method).parameters.keys() - STREAMS
        assert names == rules.keys(), op
    assert inspect.signature(rt.until).parameters.keys() == {"p", "q", "within"}


def batch(rule, signals=SIGNALS, times=TIMES, backend="numpy"):
    out = rt.evaluate_batch(rule, signals, times, backend=backend).to_host()
    return np.asarray(out.truth["rule"])[0].tolist()


def agrees_with_live(place, values, backend):
    """Compare a rule for each value of a parameter."""
    x, p = rt.input_signal("x"), rt.input_signal("p", dtype=bool)
    rules = {str(k): PLACES[place](x, p, v) for k, v in enumerate(values)}
    # The compiler would need a gigabyte for all these rules.
    run_now = (
        pytest.importorskip("jax").disable_jit if backend == "jax" else nullcontext
    )
    with run_now():
        out = rt.evaluate_batch(rules, SIGNALS, TIMES, backend=backend)
    truth = out.to_host().truth
    x, p = (Behavior.sampled(TIMES, SIGNALS[name]) for name in "xp")
    for k, v in enumerate(values):
        got = np.asarray(truth[str(k)])[0].tolist()
        if place.startswith("until"):  # has no live rule
            assert -1 not in got, repr(v)
        else:
            assert got == [int(PLACES[place](x, p, v).at(t)) for t in TIMES], repr(v)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("place", PLACES)
def test_a_parameter_has_an_accepted_type_or_is_refused(place, backend):
    pytest.importorskip(backend)
    x, p = rt.input_signal("x"), rt.input_signal("p", dtype=bool)
    reading, limit = place == "sampled.values", place in LIMITS
    accepted = list(READING if reading else LIMIT if limit else PARAMETER)
    refused = WRONG if reading else NOT_A_LIMIT if limit else NOT_A_PARAMETER
    if place in ("until.start", "between.tol"):
        # The end of until() is not after it, and an integer limit with it is 2**53.
        accepted.remove(2**53 - 1)
    if reading:  # a list of these is an array that wraps around
        accepted = [v for v in accepted if not isinstance(v, np.unsignedinteger)]
    if place == "truediv.other":
        accepted = [v for v in accepted if v]
    if limit and not place.startswith("prev"):
        refused = refused | {"TriBool": None}  # Behavior.constant() makes a flag of it
    for name, v in refused.items():
        if v is None and place not in ("held_for.d", "held_for.eps", "between.tol"):
            continue  # None leaves the parameter out
        if name == "list" and place == "until.stop":
            continue  # a list is a pair of endpoints
        if place in CONVERTED:
            try:
                PLACES[place](x, p, v)
            except (TypeError, ValueError):
                continue
            accepted.append(v)
            continue
        with pytest.raises(TypeError) as error:
            batch(PLACES[place](x, p, v), backend=backend)
        text = str(error.value)
        names = [*name.split("|"), "sequence of numbers"]
        assert any(part in text for part in names), (name, text)
    agrees_with_live(place, accepted, backend)


@pytest.mark.parametrize("place", PLACES)
def test_a_parameter_out_of_range_is_refused(place):
    x, p = rt.input_signal("x"), rt.input_signal("p", dtype=bool)
    for v in OUT_OF_RANGE + (TOO_SMALL if place not in LIMITS else []):
        finite = type(v) is int or np.isfinite(v)
        if place == "sampled.values" and not finite or place in LIMITS and v != v:
            assert -1 in batch(PLACES[place](x, p, v))  # a gap
            continue
        if type(v) is int and place in CONVERTED | {"until.stop"}:
            continue  # a float rounds it in the same way live
        with pytest.raises((ValueError, OverflowError)):
            batch(PLACES[place](x, p, v))


def cells(*items):
    out = np.empty(len(items), object)
    for k, item in enumerate(items):
        out[k] = item
    return out


gap = np.ma.array([5.0, 5.0], mask=[0, 1])
# Each container shows the first number, and some hide a mask, a float or a small row.
CONTAINERS = {
    "list": lambda v: [v, 1.0],
    "tuple": lambda v: (v, 1.0),
    "objects": lambda v: cells(v, 1.0),
    "rows": lambda v: [[v, 1], [0.5, 1]],
    "row with a gap": lambda v: [[v, 1], [0.5, None]],
    "row with a masked cell": lambda v: [[v, 1], [0.5, np.ma.masked]],
    "row beside a masked row": lambda v: [[v, 1], gap],
    "objects beside a masked row": lambda v: [cells(v, 1), gap],
    "masked objects": lambda v: np.ma.array(cells(v, 1.0), mask=[0, 1]),
    "memory": lambda v: [memoryview(cells(v, 1.0)), gap],
}
ARRAYS = {
    "array": lambda v: np.array([v, v]),
    "masked array": lambda v: np.ma.array([v, v], mask=[0, 1]),
    "array beside a masked row": lambda v: [np.array([v, v]), gap],
    "array beside a masked cell": lambda v: [np.array([v, v]), [0.5, np.ma.masked]],
    "masked array beside a list": lambda v: [np.ma.array([v, v], mask=[0, 1]), [1, 1]],
}
SOURCE = Behavior.sampled([0.0, 1.0], [0.0, 0.0])
X_RULE, BOUND_RULE = rt.input_signal("x") >= 0, SOURCE >= 0  # each compiles once
READERS = {
    "signal": lambda raw, times, b: batch(X_RULE, {"x": raw}, times, b),
    "bound": lambda raw, times, b: batch(BOUND_RULE, {SOURCE: raw}, times, b),
    "truth": lambda raw, times, b: rt.TruthArray(raw, backend=b),
    "active": lambda raw, times, b: rt.evaluate_batch(
        X_RULE, {"x": [1.0, 1.0]}, times, active=raw, backend=b
    ),
}


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("reader", READERS)
def test_no_container_hides_a_type_or_a_large_integer(reader, backend):
    pytest.importorskip(backend)
    times, read = [0.0, 1.0], READERS[reader]
    for shape, build in (CONTAINERS | ARRAYS).items():
        for name, v in WRONG.items():
            if shape in ARRAYS and name in ("Meters", "Count", "Feet", "Ticks"):
                continue  # np.array() makes 64-bit numbers of them
            with pytest.raises(TypeError) as error:
                read(build(v), times, backend)
            text = str(error.value)
            assert any(part in text for part in name.split("|")), (shape, text)
        for v in (
            2**53,
            2**53 + 1,
            -(2**53),
            np.int64(2**53 + 1),
            np.uint64(2**63 + 1),
        ):
            with pytest.raises(ValueError, match="integer.*too large"):
                read(build(v), times, backend)
        if reader not in ("truth", "active"):
            for v in (3, 0.5, np.float32(0.1), 1 - 2**53):
                read(build(v), times, backend)
    small = [np.array([100, 1], np.int8), gap]
    if reader in ("signal", "bound"):
        with pytest.raises(TypeError, match="int8, which wraps around"):
            read(small, times, backend)


@pytest.mark.parametrize("backend", ["torch", "jax"])
@pytest.mark.parametrize("reader", READERS)
def test_a_container_of_device_arrays_is_refused(reader, backend):
    # Live, a PyTorch tensor without a dimension calculates in 32 bits.
    xp = pytest.importorskip("jax.numpy" if backend == "jax" else backend)
    raws = [[xp.ones(2), xp.ones(2)]]
    for dtype in (np.float32, np.float64, np.int64, bool):
        one = xp.asarray(np.array(1, dtype))
        raws += [build(one) for build in CONTAINERS.values()]
    for raw in raws:
        for own in ("numpy", backend):
            with pytest.raises(TypeError, match=f"holds a {backend} array"):
                READERS[reader](raw, [0.0, 1.0], own)


def test_a_time_has_an_accepted_type():
    x = rt.input_signal("x")
    for read in (
        lambda times: batch(x >= 0, {"x": [1.0, 1.0]}, times),
        rt.prepare_clock,
        lambda times: batch(
            x >= Behavior.sampled(times, [0.0, 0.0]), {"x": [1.0, 1.0]}, [0.0, 1.0]
        ),
    ):
        for times in ([0, 1], [0.0, np.float32(1)], np.array([0, 1], np.uint8)):
            read(times)
        for v in (
            Fraction(1),
            Decimal(1),
            Meters(1),
            Feet(1),
            *([LONG] if WIDE else []),
        ):
            for times in ([0.0, v], cells(0.0, v), np.array([type(v)(0), v])):
                if getattr(times, "dtype", None) == np.float64:
                    continue  # np.array() makes 64-bit numbers of a subclass
                with pytest.raises(TypeError, match="a clock"):
                    read(times)
        for v in (2**53 + 1, 1e-300, 1e-310, np.nan, np.inf):
            with pytest.raises(ValueError):
                read([0.0, v])


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("place", sorted(LIMITS - {"sampled.values"}))
def test_an_array_is_no_limit(place, backend):
    """Live, a limit in an array calculates in the type and the shape of the array."""
    xp = pytest.importorskip("jax.numpy" if backend == "jax" else backend)
    x, p = rt.input_signal("x"), rt.input_signal("p", dtype=bool)
    arrays = [
        np.array(1.0),
        np.array([1.0]),
        np.array([[1], [2]]),
        [1.0],
        [[1.0]],
        (1,),
    ]
    arrays += [cells(1), cells(1).reshape(()), np.array([[True]]), memoryview(b"1")]
    arrays += [np.ma.array([1.0], mask=[1]), rt.TruthArray([1]), [None], {1.0}]
    arrays += [xp.asarray(np.array(v)) for v in (1.0, 1, [1.0], [[1.0]])]
    symbol = _evaluator._SYMBOLS.get(op := place.split(".")[0], op)
    label = {
        "prev": "the initial value of prev()",
        "constant": "an operand of <=",
        "band_margin": "an operand of ",
    }.get(op, f"an operand of {symbol} has")
    for own in arrays:
        try:
            rule = PLACES[place](x, p, own)
        except TypeError:
            assert place == "band_margin.tol"  # it refuses the array when it is written
            continue
        with pytest.raises(TypeError) as error:
            batch(rule, backend=backend)
        text = str(error.value)
        assert text.startswith(label), text
        assert "Write one number" in text and "pass a signal if the limit" in text


def test_a_refused_limit_names_the_accepted_types():
    x = rt.input_signal("x")
    accepted = "bool, int, float, np.bool_, np.int64 or np.float64"
    for kind in (np.float16, np.float32, np.int8, np.int32, np.uint64):
        for rule in (x >= kind(1), x.between(0, kind(1)), x.prev(kind(1)) >= 0):
            with pytest.raises(
                TypeError, match=f"has the type {kind.__name__}"
            ) as error:
                batch(rule)
            assert accepted in str(error.value)
            assert "float(limit) or int(limit)" in str(error.value)
        convert = int if issubclass(kind, np.integer) else float
        assert batch(x >= convert(kind(1))) == [0, 1, 1]
        with pytest.raises(TypeError, match=f"{kind.__name__}.*type int or float"):
            batch(x.between(0, 1, tol=kind(1)))


LANES = {
    "compare": lambda x, z: x >= z,
    "reversed": lambda x, z: z < x,
    "equal": lambda x, z: x.eq(z),
    "between": lambda x, z: x.between(z, z + 1),
    "tolerance": lambda x, z: x.between(None, z, tol=0.5),
    "margin": lambda x, z: x.margin_below(z),
    "band": lambda x, z: x.band_margin(z, 9, 0.25),
    "clip": lambda x, z: x.minimum(z) + x.maximum(z) >= 3,
    "scale": lambda x, z: x * z - x / (z + 1) <= z,
    "count": lambda x, z: (x >= z) + (x <= 2) >= 2,
    "previous": lambda x, z: x.prev(0) >= z,
    "dwell": lambda x, z: ~(x >= z).sustained_for(1.0),
    "window": lambda x, z: x.window_max(1.0) <= z,
    "until": lambda x, z: rt.sustained_until(x >= z, x > z, 1.0),
}


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("name", LANES)
def test_a_constant_signal_is_a_limit_for_each_lane(name, backend):
    """The replacement for a limit array. It agrees with a live rule for each lane."""
    pytest.importorskip(backend)
    rng, limits = np.random.default_rng(12), [0, 1.0, 0.1, -3, 2**52 + 1]
    rows = [rng.choice([-3, 0, 0.1, 1, 1.1, 2], 3).tolist() for _ in limits]
    signals = {"x": rows, "z": [[v] * 3 for v in limits]}
    rule = LANES[name]
    out = rt.evaluate_batch(
        rule(rt.input_signal("x"), rt.input_signal("z")),
        signals,
        TIMES,
        backend=backend,
    ).to_host()
    for row, limit, got in zip(rows, limits, out.truth["rule"], strict=True):
        x = Behavior.sampled(TIMES, row)
        for z in (limit, Behavior.sampled(TIMES, [limit] * 3)):
            live = [rule(x, z).at(t) for t in TIMES]
            want = [int(v if isinstance(v, bool) else v >= 0) for v in live]
            assert got.tolist() == want, (row, limit)


def test_a_sampled_signal_has_one_number_for_each_time():
    x, times = rt.input_signal("x"), [0.0, 1.0]
    # A live sample is a row here, and not the reading of one time.
    for rows in ([[0.0, 10.0], [0.0, 10.0]], [[0.0], [10.0]]):
        with pytest.raises(TypeError, match="sampled signal has rows"):
            batch(x >= Behavior.sampled(times, rows), {"x": [5.0, 5.0]}, times)


@pytest.mark.parametrize("backend", ["torch", "jax"])
def test_a_type_on_a_device_is_accepted_or_refused(backend):
    xp = pytest.importorskip("jax.numpy" if backend == "jax" else backend)
    x = rt.input_signal("x")
    for name in ("float16", "float32", "float64", "int32", "int64"):
        raw = xp.ones(2, dtype=getattr(xp, name))
        assert batch(x >= 1, {"x": raw}, [0.0, 1.0], backend) == [1, 1]
    with pytest.raises(ValueError, match="real times, not flags"):
        batch(x >= 1, {"x": raw}, xp.asarray(np.array([False, True])), backend)
    for name in ("bfloat16", "complex64", "complex128"):
        with pytest.raises(TypeError, match=f"'x'.*{name}"):
            batch(
                x >= 0, {"x": xp.ones(2, dtype=getattr(xp, name))}, [0.0, 1.0], backend
            )


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_bfloat16_number_is_refused(backend):
    """A live rule does not make a Python number of it, so it calculates in 16 bits."""
    pytest.importorskip(backend)
    jnp = pytest.importorskip("jax.numpy")
    array = np.asarray(jnp.ones(2, jnp.bfloat16))
    row, x, times = list(array), rt.input_signal("x"), [0.0, 1.0]
    live = Behavior.sampled(times, row) + 0.001 > 1
    assert [bool(live.at(t)) for t in times] == [False, False]
    for raw in (row, array, [row], np.array(row, object), row[0]):
        with pytest.raises(TypeError, match="'x' holds.*bfloat16") as error:
            batch(x >= 0, {"x": raw}, times, backend)
        assert str(error.value).endswith("int64, float16, float32 or float64")
    for rule in (x >= row[0], x.prev(row[0]) >= 0):
        with pytest.raises(TypeError, match="has the type bfloat16"):
            batch(rule, {"x": [1.0, 1.0]}, times, backend)


def test_a_long_difference_of_integer_durations_agrees():
    times = [0.0, 2.0**53, 2.0**53 + 2]
    for eps in (-1, -2, -3):
        held = rt.input_signal("p", dtype=bool).held_for(2**53 - 1, eps)
        live = Behavior.sampled(times, [True] * 3).held_for(2**53 - 1, eps)
        got = batch(held, {"p": [True] * 3}, times)
        assert got == [int(live.at(t)) for t in times]


def test_the_gate_reads_each_number_once_and_exactly():
    from retriever.temporal._gate import gate, number

    rng = np.random.default_rng(7)
    for _ in range(300):
        pool = [
            None,
            True,
            3,
            -(2**53) + 1,
            0.1,
            np.float32(0.1),
            np.int8(-128),
            np.nan,
        ]
        row = [pool[k] for k in rng.integers(len(pool), size=(4, 3)).ravel()]
        want = [np.nan if v is None else float(v) for v in row]
        for raw in (row, tuple(row), cells(*row), np.ma.array(cells(*row))):
            np.testing.assert_array_equal(gate(raw, "x").values, want)
        rows = [row[:4], cells(*row[4:8]), tuple(row[8:])]
        np.testing.assert_array_equal(gate(rows, "x").values, np.reshape(want, (3, 4)))
    assert gate([True, False], "x").values.dtype == bool
    assert gate(7, "x").values.shape == ()
    assert number(3, "x") == 3
