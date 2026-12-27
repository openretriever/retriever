# SPDX-License-Identifier: Apache-2.0
"""A suite, a trace and a limit of a check accept the numbers that a rule accepts.

tests/temporal/test_number_types_rt.py tests the same types in each rule.
"""

import inspect
import os
import subprocess
import sys
from decimal import Decimal
from fractions import Fraction
from functools import cache

import numpy as np
import pytest

import retriever.temporal as rt
from retriever.types import TriBool
from retriever.verify import Checks, StageAutomaton, packs
from retriever.verify.adapters import TraceBatch, from_steps
from retriever.verify.table import Predicate

BACKENDS = ["numpy", "torch", "jax"]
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
OUT_OF_RANGE = [float("nan"), float("inf"), -float("inf"), 2**53, -(2**60), 10**400]
TOO_SMALL = [1e-310, -1e-250]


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
CHECKS = Checks("c")
CHECKS.require("r", CHECKS.signal("x") >= 0)
SUITE = cache(lambda b: CHECKS.suite(backend=b))
READERS = {
    "suite": lambda raw, times, b: SUITE(b).evaluate({"x": raw}, times),
    "trace": lambda raw, times, b: TraceBatch(times, {"x": raw}),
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
        for v in (3, 0.5, np.float32(0.1), 1 - 2**53):
            read(build(v), times, backend)
    small = [np.array([100, 1], np.int8), gap]
    if reader == "suite":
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


def test_a_reading_of_a_recording_is_no_tensor():
    torch = pytest.importorskip("torch")
    for value in (torch.tensor(0.1), torch.tensor(1)):
        with pytest.raises(TypeError, match="sensor 'x' holds a torch array"):
            from_steps([{"time": 0.0, "x": value}], ["x"])
        with pytest.raises(TypeError, match="a clock holds a torch array"):
            from_steps([{"time": value, "x": 1.0}], ["x"])
    # A simulator can write the next reading into the same memory.
    memory = np.array(1.0)
    trace = from_steps(
        ({"time": t, "x": np.add(memory, 1, out=memory)} for t in (0.0, 1.0)), ["x"]
    )
    assert trace.signals["x"].tolist() == [[2.0, 3.0]]


def test_a_time_of_a_recording_has_an_accepted_type():
    for read in (
        lambda times: CHECKS.evaluate({"x": [1.0, 1.0]}, times),
        lambda times: TraceBatch(times, {"x": [1.0, 1.0]}),
        lambda times: from_steps([{"time": t, "x": 1.0} for t in times], ["x"]),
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


def test_a_limit_of_a_check_has_an_accepted_type():
    force, flag = rt.input_signal("f"), rt.input_signal("p", dtype=bool)

    def band(**limits):
        limits = {"xy_m": 1.0, "z_m": 1.0, "yaw_rad": 1.0} | limits
        return packs.pose_band(force, force, force, **limits)

    def airborne(**limits):
        limits = {"min_height_m": 1.0, "max_support_n": 1.0} | limits
        return packs.handoff_airborne(flag, flag, force, force, **limits)

    def transfer(**limits):
        names = {"giver": "a", "receiver": "b", "height": "z", "support": "s"}
        limits = {"min_height_m": 1.0, "max_support_n": 1.0, "seconds": 1.0} | limits
        return Checks("c").use(packs.airborne_transfer, prefix="t", **names, **limits)

    pack_limits = {
        "force_limit": {"max_n": lambda max_n: packs.force_limit(force, max_n)},
        "dwell_in_zone": {
            "seconds": lambda seconds: packs.dwell_in_zone(flag, seconds)
        },
        "pose_band": dict.fromkeys(("xy_m", "z_m", "yaw_rad"), band),
        "handoff_airborne": dict.fromkeys(("min_height_m", "max_support_n"), airborne),
        "airborne_transfer": dict.fromkeys(
            ("min_height_m", "max_support_n", "seconds"), transfer
        ),
        "interlock_before": {},
        "no_unwanted_events": {},
    }
    streams = {"force_n", "inside", "xy_error", "z_error", "yaw_error", "giver"}
    streams |= {"receiver", "height_m", "support_n", "ready", "action", "pulses"}
    streams |= {"sim", "height", "support", "robot_id"}
    builders = {
        name: getattr(pack, "build", pack)
        for name, pack in vars(packs).items()
        if getattr(pack, "__module__", None) == packs.__name__
        and (inspect.isfunction(pack) or isinstance(pack, packs.CheckPack))
        and not name.startswith("_")
        and name not in ("check_pack", "predicate")
    }
    # A new pack or a new limit fails here until the table names it.
    assert {k: v.keys() for k, v in pack_limits.items()} == {
        name: inspect.signature(build).parameters.keys() - streams
        for name, build in builders.items()
    }
    places = [
        lambda v: Predicate("a", "above", lower=v).limits(),
        lambda v: Predicate("a", "below", upper=v).limits(),
        lambda v: rt.until(flag, flag, (0, v)),
    ]
    for limits in pack_limits.values():
        places += [
            lambda v, name=name, build=build: build(**{name: v})
            for name, build in limits.items()
        ]
    for place in places:
        for v in PARAMETER:
            place(v)
        for name, v in NOT_A_PARAMETER.items():
            if v is not None:
                with pytest.raises(TypeError, match=name):
                    place(v)
        for v in OUT_OF_RANGE + TOO_SMALL:
            with pytest.raises(ValueError):
                place(v)


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_bfloat16_number_is_refused(backend):
    pytest.importorskip(backend)
    jnp = pytest.importorskip("jax.numpy")
    array = np.asarray(jnp.ones(2, jnp.bfloat16))
    row, times = list(array), [0.0, 1.0]
    for raw in (row, array, [row], np.array(row, object), row[0]):
        for read in (
            lambda raw=raw: SUITE(backend).evaluate({"x": raw}, times),
            lambda raw=raw: TraceBatch(times, {"x": raw}),
        ):
            with pytest.raises(TypeError, match="'x' holds.*bfloat16") as error:
                read()
            assert str(error.value).endswith("int64, float16, float32 or float64")
    with pytest.raises(TypeError, match="bfloat16"):
        from_steps([{"time": 0.0, "x": row[0]}], ["x"])


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_tiny_stage_margin_never_passes(backend):
    pytest.importorskip(backend)
    for value in (-1e-310, -1e-155):
        checks = Checks("c")
        s = checks.signal("s")
        stream = s * abs(s) if value == -1e-155 else s
        machine = StageAutomaton("m").safety("a", stream, lo=0).stage("s", accept=True)
        suite = checks.suite(machine, backend=backend)
        (got,) = suite.evaluate({"s": [value]}, [0.0]).lane_verdicts
        assert got is (None if backend == "jax" else False)
        assert suite.evaluate({"s": [0.0]}, [0.0]).lane_verdicts == (True,)


def test_a_stage_table_goes_to_the_device_of_the_signals():
    pytest.importorskip("jax")
    code = """
import jax, jax.numpy as jnp
import retriever.temporal as rt, retriever.verify as rv
second = jax.devices()[1]
raw = jax.device_put(jnp.ones((1, 2)), second)
checks = rv.Checks("c")
machine = rv.StageAutomaton("m").safety("a", checks.signal("x"), lo=0.0)
protocol = checks.suite(machine.stage("s", accept=True)).specs["protocol"]
out = rt.evaluate_batch(protocol, {"x": raw}, [0.0, 1.0])
assert out.overall_verdict.devices() == {second}
assert out.to_host().overall_verdict.tolist() == [True]
"""
    env = os.environ | {
        "JAX_ENABLE_X64": "1",
        "XLA_FLAGS": "--xla_force_host_platform_device_count=2",
    }
    done = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True
    )
    assert done.returncode == 0, done.stderr[-2000:]


def test_invalid_resident_times_leave_a_stage_table_unknown():
    jnp = pytest.importorskip("jax.numpy")
    checks = Checks("c")
    machine = StageAutomaton("m").safety("a", checks.signal("x"), lo=0.0)
    suite = checks.suite(machine.stage("s", accept=True), backend="jax")
    signals = {"x": jnp.asarray([[1.0, 1.0, 1.0], [-1.0, 1.0, 1.0]])}
    for times, verdict in (
        ([0.0, 1.0, 1.0], [None] * 2),
        ([0.0, 1.0, 2.0], [True, False]),
    ):
        out = rt.evaluate_batch(
            suite.specs["protocol"], signals, jnp.asarray(times)
        ).to_host()
        assert out.overall_verdict.tolist() == verdict
        if verdict[0] is None:
            assert out.unknown_count["rule"].tolist() == [3, 3]
            assert out.margin_lo["rule"].tolist() == [-np.inf] * 2
