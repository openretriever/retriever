# SPDX-License-Identifier: Apache-2.0
"""Evaluate structural stream expressions without executing user callbacks."""

from __future__ import annotations

import operator
from collections import Counter
from collections.abc import Mapping
from functools import partial, reduce
from itertools import product
from math import isfinite, nan

import numpy as np

from retriever.flow.types import (
    _COMPARISONS,
    _OP_SYMBOLS,
    _SELECTIONS,
    _refuse_number,
)

from . import _ops
from ._array import Arrays, array_kind, is_jax, is_tensor
from ._clock import Clock, read_times, resolve_clock
from ._expressions import _symbolic_schedule
from ._future import future
from ._gate import Readings, gate, literal, number
from ._interval import (
    Signal,
    as_number,
    constant,
    exact,
    flip,
    gaps,
    lost,
    monotone,
    open_large,
    open_lost,
    read,
    samples,
    scan_ends,
    widen,
)
from ._result import summarize

_SYMBOLS = _OP_SYMBOLS | {"not": "~", "neg": "-", "latch": "latch (or sequence)"}
# These use a flag as the number 1 or 0.
_NUMERIC = _COMPARISONS | frozenset(
    ("add", "sub", "mul", "truediv", "neg", "abs", "between")
    + ("margin_above", "margin_below", "stage_protocol")
)
# These read each operand as true or false.
_LOGIC = frozenset(
    ("and", "or", "not", "latch", "held_for", "always", "eventually", "since", "until")
)
_PRESENCE = frozenset(("is_set", "is_missing"))
_TESTS = _COMPARISONS | _LOGIC | _PRESENCE
_TESTS |= {"between", "stage_protocol"}
# A live result of these is a float, also for integers.
_FLOATS = frozenset(
    ("truediv", "margin_above", "margin_below", "window_min", "window_max")
    + ("sustained_for",)
)
# The parameters that are one number.
_PARAMETERS = frozenset(("d", "duration", "eps", "start", "stop", "tol", "within"))


def _declared_type(node):
    """Give b for a signal of flags and f for numbers."""
    kind = getattr(node.dtype, "kind", None)
    if kind not in tuple("biuf"):
        raise TypeError(
            f"{_label(node)} has no known type. Use input_signal(name) for numbers or "
            "input_signal(name, dtype=bool) for flags"
        )
    return "b" if kind == "b" else "f"


def _constant_type(node, place):
    """Give the type of a constant or of the time, or None for a signal."""
    op = getattr(node.expr, "op", None)
    if op == "constant":
        value = literal(node.expr.params["value"], place)
        return {bool: "b", int: "i"}.get(type(value), "f")
    return "i" if op == "time" else None  # a live time is an integer in rule.at(5)


def _label(node):
    """Name a signal in an error."""
    expr = node.expr
    if expr is not None and expr.op == "input":
        return f"signal {expr.params['source']!r}"
    sampled = expr is not None and expr.op == "sampled"
    return "a sampled signal" if sampled else "a bound signal"


def _operation_type(node, kinds):
    """Check an operator and its parameters."""
    op, operands, params = node.expr.op, node.expr.operands, node.expr.params
    first = params["initial"] if op == "prev" else None
    if first is not None:
        first = literal(first, "the initial value of prev()")
    for name in _PARAMETERS & params.keys():
        if name != "stop" or params[name] is not None:
            number(params[name], f"{name} of {_SYMBOLS.get(op, op)}")
    if op in _LOGIC:
        for x, kind in zip(operands, kinds, strict=True):
            if kind != "b":
                _refuse_number(
                    _SYMBOLS.get(op, op),
                    x,
                    "A live rule counts each nonzero number as true, also a "
                    "negative margin. ",
                )
    if first is not None and first == first:
        _check_initial(first, kinds[0] == "b")
    if op in _TESTS:
        return "b"
    if op in _SELECTIONS and "b" in kinds:
        if len(set(kinds)) > 1:
            raise TypeError(
                f"{op} gets a flag and a number. Compare the number first, as in m >= 0"
            )
        return "b"
    if op in _FLOATS:
        return "f"
    if op in _NUMERIC | _SELECTIONS:
        return "i" if type(first) is int or "f" not in kinds else "f"
    raise NotImplementedError(f"unsupported temporal operator {op!r}")


def _check_initial(first, flag):
    if (type(first) is bool) == flag:
        return
    if flag:
        fix = f"prev({first == 1})" if first in (0, 1) else "prev(True) or prev(False)"
        raise TypeError(
            f"prev({first!r}) starts a stream of flags with a number, write {fix}"
        )
    raise TypeError(
        f"prev({first!r}) starts a stream of numbers with a flag, write "
        f"prev({float(first)})"
    )


def _check_presence(op, node, bound):
    if id(node) not in bound and node.expr is not None and node.expr.operands:
        raise TypeError(
            f"{op}() tests a signal in a batch, not a calculated value. Write it on "
            f"the signal, as in x.{op}(), and x.{op}().prev({op == 'is_missing'}) for "
            f"x.prev().{op}()"
        )


def _leaf(node, signals):
    """Give the key and the raw numbers of a signal that is not bound."""
    if node.expr is None:
        raise ValueError("opaque behavior needs an explicit signal binding")
    op, params = node.expr.op, node.expr.params
    if op == "input":
        return params["source"], signals[params["source"]]
    if op == "sampled":
        return id(node), params["values"]
    raise NotImplementedError(f"unsupported leaf {op!r}")


def _node_types(rules, signals):
    """Read the numbers of the rules, and find the type of each node.

    It is "b" for flags, "i" for numbers that can be integers live, and "f" for floats.
    The readings of a signal have its name or the id of its node as a key.
    """
    bound = {id(k): v for k, v in signals.items() if not isinstance(k, str)}
    types, names, nodes, readings = {}, {}, {}, {}

    def leaf(node, place):
        key = id(node)
        if key not in bound and (kind := _constant_type(node, place)):
            return kind
        name, raw = (key, bound[key]) if key in bound else _leaf(node, signals)
        if name not in readings:
            readings[name] = _read(raw, _label(node))
        kind = _declared_type(node)
        if name != key and names.setdefault(name, kind) != kind:
            raise TypeError(f"signal {name!r} is declared as a flag and as a number")
        return "i" if kind == "f" and "i" in readings[name].kinds else kind

    def visit(node, place):
        key, expr = id(node), node.expr
        if key in types:
            return types[key]
        if key in bound or expr is None or not expr.operands:
            types[key] = leaf(node, place)
        else:
            operand = f"an operand of {_SYMBOLS.get(expr.op, expr.op)}"
            kinds = [visit(x, operand) for x in expr.operands]
            types[key] = _operation_type(node, kinds)
            if expr.op in _PRESENCE:
                _check_presence(expr.op, expr.operands[0], bound)
        nodes[key] = node
        return types[key]

    for node in rules.values():
        visit(node, "a constant")
    nodes = {key: node for key, node in nodes.items() if key not in bound}
    return types | names, nodes, readings


def _read(raw, label):
    """Pass samples through the gate. The code -1 of a truth array is a gap."""
    from ._truth import TruthArray

    if not isinstance(raw, TruthArray):
        return gate(raw, label)
    codes = raw.codes
    return Readings(
        Arrays.infer([codes]).where(codes == -1, nan, codes), frozenset("b")
    )


def _order(fn, a, x, y):
    """Compare with > or >=. The result is certain if all values of both sides agree."""
    return widen(a, monotone(fn, x, flip(y)), gaps(a, x), gaps(a, y))


def _at_least(a, x, y):
    return _order(operator.ge, a, x, y)


def _equal(a, x, y):
    return monotone(operator.and_, _at_least(a, x, y), _at_least(a, y, x))


def _between(a, args, params, kinds):
    (x, _), *limits = zip(args, kinds, strict=True)
    tol, checks = params["tol"], []

    def shifted(limit, kind, sign):
        if not tol:
            return limit
        value = _add(a, limit, exact(a.full((), sign * float(tol))))
        return open_large(a, value) if kind != "f" and type(tol) is int else value

    if params["has_lo"]:
        checks.append(_at_least(a, x, shifted(*limits[0], -1)))
    if params["has_hi"]:
        checks.append(_at_least(a, shifted(*limits[-1], 1), x))
    return reduce(partial(monotone, operator.and_), checks or [_equal(a, x, x)])


def _negate(x):
    return monotone(operator.invert, flip(x))


def _minus(x):
    return monotone(operator.neg, flip(x))


def _add(a, x, y):
    value = monotone(operator.add, x, y)
    if a.jax:
        ends = zip(value, x, y, strict=True)
        value = open_lost(a, value, [lost(a, v, p != -q) for v, p, q in ends])
    # Infinity minus infinity can be any number.
    return widen(a, value, value.lo != value.lo, value.hi != value.hi)


def _subtract(a, x, y):
    return _add(a, x, _minus(y))


def _corners(a, fn, x, y):
    """A product or quotient has its extremes at the ends of both operands."""
    if a.jax:
        from jax import lax

        # XLA drops a missing number in a product with a false flag, and turns a
        # constant divisor into a factor that is rounded. With jax.vmap it does so
        # if only one operand has rows, so each one here depends on the other.
        def keep(other, v):
            return lax.optimization_barrier(a.where(other != other, nan, v))

        x, y = (monotone(partial(keep, w.lo), v) for v, w in ((x, y), (y, x)))
    ends = [x.lo] if x.lo is x.hi else x, [y.lo] if y.lo is y.hi else y
    ends = list(product(*ends))
    values = [fn(u, v) for u, v in ends]
    lo = reduce(a.xp.minimum, values)
    hi = lo if len(values) == 1 else reduce(a.xp.maximum, values)
    result = widen(a, Signal(lo, hi), lo != lo, hi != hi)
    if a.jax:
        nonzero = [(u != 0) & (v != 0) for u, v in ends]
        result = open_lost(a, result, [*map(partial(lost, a), values, nonzero)])
    return result


def _divide(a, x, y):
    large = 1 / np.finfo(np.float64).tiny

    def divide(u, v):
        # A live quotient of two numbers is missing if it is too large.
        value = a.xp.divide(u, v)
        return a.where((a.xp.abs(value) >= large) & a.xp.isfinite(u), nan, value)

    return widen(a, _corners(a, divide, x, y), (y.lo <= 0) & (y.hi >= 0))


def _pointwise(a):
    """Map each operator to a function from the sets of its operands to a set."""
    order, at_least = partial(_order, operator.gt, a), partial(_at_least, a)
    equal, subtract = partial(_equal, a), partial(_subtract, a)
    return {
        "not": _negate,
        "and": partial(monotone, operator.and_),
        "or": partial(monotone, operator.or_),
        "gt": order,
        "ge": at_least,
        "lt": lambda x, y: order(y, x),
        "le": lambda x, y: at_least(y, x),
        "eq": equal,
        "ne": lambda x, y: _negate(equal(x, y)),
        "neg": _minus,
        "abs": lambda x: monotone(a.xp.maximum, x, _minus(x)),
        "add": partial(_add, a),
        "sub": subtract,
        "margin_above": subtract,
        "margin_below": lambda x, limit: subtract(limit, x),
        "mul": partial(_corners, a, a.xp.multiply),
        "truediv": partial(_divide, a),
    }


def _apply(a, clock, node, args, temp, kinds):
    op, params = node.expr.op, node.expr.params
    if op == "between":
        return _between(a, args, params, kinds)
    if op in ("minimum", "maximum"):
        return _ops.extreme(a, *args, op == "minimum", temp)
    if op == "on":
        _check_schedule(clock, params["schedule"])
        return args[0]
    return _remember(a, clock, op, params, args, temp)


def _remember(a, clock, op, params, args, temp):
    x, y = args[0], args[-1]
    if op == "held_for":
        width = params["d"] - params.get("eps", 0.0)
        return scan_ends(a, lambda v: _ops.held(a, v, clock, width), x)
    if op == "latch":
        keep = [_negate(y)] if len(args) == 2 else []
        return scan_ends(a, partial(_ops.latch, a), x, *keep)
    if op == "since":
        return scan_ends(a, partial(_ops.latch, a), y, x)
    if op == "until":
        return future(a, clock, x, y, **params)
    if op == "sustained_for":
        window = clock._window(params["d"], params["eps"], True)
        return _ops.fold(a, x, True, window)
    width = params.get("within", params.get("duration"))
    window = None if width is None else clock._window(width, params["eps"])
    minimum = op in ("always", "running_min", "window_min")
    return _ops.fold(a, x, minimum, window, temp)


def _check_grid(clock, times, label):
    host = getattr(clock, "_host", None)  # a JAX array has none
    if host is None or is_tensor(times) and times.device.type != "cpu":
        raise ValueError(f"{label} needs a prepared host schedule")
    if not np.array_equal(host, read_times(times).values):
        raise ValueError(f"{label} must match the evaluation grid")


def _check_schedule(clock, schedule):
    if hasattr(schedule, "times"):
        _check_grid(clock, schedule.times, ".on() schedule")
    elif schedule is not _symbolic_schedule:
        raise NotImplementedError(".on() needs a fixed schedule")


def _sampled(a, clock, node, readings, flag, stage=None):
    """Read the samples that a rule holds. Tell if the host knows them all."""
    _check_grid(clock, node.expr.params["times"], "sampled signal times")
    if readings.values.ndim > 1:
        raise TypeError(
            "a sampled signal has rows, and a live rule reads one row at each time. "
            "Give one number for each time, or use input_signal(name) for lanes"
        )
    return samples(a, readings, flag, _label(node), stage)


def _held(a, clock, nodes, readings, types):
    """Stage the arrays that the rules hold, at each call of a compiled JAX program.

    The program keeps a number. An array can change, so it is an input like a signal.
    """
    held = {}
    for key, node in nodes.items():
        op, params = node.expr.op, node.expr.params
        if op == "stage_protocol":
            table = params["table"]
            held[key] = (
                table if is_jax(table.params) else table.to(a.device, backend="jax")
            )
        elif op == "on":
            _check_schedule(clock, params["schedule"])
        elif op == "sampled":
            flag = types[key] == "b"
            held[key], _ = _sampled(a, clock, node, readings[key], flag, a.stage)
    return held


def _check_length(x, steps, label):
    """Refuse a short recording. Broadcasting would repeat its only reading."""
    if x.ndim and x.shape[-1] != steps:
        n = x.shape[-1]
        raise ValueError(
            f"{label} has {n} reading{'s' * (n != 1)} for {steps} times, "
            "pass a scalar for a constant"
        )


class _Graph:
    def __init__(self, a, clock, shape, signals, rules, types, held, temp=None):
        self.a, self.clock, self.shape, self.temp = a, clock, shape, temp
        self.signals, self.pointwise = signals, _pointwise(a)
        self.types, self.held = types, held
        self.bound = {id(k): v for k, v in signals.items() if not isinstance(k, str)}
        self.cache = {}
        self.uses = Counter()
        for node in rules.values():
            self._visit(node)

    def _visit(self, node):
        k = id(node)
        self.uses[k] += 1
        if self.uses[k] == 1:
            for child in getattr(node.expr, "operands", ()):
                self._visit(child)

    def __call__(self, node):
        k = id(node)
        if k not in self.cache:
            self.cache[k] = self._eval(node)
        self.uses[k] -= 1
        return self.cache[k] if self.uses[k] else self.cache.pop(k)

    def _samples(self, node):
        """Give the checked readings of a leaf, and tell if the host knows them all."""
        expr, flag = node.expr, self.types[id(node)] == "b"
        if id(node) in self.bound:
            _check_length(self.bound[id(node)], self.shape[1], "a bound signal")
            return self.bound[id(node)], False
        if expr.op == "constant":
            return constant(self.a, expr.params["value"], flag)
        if expr.op == "time":
            # A result can hand out this array, so it is a copy.
            return self.clock._times + 0.0, True
        if expr.op == "sampled":
            held = self.held[id(node)]
            if is_jax(held):
                return held, False
            return _sampled(self.a, self.clock, node, held, flag)
        name = expr.params["source"]
        _check_length(self.signals[name], self.shape[1], f"signal {name!r}")
        return self.signals[name], False

    def _eval(self, node):
        a, expr, kind = self.a, node.expr, self.types[id(node)]
        if id(node) in self.bound or expr is None or not expr.operands:
            x, known = self._samples(node)
            return read(a, x, self.shape, kind == "b", known)
        if expr.op in _PRESENCE:
            x, _ = self._samples(*expr.operands)
            x = a.xp.broadcast_to(x == x if expr.op == "is_set" else x != x, self.shape)
            return exact(x)
        args = [self(child) for child in expr.operands]
        kinds = [self.types[id(child)] for child in expr.operands]
        if expr.op in _NUMERIC:
            args = [
                as_number(a, x) if k == "b" else x
                for x, k in zip(args, kinds, strict=True)
            ]
        if expr.op == "stage_protocol":
            params = dict(expr.params)
            table = params.pop("table")
            # The table brings its own scan, so this package never imports it.
            table = self.held.get(id(node), table)
            return table._scan_protocol(a, args, **params)
        if expr.op == "prev":
            first, known = constant(a, expr.params["initial"], kind == "b")
            first = read(a, first, (len(args[0].lo), 1), kind == "b", known)
            return _ops.previous(a, *args, first)
        if expr.op in self.pointwise:
            value = self.pointwise[expr.op](*args)
            whole = kind == "i" and expr.op in ("add", "sub", "mul")
            return open_large(a, value) if whole else value
        return _apply(a, self.clock, node, args, self.temp, kinds)


def _stage_signals(a, signals, readings, types):
    """Check each signal against its declared type and put it on the device."""
    result = {}
    for key, raw in signals.items():
        label = f"signal {key!r}" if isinstance(key, str) else "a bound signal"
        key_in_rule = key if isinstance(key, str) else id(key)
        if key_in_rule in readings:
            flag = types[key_in_rule] == "b"
            result[key], _ = samples(a, readings[key_in_rule], flag, label)
        elif array_kind(raw := storage(raw)) == "numpy":
            # No rule reads it, but it can have the number of lanes.
            result[key] = np.full(np.shape(raw), nan)
        else:
            result[key] = raw
    return result


def storage(x):
    """Give the array of a signal."""
    return x.values if isinstance(x, Readings) else getattr(x, "codes", x)


def _active_flags(raw):
    """Check the active mask. A missing or unclear flag must not select evidence."""
    if array_kind(raw) != "numpy":
        if "bool" not in str(raw.dtype):
            raise ValueError("active must be a Boolean array on PyTorch and JAX")
        return raw
    x = gate(raw, "active").values
    if not ((x == 0) | (x == 1)).all():
        raise ValueError(
            "active must hold True or False for each time, or the numbers 1 and 0, "
            "without a missing or masked value"
        )
    return x == 1


def _reductions(rules, aggregation):
    if isinstance(aggregation, Mapping):
        if aggregation.keys() - rules.keys():
            raise ValueError("aggregation names unknown rules")
        reductions = {k: aggregation.get(k, "all") for k in rules}
    else:
        reductions = dict.fromkeys(rules, aggregation)
    if any(x not in ("all", "final") for x in reductions.values()):
        raise ValueError("aggregation must be 'all' or 'final'")
    return reductions


def evaluate_batch(
    specs,
    signals,
    times,
    *,
    active=None,
    aggregation="all",
    mode="exact",
    temperature=0.1,
    xp=None,
    backend=None,
    device=None,
):
    """Check rules on finished recordings, as NumPy, PyTorch or JAX arrays.

    Give one rule, which gets the name "rule", or a mapping from names to rules.
    A signal has shape (time,) or (batch, time) with one reading for each time.
    One row applies to the whole batch, and a scalar applies at every time.
    Times are finite, increasing seconds, once each. Other times raise ValueError,
    or make each value unknown if they are a JAX array or on an accelerator. A clock
    from prepare_clock() must be unchanged. After you transform a batch, prepare its
    clock again from the original timestamps, before any rounding.

    The active mask holds True or False and selects ticks for aggregation without
    deleting samples from the history. The aggregation "all" reads every active
    tick, and "final" the last one. Use "final" for a rule that is false until an
    event occurs, such as eventually or sequence. A mapping selects it for each rule.
    A rule that contains until takes no mask and raises ValueError, because until would
    look past the end of a shorter recording.

    On PyTorch and JAX, verdicts are int8 (pass=1, fail=0, unknown=-1) and rule
    names are indices. result.to_host() copies them to NumPy.

    A live rule counts each nonzero number as true in &, |, ~, latch, held_for,
    sequence and always. Here a number in one of them raises TypeError.

    A batch calculates in 64-bit floats. A reading or a time of an unsupported type,
    such as Fraction or an extended-precision longdouble, raises TypeError. A limit,
    another constant and the initial value of prev() are one bool, int or float, or a
    np.bool_, np.int64 or np.float64. Pass a signal for a limit that differs by lane or
    time. A signal of flags is declared with dtype=bool and holds only flags.

    A live integer is exact, so an integer input of 2**53 or more raises ValueError, or
    is unknown on a device. An integer result of this size, as in x * x + 1 > x * x, is
    unknown, because a float may round it, also after a later step makes it small again.
    JAX replaces a number nearer to zero than 2.2e-308 by zero, so there a verdict that
    depends on such a number is unknown.

    Smooth values are development diagnostics. All decisions use exact logic.
    Empty traces and empty rule sets cannot pass.
    """
    if mode not in ("exact", "smooth"):
        raise ValueError("mode must be 'exact' or 'smooth'")
    if mode == "smooth" and (not isfinite(temperature) or temperature <= 0):
        raise ValueError("temperature must be finite and positive")
    rules = specs if isinstance(specs, Mapping) else {"rule": specs}
    if not isinstance(signals, Mapping):
        raise TypeError("signals must be a mapping of names to samples")
    if not all(isinstance(k, str) and k for k in rules):
        raise ValueError("rule names must be nonempty strings")
    types, nodes, readings = _node_types(rules, signals)
    if active is not None and any(node.expr.op == "until" for node in nodes.values()):
        raise ValueError(
            "a rule with until() takes no active mask, because until() would look past the "
            "end of a shorter recording. Check recordings of each length in their own call"
        )
    tables = [
        node.expr.params["table"]
        for node in nodes.values()
        if node.expr.op == "stage_protocol"
    ]
    if tables and (active is not None or mode != "exact"):
        raise ValueError("protocols require complete, unmasked traces in exact mode")
    reductions = _reductions(rules, aggregation)
    inputs = [
        *map(storage, signals.values()),
        *(table.params for table in tables),
        active,
        times._times if isinstance(times, Clock) else times,
    ]
    a = Arrays.infer(inputs, xp, backend=backend, device=device)
    signals = _stage_signals(a, signals, readings, types)
    if active is not None:
        active = _active_flags(active)
    temp = temperature if mode == "smooth" else None
    if a.jax:
        from ._jax import evaluate

        if not isinstance(times, Clock) and not is_jax(times):
            times = resolve_clock(a, times)
        inputs = tuple(x if is_jax(x) else a.array(x) for x in signals.values())
        if active is not None and not is_jax(active):
            active = a.array(active, a.boolean)
        return evaluate(
            tuple(rules.items()),
            tuple(signals),
            tuple(reductions.items()),
            temp,
            tuple(types.items()),
            inputs,
            times,
            active,
            _held(a, times, nodes, readings, types),
        )
    return _execute(a, rules, signals, times, active, reductions, temp, types, readings)


def _execute(a, rules, signals, times, active, reductions, temp, types, held):
    clock = resolve_clock(a, times)
    values = [*signals.values(), active]
    lanes = {s[0] for s in map(np.shape, values) if len(s) == 2 and s[0] != 1}
    if len(lanes) > 1:
        raise ValueError("signal arrays must agree on batch size")
    b = next(iter(lanes), 1)
    shape = b, len(clock._times)
    if active is None:
        mask = a.full(shape, True, a.boolean)
    else:
        _check_length(active, shape[1], "active")
        mask = a.xp.broadcast_to(a.array(active, a.boolean), shape)
    graph = partial(_Graph, a, clock, shape, signals, rules, types, held)
    signal = graph()
    smooth = graph(temp) if temp is not None else None
    with np.errstate(invalid="ignore", divide="ignore", over="ignore", under="ignore"):
        return summarize(
            a,
            tuple(rules),
            clock._times,
            mask,
            clock._valid,
            reductions,
            lambda k: signal(rules[k]),
            None if smooth is None else lambda k: smooth(rules[k]),
        )
