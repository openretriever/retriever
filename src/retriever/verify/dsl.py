# SPDX-License-Identifier: Apache-2.0
"""Author offline, exact stream checks with Retriever Behavior expressions."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from types import MappingProxyType

import numpy as np

from retriever.flow.types import Behavior, _holds_flags
from retriever.temporal import TruthArray, evaluate_batch, input_signal, prepare_clock
from retriever.temporal._array import Arrays, array_kind
from retriever.temporal._clock import Clock
from retriever.temporal._evaluator import storage
from retriever.temporal._expressions import trace_node as _expr
from retriever.temporal._gate import Readings, gate
from retriever.temporal._interval import samples

from ._report import CheckReport
from .table import CompiledSpecTable, Predicate, Stage, Task, Transition


def _flag(stream):
    if not isinstance(stream, Behavior) or not _holds_flags(stream):
        raise TypeError("use a Boolean stream or a comparison")
    return stream


def _name(value):
    if not isinstance(value, str) or not value or value != value.strip():
        raise ValueError("expected a nonempty name without surrounding spaces")
    return value


@dataclass(frozen=True)
class _Events:
    pulse: Behavior


class StageAutomaton:
    """Ordered guards and safety predicates on one heterogeneous task row."""

    def __init__(self, name):
        self.name = _name(name)
        self._columns = {}
        self._safety = []
        self._stages = []

    def predicate(self, name, stream, *, lo=None, hi=None):
        if _name(name) in self._columns:
            raise ValueError(f"duplicate predicate {name!r}")
        kind = {
            (False, False): "boolean",
            (True, False): "above",
            (False, True): "below",
            (True, True): "band",
        }[lo is not None, hi is not None]
        if kind == "boolean":
            _flag(stream)
        elif not isinstance(stream, Behavior) or _holds_flags(stream):
            raise TypeError("limits need a numeric stream")
        self._columns[name] = Predicate(name, kind, lo, hi), stream
        return self

    def watch(self, **guards):
        for name, stream in guards.items():
            self.predicate(name, stream)
        return self

    def safety(self, name, stream, *, lo=None, hi=None):
        self.predicate(name, stream, lo=lo, hi=hi)
        self._safety.append(name)
        return self

    def stage(self, name, *, robot_id=None, on=(), safety=(), accept=False, fail=False):
        if isinstance(on, Mapping):
            on = tuple(Transition(target, (guard,)) for guard, target in on.items())
        edges = tuple(on)
        if any(not isinstance(edge, Transition) for edge in edges):
            raise TypeError("use an ordered guard mapping or Transition objects")
        if robot_id is not None:
            _name(robot_id)
        self._stages.append(
            Stage(_name(name), edges, tuple(safety), accept, fail, robot_id)
        )
        return self

    def task(self):
        return Task(
            self.name,
            tuple(p for p, _ in self._columns.values()),
            tuple(replace(s, safety=(*self._safety, *s.safety)) for s in self._stages),
        )


def compile_spec_table(*machines, device=None, backend=None):
    """Compile one or more machines into the native task-indexed table."""
    if len(machines) == 1 and not isinstance(machines[0], StageAutomaton):
        machines = tuple(machines[0])
    if any(not isinstance(machine, StageAutomaton) for machine in machines):
        raise TypeError("compile_spec_table expects stage automata")
    return CompiledSpecTable.compile(
        [m.task() for m in machines], device=device, backend=backend
    )


def _protocol(machines, task_id, device, fused, backend):
    table = compile_spec_table(*machines, device=device, backend=backend)
    binary = tuple(p.kind == "boolean" for p, _ in machines[0]._columns.values())
    streams = tuple(s for _, s in machines[0]._columns.values())
    for machine in machines[1:]:
        if any(
            s is not base or (p.kind == "boolean") != flag
            for (p, s), base, flag in zip(
                machine._columns.values(), streams, binary, strict=True
            )
        ):
            raise ValueError("mixed tasks must bind the same streams and column types")
    if (len(machines) > 1) != (task_id is not None):
        raise ValueError("supply a task ID stream exactly when mixing tasks")
    if task_id is not None:
        if not isinstance(task_id, Behavior) or _holds_flags(task_id):
            raise TypeError("task IDs must be a numeric stream")
        streams = (*streams, task_id)
    return _expr(
        "stage_protocol",
        *streams,
        table=table,
        binary=binary,
        mixed=task_id is not None,
        fused=fused,
    )


@dataclass(frozen=True)
class _Backend:
    device: object
    backend: object
    flags: frozenset[str] = frozenset()

    def __call__(self, specs, signals, times, **kwargs):
        if kwargs.get("active") is not None:
            raise ValueError("canonical checks require complete, unmasked traces")
        if self.device is not None or self.backend is not None:
            target = Arrays.infer(
                map(storage, signals.values()),
                backend=self.backend,
                device=self.device,
            )

            # Validated host rows cross once at the adapter boundary. Resident
            # arrays are never moved implicitly between devices.
            def resident(name, value):
                if isinstance(value, TruthArray):
                    if array_kind(value.codes) == "numpy" and target.name != "numpy":
                        return TruthArray._wrap(
                            target.stage(value.codes, target.xp.int8)
                        )
                    return value
                if array_kind(storage(value)) != "numpy" or target.name == "numpy":
                    return value
                label = f"signal {name!r}"
                read = gate(value, label)
                x, _ = samples(target, read, name in self.flags, label, target.stage)
                return Readings(x, read.kinds)

            signals = {k: resident(k, value) for k, value in signals.items()}
            if not isinstance(times, Clock) and array_kind(times) == "numpy":
                times = prepare_clock(times, device=target.device, backend=target.name)
        return evaluate_batch(specs, signals, times, **kwargs)


class Checks:
    """Declare a single task's streams, all-tick requirements and terminal goals."""

    def __init__(self, name):
        self.name = _name(name)
        self._signals = {}
        self._rules = {}
        self._aggregation = {}
        self._owners = {}
        self._packs = {}

    def use(self, pack, *, prefix=None, **settings):
        """Build a pack in isolation and add its qualified checks atomically."""
        from .packs import CheckPack, _part

        if not isinstance(pack, CheckPack):
            raise TypeError(
                "expected a check pack, decorate its function with "
                "@packs.check_pack(name, version=1)"
            )
        scope = pack.name if prefix is None else _part(prefix)
        if scope in self._packs:
            raise ValueError(f"duplicate pack scope {scope!r}")
        child = Checks(scope)
        child._signals.update(self._signals)
        if pack.build(child, **settings) is not None or not child._rules:
            raise ValueError("a pack must declare checks and return None")

        def qualified(mapping):
            return {f"{scope}.{k}": v for k, v in mapping.items()}

        rules = qualified(child._rules)
        if rules.keys() & self._rules.keys():
            raise ValueError(f"duplicate check in pack {scope!r}")
        self._signals.update(child._signals)
        self._rules.update(rules)
        self._owners.update(qualified(child._owners))
        self._aggregation.update(qualified(child._aggregation))
        self._packs[scope] = pack.identity
        self._packs.update(qualified(child._packs))
        return self

    def signal(self, name, *, dtype=float):
        if np.dtype(dtype).kind not in "biuf":
            raise TypeError("expected a Boolean or real-valued signal")
        if _name(name) not in self._signals:
            self._signals[name] = input_signal(name, dtype=dtype)
        stream = self._signals[name]
        if stream.dtype != np.dtype(dtype):
            raise TypeError(f"inconsistent stream type for {name!r}")
        return stream

    def events(self, name):
        return _Events(self.signal(name, dtype=bool))

    def _add(self, name, stream, reduction, robot_id, stage):
        if _name(name) in self._rules:
            raise ValueError(f"duplicate check {name!r}")
        self._rules[name] = _flag(stream)
        self._aggregation[name] = reduction
        self._owners[name] = tuple(
            None if v is None else _name(v) for v in (robot_id, stage)
        )

    def require(self, name, stream, *, robot_id=None, stage=None):
        """Require the Boolean expression to hold at every recorded tick."""
        self._add(name, stream, "all", robot_id, stage)

    def goal(self, name, stream, *, robot_id=None, stage=None):
        """Require the expression to hold at the last recorded tick."""
        self._add(name, stream, "final", robot_id, stage)

    def suite(
        self, automaton=None, *, task_id=None, device=None, backend=None, fused=None
    ):
        """Freeze these rules, optionally with one or more stage machines."""

        if fused is not None and type(fused) is not bool:
            raise TypeError("fused must be Boolean or None")
        rules = self._rules.copy()
        if automaton is not None:
            machines = (
                (automaton,)
                if isinstance(automaton, StageAutomaton)
                else tuple(automaton)
            )
            if "protocol" in rules:
                raise ValueError("protocol is reserved for the stage table")
            protocol = _protocol(machines, task_id, device, fused, backend)
            if rules.keys() & set(protocol.expr.params["table"].rule_names):
                raise ValueError("stream and protocol check names must be distinct")
            rules["protocol"] = protocol
        elif task_id is not None:
            raise ValueError("a task selector needs a protocol")
        if not rules:
            raise ValueError("declare at least one requirement, goal or stage protocol")
        return CheckSuite(
            specs=MappingProxyType(rules),
            required_signals=tuple(self._signals),
            name=self.name,
            event_signals=frozenset(
                k for k, v in self._signals.items() if v.dtype.kind == "b"
            ),
            aggregation=MappingProxyType(self._aggregation.copy()),
            default_evaluator=_Backend(
                device,
                backend,
                frozenset(k for k, v in self._signals.items() if v.dtype.kind == "b"),
            ),
            rule_owners=MappingProxyType(self._owners.copy()),
            pack_versions=MappingProxyType(self._packs.copy()),
        )

    def evaluate(self, signals, times):
        """Check one batch on its existing array backend."""
        return self.suite().evaluate(signals, times)


@dataclass(frozen=True, eq=False)
class CheckSuite:
    """An immutable set of exact checks, reusable across batches."""

    specs: Mapping[str, Behavior]
    required_signals: tuple[str, ...]
    name: str
    event_signals: frozenset[str]
    aggregation: Mapping[str, str]
    default_evaluator: _Backend
    rule_owners: Mapping[str, tuple[str | None, str | None]]
    pack_versions: Mapping[str, str]

    def run(self, signals, times, *, allow_unknown=False, active=None, mode="exact"):
        """Evaluate on the input device. Missing observations cannot earn a pass."""
        if allow_unknown:
            raise ValueError("allow_unknown cannot be enabled for checks")
        if mode != "exact":
            raise ValueError("checks require exact mode")
        if not isinstance(signals, Mapping):
            raise TypeError("signals must be a mapping")
        missing = set(self.required_signals).difference(signals)
        if missing:
            raise ValueError(f"missing required signals: {sorted(missing)}")
        return self.default_evaluator(
            self.specs,
            {key: signals[key] for key in self.required_signals},
            times,
            aggregation=self.aggregation,
            active=active,
            mode=mode,
        )

    def evaluate(
        self, signals, times, *, include_traces=False, **options
    ) -> CheckReport:
        """Return host verdicts and the first confirmed violation per lane."""
        result = self.run(signals, times, **options)
        return CheckReport.from_result(result, self.rule_owners, include_traces)

    def evaluate_counts(self, signals, times, **options) -> dict[str, int]:
        """Transfer only the total number of passes, failures and unknowns."""
        return self.run(signals, times, **options).verdict_counts()
