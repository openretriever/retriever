import operator
import pickle
from copy import copy, deepcopy
from random import Random
from types import MappingProxyType

import numpy as np
import pytest

from retriever import Behavior, event_stream
from retriever.rt.step import Masked, StepCompileError, StepInputError, StepInputTypeError, step_program
from retriever.sim import Binding
from retriever.sim.clock import frozen_after_reset, window_start


def _scalar(value):
    if isinstance(value, Masked):
        return value.data.item() if value.known.item() else None
    return value


@pytest.mark.parametrize("backend", ["numpy", "torch"])
def test_refused_missing_sample_ends_hold(backend):
    if backend == "torch":
        pytest.importorskip("torch")
    c = Behavior.sampled([0.], [True])
    outputs = dict(held=c.held_for(.02, eps=1e-9), duration=c.held_time(), latched=c.latch())
    prog = step_program(outputs, inputs={"c": c}, schedule="tick", backend=backend,
                        refusal_observers=outputs.values())
    ordinary, _ = prog.step(prog.init(), 0., {"c": True})
    refused = prog.refuse(ordinary, .01, {"c": None})
    ordinary, _ = prog.step(ordinary, .01, {"c": None})
    for t, duration in ((.02, 0.), (.03, .01)):
        ordinary, expected = prog.step(ordinary, t, {"c": True})
        refused, actual = prog.step(refused, t, {"c": True})
        assert {name: _scalar(value) for name, value in actual.items()} == {
            name: _scalar(value) for name, value in expected.items()
        }
        assert _scalar(actual["held"]) is False
        assert _scalar(actual["duration"]) == pytest.approx(duration)
        assert _scalar(actual["latched"]) is True


@pytest.mark.parametrize("backend", ["numpy", "torch"])
def test_refuse_evaluates_clock_only_pulse(backend):
    if backend == "torch":
        pytest.importorskip("torch")
    x = Behavior.sampled([0.], [False])
    y = Behavior.sampled([0.], [False]).on(x)
    clock = Behavior.time().on(x)
    pulse = ((clock >= 1.) & (clock < 2.)).held_for(0.)
    gate = (x | y) & ~pulse
    hold, elapsed = gate.held_for(1.), gate.accumulated_when()
    prog = step_program(dict(hold=hold, elapsed=elapsed), inputs={"x": x, "y": y},
                        schedule="tick", backend=backend, refusal_observers=[hold, elapsed])
    state, _ = prog.step(prog.init(), 0., {"x": False, "y": False})
    missing = {"x": True, "y": None}
    ordinary, _ = prog.step(state, 1., missing)
    refused = prog.refuse(state, 1., missing)
    assert refused.slots[0] is not state.slots[0]  # pulse
    for x_next, duration in ((True, 1.), (False, 0.)):
        row = {"x": x_next, "y": False}
        for incoming in (ordinary, refused):
            _, out = prog.step(incoming, 2., row)
            assert {name: _scalar(value) for name, value in out.items()} == {
                "hold": False, "elapsed": duration,
            }


@pytest.mark.parametrize("consecutive", [False, True], ids=["single", "consecutive"])
def test_refuse_advances_window_reset(consecutive):
    x = Behavior.sampled([0.], [False])
    reset = window_start(x, ticks=[1., 3.])
    latch = x.latch(reset)
    prog = step_program(latch, inputs={"x": x}, schedule="tick", refusal_observers=[latch])
    admitted, _ = prog.step(prog.init(), 0., {"x": True})
    admitted, _ = prog.step(admitted, .5, {"x": False})
    ordinary = refused = admitted
    if consecutive:
        ordinary, _ = prog.step(ordinary, 2., {"x": True})
        refused = prog.refuse(refused, 2., {"x": True})
    t = 2.5 if consecutive else 2.
    missing = {"x": None}
    ordinary, out = prog.step(ordinary, t, missing)
    assert out is consecutive  # The reset fires once, at the first row in the window.
    refused = prog.refuse(refused, t, missing)
    for state in (ordinary, refused):
        assert prog.step(state, 4., {"x": False})[1] is consecutive


@pytest.mark.parametrize("recovery_time", [2., 3.], ids=["same-time", "later"])
def test_consecutive_refusals_advance_clock_dependency(recovery_time):
    x = Behavior.sampled([0.], [False])
    y = Behavior.sampled([0.], [False]).on(x)
    late = (Behavior.time().on(x) >= 1.).prev(False)
    gate = (x | y) & ~late
    outputs = dict(hold=gate.held_for(1.), timer=gate.accumulated_when(),
                   count=gate.scan(0, lambda acc, t, dt, v: acc + int(bool(v))))
    prog = step_program(outputs, {"x": x, "y": y}, schedule="tick",
                        refusal_observers=outputs.values())
    ordinary, _ = prog.step(prog.init(), 0., {"x": False, "y": False})
    refused = ordinary
    observer_slots = [prog._nodes[i].slot for i in prog._out_index]
    row = {"x": True, "y": None}
    for t in (1., 2.):
        ordinary, expected = prog.step(ordinary, t, row)
        refused = prog.refuse(refused, t, row)
        assert [refused.slots[i][-1].d.item() for i in observer_slots] == list(expected.values())

    recovery = {"x": True, "y": False}
    expected = {"hold": False, "timer": 1., "count": 1}
    assert prog.step(ordinary, 3., recovery)[1] == expected
    assert prog.step(refused, recovery_time, recovery)[1] == expected


def test_logged_fold_dependency_only_reduces_new_events_on_refusal():
    calls = 0

    def add(acc, value):
        nonlocal calls
        calls += 1
        return acc + value

    x = Behavior.sampled([0.], [0.])
    ticks = range(1, 2001)
    log = event_stream([(t, 1) for t in ticks]).fold(0, add).on(x)
    observer = (x.default(0.) + log).prev()
    prog = step_program(observer, {"x": x}, schedule="tick", refusal_observers=[observer])
    seed, _ = prog.step(prog.init(), 0., {"x": 0.})
    ordinary = refused = seed
    row = {"x": None}
    for t in ticks:
        ordinary, _ = prog.step(ordinary, t, row)
    assert calls == len(ticks)
    calls = 0
    for t in ticks:
        refused = prog.refuse(refused, t, row)
    assert calls == len(ticks)
    assert prog.step(refused, 2000., {"x": 0.})[1] == 2000.
    assert calls == len(ticks)


@pytest.mark.parametrize("backend", ["numpy", "torch"])
def test_refuse_advances_clock_read_by_stateless_observer(backend):
    if backend == "torch":
        pytest.importorskip("torch")
    x = Behavior.sampled([0.], [0.])
    clock = Behavior.time().on(x).prev(-1.)
    observer = x.prev(0.).default(0.) + clock
    prog = step_program(observer, {"x": x}, schedule="tick", backend=backend,
                        refusal_observers=[observer])
    state, _ = prog.step(prog.init(), 0., {"x": 0.})
    ordinary, _ = prog.step(state, 1., {"x": None})
    refused = prog.refuse(state, 1., {"x": None})
    slot = prog._nodes[prog._ids[id(clock)]].slot
    assert refused.slots[slot] is not state.slots[slot]
    for incoming in (ordinary, refused):
        _, out = prog.step(incoming, 2., {"x": 7.})
        assert _scalar(out) == 1.


@pytest.mark.parametrize("backend", ["numpy", "torch"])
def test_same_time_retry_reuses_positional_delay_output(backend):
    if backend == "torch":
        pytest.importorskip("torch")
    x = Behavior.sampled([0.], [False])
    clock = (Behavior.time().on(x) >= 1.).prev(False)
    observer = (x.default(False) & ~clock).latch()
    prog = step_program(dict(clock=clock, observer=observer), {"x": x}, schedule="tick",
                        backend=backend, refusal_observers=[observer])
    state, _ = prog.step(prog.init(), 0., {"x": False})
    refused = prog.refuse(state, 1., {"x": None})
    for incoming in (state, refused):
        _, out = prog.step(incoming, 1., {"x": True})
        assert {name: _scalar(value) for name, value in out.items()} == {
            "clock": False, "observer": True,
        }


@pytest.mark.parametrize("kind", ["scan", "elapsed", "log"])
def test_same_time_retry_keeps_inputless_memory_slot(kind):
    calls = []

    def add(acc, value):
        calls.append(value)
        return acc + value

    x = Behavior.sampled([0.], [0.])
    time = Behavior.time().on(x)
    if kind == "scan":
        memory = time.scan(0, lambda acc, t, dt, value: add(acc, 1))
    elif kind == "elapsed":
        memory = (time >= 0.).accumulated_when()
    else:
        memory = event_stream([(1., 1)]).fold(0, add)
    observer = (x.default(0.) + memory.on(x)).prev(0.)
    prog = step_program(dict(memory=memory, observer=observer), {"x": x}, schedule="tick",
                        refusal_observers=[observer])
    state, _ = prog.step(prog.init(), 0., {"x": 0.})
    _, expected = prog.step(state, 1., {"x": 7.})
    refused = prog.refuse(state, 1., {"x": None})
    calls_before_retry = len(calls)
    admitted, out = prog.step(refused, 1., {"x": 7.})
    assert len(calls) == calls_before_retry
    assert out["memory"] == out["observer"] == expected["memory"]
    slot = prog._nodes[prog._ids[id(memory)]].slot
    assert admitted.slots[slot] is refused.slots[slot]
    assert len(admitted.slots) == prog._n_slots


@pytest.mark.parametrize("event_schedule", [False, True], ids=["sample-schedule", "event-schedule"])
def test_same_time_retry_reuses_scan_with_input_schedule(event_schedule):
    x = Behavior.sampled([0.], [False])
    clock = Behavior.time().on(x.rising() if event_schedule else x)
    memory = clock.scan(0., lambda acc, t, dt, value: acc + value)
    observer = memory + x.prev(False).default(False)
    prog = step_program(dict(clock=memory, observer=observer), {"x": x}, schedule="tick",
                        refusal_observers=[observer])
    ordinary, _ = prog.step(prog.init(), 1., {"x": False})
    retried = prog.refuse(ordinary, 2., {"x": None})
    for t in (2., 3.):
        ordinary, expected = prog.step(ordinary, t, {"x": True})
        retried, out = prog.step(retried, t, {"x": True})
        assert out == expected, f"t={t}"


@pytest.mark.parametrize(("seed", "event_schedule"), [
    *((seed, False) for seed in range(8)),
    pytest.param(0, True, id="event-schedule"),
])
def test_inputless_observer_memory_matches_single_tick_history(seed, event_schedule):
    rng = Random(seed)
    x = Behavior.sampled([0.], [0.])
    time = Behavior.time().on(x)
    memory = dict(
        previous=time.prev(-1.),
        count=time.scan(0, lambda acc, t, dt, v: acc + 1),
        elapsed=(time >= 3.).accumulated_when(),
        log=event_stream([(i, rng.randint(1, 5)) for i in range(1, 100)]).fold(0, operator.add).on(x),
    )
    if event_schedule:
        event_time = Behavior.time().on((x > 0).rising())
        memory["event_count"] = event_time.scan(0, lambda acc, t, dt, v: acc + 1)
    observer = x.prev(0.).default(0.) + sum(memory.values())
    prog = step_program(dict(observer=observer, **memory), {"x": x}, schedule="tick",
                        refusal_observers=[observer])
    ordinary = refused = prog.init()
    t = 0.
    for _ in range(60):
        t += rng.choice((.25, .5, 1.))
        action = rng.choice(("admit", "refuse", "retry"))
        if action != "admit":
            refused = prog.refuse(refused, t, {"x": None})
        row = {"x": None if action == "refuse" else rng.randint(-5, 5)}
        ordinary, expected = prog.step(ordinary, t, row)
        admitted, out = prog.step(refused, t, row)
        assert {name: out[name] for name in memory} == {name: expected[name] for name in memory}, (
            f"seed={seed}, t={t}, action={action}"
        )
        if action != "refuse":
            refused = admitted


@pytest.mark.parametrize("seed", range(8))
def test_refused_missing_rows_match_ordinary_observer_steps(seed):
    rng = Random(seed)
    x = Behavior.sampled([0.], [True])
    reset = Behavior.sampled([0.], [False]).on(x)
    clock = Behavior.time().on(x)
    pulse = ((clock >= .1) & (clock < .4)).held_for(0.)
    late = (clock >= .1).prev(False)
    log = event_stream([(i / 100, 1) for i in range(1, 61)]).fold(0, operator.add).on(x)
    outputs = dict(
        held=x.held_for(.03, eps=1e-9),
        duration=x.held_time(),
        pulse_gated_time=((x | reset) & ~pulse).accumulated_when(),
        latched=x.latch(reset),
        edge=x & ~x.prev(False),
        rising_count=x.rising().fold(0, operator.add),
        previous=x.prev(False),
        last=x.last_when(reset, initial=False),
        window_start=Behavior.time().on(x).last_when(x),
        frozen=frozen_after_reset(x, .10).value,
        logged_count=((x.default(False) & ~late) + log).prev(),
    )
    prog = step_program(outputs, inputs={"x": x, "reset": reset}, schedule="tick",
                        refusal_observers=outputs.values())
    ordinary = refused = prog.init()
    t = 0.
    streak = rng.randint(2, 20)
    for tick in range(60):
        t += rng.choice((.005, .01, .02))
        row = {name: rng.choice((True, False, None)) for name in ("x", "reset")}
        if tick < streak:
            row[rng.choice(("x", "reset"))] = None
        ordinary, expected = prog.step(ordinary, t, row)
        if tick < streak:
            refused = prog.refuse(refused, t, row)
        else:
            refused, actual = prog.step(refused, t, row)
            assert actual == expected, f"seed={seed}, tick={tick}, t={t}"


@pytest.mark.parametrize("backend", ["numpy", "torch"])
def test_strict_refusal_matches_observer_step_with_missing_value(backend):
    if backend == "torch":
        pytest.importorskip("torch")
    x = Behavior.sampled([0.], [True])
    signal = Behavior.sampled([0.], [False])
    outputs = {"previous": x.prev(), "edge": signal & ~signal.prev(False)}
    program = step_program(outputs, {"x": x, "signal": signal}, schedule="tick",
                           backend=backend, strict_inputs=True, refusal_observers=outputs.values())
    before, _ = program.step(program.init(), 0., {"x": True, "signal": False})
    invalid = {"x": "true", "signal": True}
    with pytest.raises(StepInputTypeError) as error:
        program.step(before, 1., invalid)
    assert set(error.value.invalid) == {"x"}

    ordinary, _ = program.step(before, 1., {"x": None, "signal": True})
    refused = program.refuse(before, 1., invalid)
    next_row = {"x": True, "signal": True}
    _, expected = program.step(ordinary, 2., next_row)
    _, actual = program.step(refused, 2., next_row)
    assert {name: _scalar(value) for name, value in actual.items()} == {
        name: _scalar(value) for name, value in expected.items()
    } == {
        "previous": None, "edge": False,
    }
    _, corrected = program.step(refused, 1., next_row)
    assert {name: _scalar(value) for name, value in corrected.items()} == {
        "previous": True, "edge": False,
    }


@pytest.mark.parametrize("backend", ["numpy", "torch"])
def test_refuse_consumes_only_the_start_edge(backend):
    if backend == "torch":
        pytest.importorskip("torch")
    sim = Binding.from_series([], {"s/start": np.array([], dtype=bool), "s/speed": []})
    start, speed = (sim.value("s", name) for name in ("start", "speed"))
    edge = start & ~start.prev(False)
    due = Behavior.time().on(speed) >= .02
    program = step_program({"edge": edge, "timeout": due & ~due.prev()},
                           schedule="tick", backend=backend, refusal_observers=[edge])
    before, _ = program.step(program.init(), 0., {"s/start": False, "s/speed": 4.})
    refused = program.refuse(before, .02, {"s/start": True, "s/speed": None})
    assert refused is not before
    assert refused.t == before.t == 0.
    row = {"s/start": True, "s/speed": 4.}
    _, recovered = program.step(refused, .04, row)
    assert tuple(map(_scalar, recovered.values())) == (False, True)
    _, untouched = program.step(before, .04, row)
    assert tuple(map(_scalar, untouched.values())) == (True, True)


@pytest.mark.parametrize("backend", ["numpy", "torch"])
@pytest.mark.parametrize(("op", "initial", "refused", "recovery", "advanced", "held"), [
    (lambda x, g: x.prev(0.), 1., 4., 7., 4., 1.),
    (lambda x, g: (x > 0).latch(g), 1., -1., -1., False, True),
    (lambda x, g: (x > 0).held_time(), -1., 1., 1., 1., 0.),
    (lambda x, g: (x > 0).held_for(1.), -1., 1., 1., True, False),
    (lambda x, g: x.captured_at(1.), 1., 4., 7., 4., 7.),
    (lambda x, g: (x > 0).accumulated_when(), -1., 1., -1., 1., 0.),
    (lambda x, g: x.last_when(g, initial=0.), 1., 4., 7., 4., 0.),
    (lambda x, g: x.scan(0., lambda a, t, dt, v: a + dt * (0. if v is None else v)),
     1., 4., 7., 11., 14.),
    (lambda x, g: (x > 0).rising().fold(0, operator.add), -1., 4., -1., 1, 0),
    (lambda x, g: x.frozen_after(1.), 1., 4., 7., 4., 1.),
], ids=["prev", "latch-reset", "held-time", "held-for", "captured-at", "accumulated",
        "last-when", "scan", "rising-fold", "frozen-after"])
def test_refusal_memory_depends_on_declaration_and_ordinary_step_rule(
    backend, op, initial, refused, recovery, advanced, held,
):
    times = np.array([0.])
    x = Behavior.sampled(times, [0.])
    gate = Behavior.sampled(times, [False]).on(x)
    observer, other = op(x, gate), op(x, gate)
    if backend == "torch":
        pytest.importorskip("torch")
        if observer.expr.op in {"last_when", "scan"}:
            pytest.skip("last_when and scan are NumPy-only")
    prog = step_program({"observer": observer, "other": other}, inputs={"x": x, "gate": gate},
                        schedule="tick", backend=backend, refusal_observers=[observer])
    state, _ = prog.step(prog.init(), 0., {"x": initial, "gate": False})
    recovery_row = {"x": recovery, "gate": False}
    for value in (refused, None, float("nan")):
        row = {"x": value, "gate": True}
        if value == refused:
            expected = advanced
        else:
            ordinary, _ = prog.step(state, 1., row)
            _, ordinary_out = prog.step(ordinary, 2., recovery_row)
            expected = _scalar(ordinary_out["observer"])
        refused_state = prog.refuse(state, 1., row)
        _, out = prog.step(refused_state, 2., recovery_row)
        assert {name: _scalar(value) for name, value in out.items()} == {"observer": expected, "other": held}


def test_refuse_with_missing_reset_and_partly_known_input():
    x = Behavior.sampled([0.], [[1., 2.]])
    gate = Behavior.sampled([0.], [False]).on(x)
    lat = (x[0] > 0).latch(gate)
    prog = step_program(lat, inputs={"x": x, "gate": gate}, schedule="tick", refusal_observers=[lat])
    state, _ = prog.step(prog.init(), 0., {"x": [1., 2.], "gate": False})
    for row, expected in (
        ({"x": [-1., 2.], "gate": None}, True),
        ({"x": np.ma.array([-1., 2.], mask=[0, 1]), "gate": True}, False),
    ):
        refused = prog.refuse(state, 1., row)
        _, out = prog.step(refused, 2., {"x": [-1., 2.], "gate": False})
        assert out is expected


@pytest.mark.parametrize("op", ["scan", "rising-fold"])
def test_refuse_accepts_immutable_mapping_accumulator(op):
    initial = MappingProxyType({"count": 0})
    if op == "scan":
        x = Behavior.sampled([0.], [1.])
        observer = x.scan(initial, lambda acc, t, dt, value:
                          MappingProxyType({"count": acc["count"] + int(value is not None)}))
        seed, missing = 1., None
    else:
        x = Behavior.sampled([0.], [[0., 0.]])
        observer = (x[0] > 0).rising().fold(
            initial, lambda acc, _: MappingProxyType({"count": acc["count"] + 1}))
        seed, missing = [0., 0.], np.ma.array([1., 0.], mask=[False, True])
    prog = step_program(observer, inputs={"x": x}, schedule="tick", refusal_observers=[observer])
    state, _ = prog.step(prog.init(), 0., {"x": seed})
    row = {"x": missing}
    _, ordinary = prog.step(state, 1., row)
    assert ordinary == {"count": 1}
    refused = prog.refuse(state, 1., row)
    _, out = prog.step(refused, 2., row)
    assert out == ordinary


def test_refuse_passes_scan_accumulator_by_identity():
    sentinel = object()
    x = Behavior.sampled([0.], [1.])

    def scan(acc, t, dt, value):
        if value is not None:
            return sentinel
        if acc is sentinel:
            return 7
        return 8

    observer = x.scan(sentinel, scan)
    prog = step_program(observer, inputs={"x": x}, schedule="tick", refusal_observers=[observer])
    state, _ = prog.step(prog.init(), 0., {"x": 1.})
    row = {"x": None}
    _, ordinary = prog.step(state, 1., row)
    assert ordinary == 7
    refused = prog.refuse(state, 1., row)
    assert refused.slots[0][1] == ordinary


@pytest.mark.parametrize("retry", [.20, .22], ids=["same-time", "after-deadline"])
def test_refuse_station_observers_leave_ack_dwell_and_deadline_pending(retry):
    sim = Binding.from_series([0.], {"s/start": [False], "s/speed": [0.], "s/ack": [False]})
    start, speed, ack = (sim.value("s", name) for name in ("start", "speed", "ack"))
    start_edge = start & ~start.prev(False)
    arm_latch = start_edge.latch()
    start_window = Behavior.time().on(start).last_when(start_edge)
    ack_edge = ack & ~ack.prev(False)
    dwell = (speed > 3.).held_for(.05)
    due = Behavior.time().on(speed) >= .20
    pulse = due & ~due.prev(False)
    clock_only = (Behavior.time().on([0., .20]) >= .20).prev(False)
    outputs = dict(start=start_edge, arm=arm_latch, since=start_window,
                   ack=ack_edge, dwell=dwell, pulse=pulse, clock_only=clock_only)
    program = step_program(outputs, schedule="tick",
                           refusal_observers=[start_edge, arm_latch, start_window])
    state, _ = program.step(program.init(), .16, {"s/start": False, "s/speed": 4., "s/ack": False})
    refused = program.refuse(state, .20, {"s/start": True, "s/speed": None, "s/ack": True})
    assert refused.t == .16
    for memory in (dwell, clock_only):
        slot = program._nodes[program._ids[id(memory)]].slot
        assert refused.slots[slot] is state.slots[slot]
    _, out = program.step(refused, retry, {"s/start": True, "s/speed": 4., "s/ack": True})
    assert out == dict(start=False, arm=True, since=.20, ack=True, dwell=retry == .22,
                       pulse=True, clock_only=False)


@pytest.mark.parametrize(("t_refused", "t_retry", "had_started"), [
    (.0395, .04, False), (.04, .04, False), (.1995, .20, True)
], ids=["preglitch", "same-time-corrected-start", "ack-retry"])
def test_refuse_station_corrected_rows(t_refused, t_retry, had_started):
    start, ack = (Behavior.sampled([0.], [False]) for _ in range(2))
    speed = Behavior.sampled([0.], [1.])
    edge = start & ~start.prev(False)
    prog = step_program({"start": edge, "ack": ack & ~ack.prev(False), "speed": speed},
                        inputs={"start": start, "ack": ack, "speed": speed},
                        schedule="tick", refusal_observers=[edge])
    state, _ = prog.step(prog.init(), .02, dict(start=had_started, ack=False, speed=1.))
    state = prog.refuse(state, t_refused, dict(start=had_started, ack=had_started, speed=None))
    _, out = prog.step(state, t_retry, dict(start=True, ack=had_started, speed=4.))
    assert out == dict(start=not had_started, ack=had_started, speed=4.)


def test_refuse_validation_lists_missing_columns_before_running_either_operation():
    x = Behavior.sampled([0.], [False])
    y = Behavior.sampled([0.], [False])
    observed = x.prev(False)
    prog = step_program(observed | y, inputs={"x": x, "y": y}, schedule="tick", refusal_observers=[observed])
    state, _ = prog.step(prog.init(), 0., {"x": False, "y": False})
    for advance in (prog.step, prog.refuse):
        with pytest.raises(StepInputError) as missing:
            advance(state, 1., {})
        assert isinstance(missing.value, KeyError) and isinstance(missing.value, ValueError)
        assert missing.value.missing == ("x", "y")
        assert missing.value.args == ("step_program: no column for input 'x' at t=1.0; also missing 'y'",)
        with pytest.raises(StepInputError) as single:
            advance(state, 1., {"y": False})
        assert single.value.args == ("step_program: no column for input 'x' at t=1.0",)
        for t in (0., -1., float("inf"), float("nan")):
            with pytest.raises(ValueError):
                advance(state, t, {"x": True, "y": None})
    _, out = prog.step(state, 1., {"x": True, "y": False})
    assert out is False


@pytest.mark.parametrize("times", [[0., 1.], [0., .5, 1.]], ids=["off-schedule", "on-schedule"])
def test_refusal_observers_require_tick_schedule(times):
    x = Behavior.sampled(times, [0.] * len(times))
    observer = x.prev()
    with pytest.raises(StepCompileError, match='refusal_observers requires schedule="tick"'):
        step_program(observer, inputs={"x": x}, schedule="own", refusal_observers=[observer])


@pytest.mark.parametrize("case", ["unreachable", "memoryless", "clock-only"])
def test_refusal_observer_must_be_reachable_and_have_input_memory(case):
    x = Behavior.sampled([0.], [0.])
    observer = x.prev() if case == "unreachable" else x + 1
    if case == "clock-only":
        observer = Behavior.time().on([0., 1.]).prev()
    output = x if case == "unreachable" else observer
    with pytest.raises(StepCompileError, match=r"refusal_observers\[0\]"):
        step_program(output, inputs={"x": x}, schedule="tick", refusal_observers=[observer])


def test_schedule_only_observer_reaches_input_backed_rising_memory():
    x = Behavior.sampled([0.], [False])
    rises = x.rising()
    observer = Behavior.time().on(rises).scan(0., lambda acc, t, dt, value: acc + value)
    prog = step_program(observer, {"x": x}, schedule="tick", refusal_observers=[observer])
    state, _ = prog.step(prog.init(), 1., {"x": False})
    refused = prog.refuse(state, 2., {"x": None})
    _, out = prog.step(refused, 2., {"x": True})
    assert out == 3.


def test_refusals_and_admissions_reject_earlier_times():
    x = Behavior.sampled([0.], [0.])
    observed = x.prev()
    prog = step_program(observed, inputs={"x": x}, schedule="tick", refusal_observers=[observed])
    state, _ = prog.step(prog.init(), 0., {"x": 1.})
    state = prog.refuse(state, 1., {"x": 2.})
    state = prog.refuse(state, 3., {"x": 4.})
    for t in (2., 3.):
        with pytest.raises(ValueError, match="latest refused time"):
            prog.refuse(state, t, {"x": 8.})
    with pytest.raises(ValueError, match="latest refused time"):
        prog.step(state, 2., {"x": 8.})
    _, out = prog.step(state, 3., {"x": 3.})
    assert out == 4.


def test_many_refusals_keep_constant_state_size():
    x = Behavior.sampled([0.], [0.])
    observer = x.prev()
    program = step_program(observer, inputs={"x": x}, schedule="tick", refusal_observers=[observer])
    state, _ = program.step(program.init(), 0., {"x": 0.})
    first = program.refuse(state, 1., {"x": 1.})
    for t in range(1, 2001):
        state = program.refuse(state, t, {"x": float(t)})
    assert len(pickle.dumps(state)) <= len(pickle.dumps(first)) + 16
    assert program.step(state, 2000., {"x": 0.})[1] == 2000.


def test_refusal_time_is_tracked_even_without_an_observation():
    x = Behavior.sampled([0.], [0.])
    observer = x.prev()
    program = step_program(observer, inputs={"x": x}, schedule="tick", refusal_observers=[observer])
    state = program.refuse(program.init(), 2., {"x": None})
    with pytest.raises(ValueError, match="latest refused time"):
        program.step(state, 1., {"x": 1.})


def test_step_input_error_round_trips_through_pickle_and_copy():
    error = StepInputError(("x", "y"), t=1.5)
    for restored in (pickle.loads(pickle.dumps(error)), copy(error)):
        assert type(restored) is StepInputError
        assert restored.missing == error.missing
        assert restored.args == error.args


def test_batch_steps_allow_observers_but_refuse_disallows_batch_state():
    pytest.importorskip("torch")
    x = Behavior.sampled([0.], [False])
    prev = x.prev(False)
    prog = step_program(prev, inputs={"x": x}, schedule="tick", backend="torch", refusal_observers=[prev])
    state, out = prog.step_batch(None, 0., {"x": [True]}, row_ids=[0])
    assert _scalar(out) is False
    _, out = prog.step_batch(state, 1., {"x": [False]}, row_ids=[0])
    assert _scalar(out) is True
    with pytest.raises(TypeError, match="BatchState"):
        prog.refuse(state, 1., {"x": [False]})


@pytest.mark.parametrize("schedule", ["own", "tick"])
def test_refuse_requires_observers(schedule):
    program = step_program(Behavior.constant(1), schedule=schedule)
    with pytest.raises(ValueError, match=r"refuse\(\) needs refusal_observers"):
        program.refuse(program.init(), 1., {})


def test_step_input_error_with_no_missing_names():
    error = StepInputError((), t=0.)
    assert error.missing == ()
    assert error.args == ("step_program: missing inputs at t=0.0",)


def _pickle_round_trip(state):
    return pickle.loads(pickle.dumps(state))


@pytest.mark.parametrize("protocol", range(6))
@pytest.mark.parametrize("refused", [False, True], ids=["admitted", "refused"])
def test_refusal_state_round_trips_through_pickle_protocols(protocol, refused):
    x = Behavior.sampled([0.], [False])
    clock = (Behavior.time().on(x) >= 1.).rising().fold(0, operator.add).on(x)
    observer = x.rising().fold(0, operator.add).on(x) + clock
    prog = step_program(observer, {"x": x}, schedule="tick", refusal_observers=[observer])
    state, _ = prog.step(prog.init(), 0., {"x": False})
    if refused:
        state = prog.refuse(state, 1., {"x": None})
    restored = pickle.loads(pickle.dumps(state, protocol=protocol))
    _, out = prog.step(restored, 1., {"x": True})
    assert out == 2


@pytest.mark.parametrize("restore", [deepcopy, _pickle_round_trip], ids=["deepcopy", "pickle"])
@pytest.mark.parametrize("case", ["public", "callback", "rising"])
def test_refusal_clock_cache_survives_state_round_trip(restore, case):
    x = Behavior.sampled([0.], [0.])
    time = Behavior.time().on(x)
    if case == "rising":
        clock = (time >= 2.).rising()
        observer = (x.default(0.) + clock.fold(0, operator.add)).on(x).prev(0.)
    else:
        clock = (time >= 0.).accumulated_when()
        observer = (x.default(0.) + clock).prev(0.)
    outputs = dict(clock=clock, observer=observer)
    if case == "callback":
        outputs["outside"] = clock.scan(0., lambda acc, t, dt, v: acc + v)
    prog = step_program(outputs, {"x": x}, schedule="tick", refusal_observers=[observer])
    state, _ = prog.step(prog.init(), 0., {"x": 0.})
    refused = prog.refuse(state, 1., {"x": None})
    row = {"x": 7.}

    _, expected = prog.step(refused, 1., row)
    if case == "rising":
        assert expected["clock"] is False
    else:
        assert expected["clock"] == 1.
    if case == "callback":
        assert expected["outside"] == 1.
    _, actual = prog.step(restore(refused), 1., row)
    assert actual == expected
    assert type(actual["clock"]) is type(expected["clock"])


@pytest.mark.parametrize("restore", [deepcopy, _pickle_round_trip], ids=["deepcopy", "pickle"])
@pytest.mark.parametrize("phase", ["initial", "admitted", "refused", "refused-with-cache"])
def test_next_outputs_survive_state_round_trip(restore, phase):
    x = Behavior.sampled([0.], [False])
    observed = x.default(False)
    if phase == "refused-with-cache":
        clock = (Behavior.time().on(x) >= 1.).held_for(0.)
        observed = observed | clock
    observer = observed.latch()
    prog = step_program(dict(observer=observer, outside=x.prev(False)), {"x": x},
                        schedule="tick", refusal_observers=[observer])
    state = prog.init()
    if phase == "admitted":
        state, _ = prog.step(state, 0., {"x": False})
    elif phase in ("refused", "refused-with-cache"):
        state = prog.refuse(state, 1., {"x": None})

    restored = restore(state)
    for t, sample in ((1., True), (2., False)):
        state, expected = prog.step(state, t, {"x": sample})
        restored, actual = prog.step(restored, t, {"x": sample})
        assert actual == expected


def test_correction_moves_cached_clock_state_to_inferred_cuda_device():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    x = Behavior.sampled([0.], [0.])
    clock = Behavior.time().on(x).prev(-1.)
    observer = clock + x.prev(0.).default(0.)
    prog = step_program(dict(clock=clock, observer=observer), {"x": x},
                        schedule="tick", backend="torch", refusal_observers=[observer])
    refused = prog.refuse(prog.init(), 1., {"x": None})
    sample = torch.tensor(2., device="cuda", dtype=torch.float64)

    for start in (prog.init(), refused):
        state, out = prog.step(start, 1., {"x": sample})
        assert out["clock"].data.device == sample.device
        assert _scalar(out["clock"]) == -1.
        _, later = prog.step(state, 2., {"x": 3.})
        assert later["clock"].data.device == sample.device
        assert _scalar(later["clock"]) == 1.
