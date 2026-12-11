import numpy as np
import pytest

from retriever import Behavior
from retriever.rt.step import Masked, step_program
from retriever.sim import Binding


def _scalar(value):
    if isinstance(value, Masked):
        return value.data.item() if value.known.item() else None
    return value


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


@pytest.mark.parametrize(("op", "initial", "refused", "recovery", "advanced", "held"), [
    (lambda x, g: x.prev(0.), 1., 4., 7., 4., 1.),
    (lambda x, g: (x > 0).latch(g), 1., -1., -1., False, True),
    (lambda x, g: (x > 0).held_time(), -1., 1., 1., 1., 0.),
    (lambda x, g: (x > 0).held_for(1.), -1., 1., 1., True, False),
    (lambda x, g: x.captured_at(1.), 1., 4., 7., 4., 7.),
    (lambda x, g: (x > 0).accumulated_when(), -1., 1., -1., 1., 0.),
    (lambda x, g: x.last_when(g, initial=0.), 1., 4., 7., 4., 0.),
    (lambda x, g: x.scan(0., lambda a, t, dt, v: a + dt * v), 1., 4., 7., 11., 14.),
], ids=["prev", "latch-reset", "held-time", "held-for", "captured-at", "accumulated", "last-when", "scan"])
def test_refusal_memory_depends_on_declaration_and_known_leaves(op, initial, refused, recovery, advanced, held):
    times = np.array([0.])
    x = Behavior.sampled(times, [0.])
    gate = Behavior.sampled(times, [False]).on(x)
    observer, other = op(x, gate), op(x, gate)
    prog = step_program({"observer": observer, "other": other}, inputs={"x": x, "gate": gate},
                        schedule="tick", refusal_observers=[observer])
    state, _ = prog.step(prog.init(), 0., {"x": initial, "gate": False})
    for value, expected in ((refused, advanced), (None, held), (float("nan"), held)):
        refused_state = prog.refuse(state, 1., {"x": value, "gate": True})
        _, out = prog.step(refused_state, 2., {"x": recovery, "gate": False})
        assert out == {"observer": expected, "other": held}


def test_refuse_with_missing_reset_and_partly_known_input():
    x = Behavior.sampled([0.], [[1., 2.]])
    gate = Behavior.sampled([0.], [False]).on(x)
    lat = (x[0] > 0).latch(gate)
    prog = step_program(lat, inputs={"x": x, "gate": gate}, schedule="tick", refusal_observers=[lat])
    state, _ = prog.step(prog.init(), 0., {"x": [1., 2.], "gate": False})
    for row in ({"x": [-1., 2.], "gate": None}, {"x": np.ma.array([-1., 2.], mask=[0, 1]), "gate": True}):
        refused = prog.refuse(state, 1., row)
        _, out = prog.step(refused, 2., {"x": [-1., 2.], "gate": False})
        assert out is True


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
                           refusal_observers=[start_edge, arm_latch, start_window, clock_only])
    state, _ = program.step(program.init(), .16, {"s/start": False, "s/speed": 4., "s/ack": False})
    refused = program.refuse(state, .20, {"s/start": True, "s/speed": None, "s/ack": True})
    assert refused.t == .16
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
    from retriever.rt.step import StepInputError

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
        for t in (0., -1., float("inf"), float("nan")):
            with pytest.raises(ValueError):
                advance(state, t, {"x": True, "y": None})
    _, out = prog.step(state, 1., {"x": True, "y": False})
    assert out is False


def test_admission_before_a_refused_time_does_not_read_the_future():
    x = Behavior.sampled([0.], [0.])
    observed = x.prev()
    prog = step_program(observed, inputs={"x": x}, schedule="tick", refusal_observers=[observed])
    state, _ = prog.step(prog.init(), 0., {"x": 1.})
    state = prog.refuse(state, 1., {"x": 2.})
    state = prog.refuse(state, 3., {"x": 4.})
    state, out = prog.step(state, 2., {"x": 3.})
    assert out == 2.
    _, out = prog.step(state, 3., {"x": 3.})
    assert out == 3.


def test_step_batch_reports_refusal_is_unsupported():
    pytest.importorskip("torch")
    x = Behavior.sampled([0.], [False])
    prev = x.prev(False)
    prog = step_program(prev, schedule="tick", backend="torch", refusal_observers=[prev])
    with pytest.raises(ValueError, match="refusal_observers.*not supported"):
        prog.step_batch(None, 0., {}, row_ids=[0])
