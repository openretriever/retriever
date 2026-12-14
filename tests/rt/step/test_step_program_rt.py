"""Per-step evaluation (``retriever.rt.step``) against offline ``Behavior.at(t)``.

The parity tests build many expressions over random irregular traces with missing values (masked
elements, NaN, wholly missing rows), repeated times and resets, step them, and compare every
output at every distinct time with offline sampling: same missing elements, same shape and
dtype, equal known values. The negative controls show that the comparison can fail.
"""

import math
import os
import subprocess
import sys

import numpy as np
import numpy.ma as MA
import pytest

import retriever as rt
from retriever import Behavior
from retriever.flow._behavior_values import norm
from retriever.flow import StepFlow, StepInput
from retriever.rt._step import _numpy
from retriever.rt.step import Masked, StepCompileError, step_program



# ---------------------------------------------------------------------------
# Comparison
# ---------------------------------------------------------------------------


def same(a, b):
    """Strict equality of two public values under the NaN rule (NaN is missing)."""
    a, b = norm(a), norm(b)
    if a is None or b is None:
        return a is None and b is None
    a_arr, b_arr = isinstance(a, np.ndarray), isinstance(b, np.ndarray)
    if a_arr != b_arr:
        return False
    if not a_arr:
        # A numpy scalar equals the Python scalar of its value (offline folds hand host functions
        # schedule times as numpy floats); bool, int and float stay distinct.
        a = a.item() if isinstance(a, np.generic) else a
        b = b.item() if isinstance(b, np.generic) else b
        return type(a) is type(b) and a == b
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    ma, mb = MA.getmaskarray(a), MA.getmaskarray(b)
    if not np.array_equal(ma, mb):
        return False
    return bool(np.array_equal(np.asarray(MA.getdata(a))[~ma], np.asarray(MA.getdata(b))[~mb]))


@pytest.mark.parametrize("schedule", ["own", "tick"])
def test_select_compiles_string_phases_and_preserves_missing_control(schedule):
    times = [0.0, 1.0, 2.0]
    grant = Behavior.sampled(times, [False, True, None])
    reach = Behavior.sampled(times, [None, "reach", "reach"])
    wait = Behavior.sampled(times, ["wait", None, "wait"])
    phase = Behavior.select(grant, reach, wait)
    program = step_program({"phase": phase}, schedule=schedule)
    expected = ["wait", "reach", None]
    assert phase.expr.op == "select"
    assert any(node.path == "phase" and node.op == "select" for node in program._nodes)
    assert not program.host_nodes
    assert [phase.at(t) for t in times] == expected
    assert [out["phase"] for out in program.replay(times)[1]] == expected


@pytest.mark.parametrize("dtype", ["U8", object])
def test_select_broadcasts_array_values_and_masks_only_the_chosen_branch(dtype):
    control = Behavior.constant(MA.array([[True], [False], [True]], mask=[[0], [0], [1]]))
    a = Behavior.constant(MA.array(["reach", "missing"], mask=[0, 1], dtype=dtype))
    b = Behavior.constant(np.array(["wait", "hold"], dtype=dtype))
    phase = Behavior.select(control, a, b)
    actual = phase.at(0.0)
    assert actual.tolist() == [["reach", None], ["wait", "hold"], [None, None]]
    assert actual.dtype == np.dtype(dtype)
    if dtype is object:  # String arrays do not advertise static shape metadata.
        assert phase.shape == (3, 2)
    assert same(step_program(phase, inputs={"control": control}).replay([0.0])[1][0], actual)

    missing = Behavior.select(control, Behavior.constant(None), b)
    assert missing.at(0.0).tolist() == [[None, None], ["wait", "hold"], [None, None]]
    assert same(step_program(missing, inputs={"control": control}).replay([0.0])[1][0], missing.at(0.0))


def parity(outputs, times, *, program_outputs=None, schedule="own"):
    """Step the outputs over ``times`` and count mismatches with offline sampling per output."""
    prog = step_program(program_outputs if program_outputs is not None else outputs, schedule=schedule)
    _, outs = prog.replay(times)
    distinct = sorted(set(float(t) for t in times))
    assert len(outs) == len(distinct)
    mismatches = {}
    first = {}
    for t, o in zip(distinct, outs):
        for name, b in outputs.items():
            ours = o[name]
            if isinstance(b, rt.EventStream):
                offline = any(ts == t for ts, _ in b.events())
            else:
                offline = b.at(t)
            if not same(ours, offline):
                mismatches[name] = mismatches.get(name, 0) + 1
                first.setdefault(name, (t, ours, offline))
    return mismatches, first, prog, outs


# ---------------------------------------------------------------------------
# Random traces
# ---------------------------------------------------------------------------


def markov_bool(rng, n, p_flip, p_missing):
    vals = np.zeros(n, dtype=bool)
    cur = bool(rng.integers(2))
    for i in range(n):
        if rng.random() < p_flip:
            cur = not cur
        vals[i] = cur
    return MA.array(vals, mask=rng.random(n) < p_missing)


def trace(seed, n=260):
    rng = np.random.default_rng(seed)
    dt = rng.choice([0.01, 0.02, 0.05], size=n)
    dt[rng.random(n) < 0.03] = 0.0                     # repeated times: replay keeps the last row
    times = np.round(np.cumsum(dt) + rng.choice([0.0, 0.37]), 6)
    x = rng.uniform(-1, 1, n)
    x[rng.random(n) < 0.05] = np.nan
    y = MA.array(rng.uniform(-1, 1, n), mask=rng.random(n) < 0.05)
    v = rng.uniform(-0.2, 1.2, (n, 4))
    v[rng.random((n, 4)) < 0.03] = np.nan
    vmask = rng.random((n, 4)) < 0.05
    vmask[rng.random(n) < 0.03] = True                 # rows with every element missing
    v = MA.array(v, mask=vmask)
    m = MA.array(rng.random((n, 4)) < 0.5, mask=rng.random((n, 4)) < 0.01)
    pose = rng.normal(size=(n, 7))
    rows = [None if rng.random() < 0.08 else rng.uniform(-1, 1, 3) for _ in range(n)]   # wholly missing
    ints = rng.integers(-3, 4, n)
    src = dict(
        x=Behavior.sampled(times, x),
        y=Behavior.sampled(times, y),
        g=Behavior.sampled(times, markov_bool(rng, n, 0.04, 0.03)),
        h=Behavior.sampled(times, markov_bool(rng, n, 0.1, 0.05)),
        r=Behavior.sampled(times, MA.array(rng.random(n) < 0.05, mask=rng.random(n) < 0.02)),
        v=Behavior.sampled(times, v),
        m=Behavior.sampled(times, m),
        pose=Behavior.sampled(times, pose),
        w=Behavior.sampled(times, rows),
        k=Behavior.sampled(times, ints),
    )
    slow = times[::3]                                  # a second, slower schedule
    return times, slow, src


def expressions(times, slow, s):
    x, y, g, h, r, v, m, pose, w, k = (s[n] for n in "x y g h r v m pose w k".split())
    T = Behavior.time()
    checks = dict(a=(x > -0.8) | g, b=(v[m] > -0.1).all(), c=g | ~h)
    ok = Behavior.stack(checks).all()
    e = dict(
        # pointwise arithmetic and comparisons
        add=x + y, lin=x * 2.0 - y / 3.0, neg=-x, abs=abs(y), maxi=x.maximum(y), mini=y.minimum(0.25),
        clip=x.clip(-0.5, 0.5), div=x / (y + 10.0), ints=k * 3 - 1, idiv=k / 2,
        gt=x > 0.2, le=y <= x, eq=k.eq(1), ne=x.ne(0.0), betw=x.between(-0.3, 0.6, tol=1e-9),
        betw_dyn=x.between(y, 0.9), time_cmp=T > float(times[len(times) // 2]),
        # three-valued logic
        land=g & h, lor=g | ~h, mixed=(x > 0) & g, nor=~(g | h), and_const=g & True,
        # arrays, static indexing and reductions
        vadd=v + 1.0, vmul=v * x, vgt=v > 0.5, vall=(v > 0.5).all(), vany=(v > 0.5).any(),
        vsum=v.sum(), vmax=v.max(), vmin=v.min(), vmean=v.mean(), vnorm=v.norm(), vsum_all=v.sum(axis=None),
        vslice=v[1:3], vint=v[0], vfancy=v[[0, 2]], vset=v.is_set(), vmiss=v.is_missing(),
        vdef=v.default(0.0), vgtdef=(v > 0.0).default(False), stack_s=Behavior.stack([x, y]),
        stack_b=Behavior.stack([g, h, x > 0]).all(), stack_a=Behavior.stack([v, v * 2.0]).sum(axis=1),
        pos_norm=pose[0:3].norm(), quat=pose[3:7], pose2=pose[..., 2],
        # dense masked selection
        sel=v[m], sel_sum=v[m].sum(), sel_all=(v[m] > 0.3).all(), sel_any=(v[m] > 0.3).any(),
        msum=m.sum(), sel_single=v[m].single(), sel_max=v[m].max(), sel_mean=v[m].mean(),
        sel_and=(v[m] <= 0.9).all() & g, sel_count=(v[m] > 0.3).sum(), sel_set=v[m].is_set().all(),
        # wholly missing rows
        wsum=w.sum(), wall=(w > 0).all(), wdef=w.default(1.0), wsel=w[w > 0].sum(), wset=w.is_set(),
        # host functions
        app=v.apply(lambda a: float(MA.sum(a)) if MA.count(a) else -1.0), app2=x.apply(lambda a, b: a - b, y),
        app_any=w.apply(lambda a: float(np.sum(a)), missing="any"),
        app_pm=x.apply(lambda a: a is None, pass_missing=True),
        # memory methods
        held=g.held_for(0.1), held_eps=g.held_for(0.1, eps=1e-9), held_t=g.held_time(),
        held_x=(x > 0).held_for(0.05), acc=g.accumulated_when(), acc_r=g.accumulated_when(r),
        lat=g.latch(), lat_r=g.latch(r), prv=x.prev(), prv0=x.prev(0.0), prv_v=v.prev(),
        cap=x.captured_at(1.0), cap_skip=x.captured_at(1.0, skip_missing=True),
        cap_eps=y.captured_at(0.5, eps=0.01), cap_w=w.captured_at(0.3, skip_missing=True),
        frz=x.frozen_after(1.5), frz_v=v.frozen_after(1.0, origin=0.2),
        lw=x.last_when(g), lw_v=v.last_when(h, initial=0.0), rmax=x.running_max(), rmin=v.running_min(),
        rmax_i=k.running_max(), held_arr=(v > 0.5).held_for(0.08), lat_arr=(v > 0.5).latch(),
        acc_arr=(v > 0.5).accumulated_when(), rise_hold=g.rising().hold(False), rise=g.rising(),
        scan=x.scan(0.0, lambda acc, t, dt, val: acc + dt * (0.0 if val is None else val)),
        # several schedules
        slow_held=g.on(slow).held_for(0.1), slow_lat=(x > 0).on(slow).latch(), slow_prev=x.on(slow).prev(),
        slow_acc=(g & h).on(slow).accumulated_when(),
        # a goal: a conjunction held on its own clock, with missing-value lower and upper bounds
        goal=ok.on(slow).held_for(0.2, eps=1e-8), goal_t=ok.on(slow).held_time(),
        goal_lo=ok.on(slow).default(False).held_for(0.2), goal_hi=ok.on(slow).default(True).held_for(0.2),
        goal_reset=(ok & (T > float(times[3]))).on(slow).held_for(0.1),
    )
    return e


@pytest.mark.parametrize("seed", range(6))
def test_step_matches_offline_on_random_traces(seed):
    times, slow, src = trace(seed)
    outputs = expressions(times, slow, src)
    mismatches, first, prog, outs = parity(outputs, times)
    assert not mismatches, {k: (mismatches[k], first[k]) for k in mismatches}
    # Not vacuous: holds, resets, edges and missing values all occur.
    assert sum(1 for o in outs if o["held"]) > 3
    assert sum(1 for o in outs if o["goal"]) > 0 and sum(1 for o in outs if o["goal_reset"] is False) > 0
    assert sum(1 for o in outs if o["rise"]) > 2
    assert sum(1 for o in outs if o["acc_r"] == 0.0) > 1
    assert sum(1 for o in outs if o["mixed"] is None) > 0
    assert sum(1 for o in outs if o["wsum"] is None) > 0
    assert sum(1 for o in outs if o["sel"] is None) > 0 and sum(1 for o in outs if o["sel_all"] is None) > 0
    assert len(prog.schedules) >= 3
    assert any(h.startswith("apply") for h in prog.host_nodes)


def test_step_matches_offline_with_every_step_as_the_schedule():
    times, slow, src = trace(11)
    outputs = {k: v for k, v in expressions(times, slow, src).items() if not k.startswith(("slow", "goal"))}
    mismatches, first, _, _ = parity(outputs, times, schedule="tick")
    assert not mismatches, first


def test_negative_control_a_changed_hold_is_detected():
    times, slow, src = trace(3)
    g = src["g"]
    mismatches, _, _, _ = parity({"held": g.held_for(0.5)}, times, program_outputs={"held": g.held_for(0.52)})
    assert mismatches.get("held", 0) > 0


def test_negative_control_a_broken_kernel_is_detected(monkeypatch):
    times, slow, src = trace(4)
    g, r = src["g"], src["r"]
    original = _numpy._FOLD_KERNELS["latch"]

    def no_reset(node, t, args, slot, fire):
        return original(node, t, args[:1], slot, fire)

    monkeypatch.setitem(_numpy._FOLD_KERNELS, "latch", no_reset)
    mismatches, _, _, _ = parity({"lat": g.latch(r)}, times)
    assert mismatches.get("lat", 0) > 0


def test_negative_control_the_comparison_sees_missing_and_dtype():
    assert not same(None, MA.masked_all((2,)))
    assert not same(np.array([1.0, 2.0]), np.array([1.0, 2.0], dtype=np.float32))
    assert not same(MA.array([1.0, 2.0], mask=[True, False]), np.array([1.0, 2.0]))
    assert not same(1, 1.0) and not same(True, 1)
    assert same(float("nan"), None) and same(np.array([np.nan, 1.0]), MA.array([0.0, 1.0], mask=[True, False]))


# ---------------------------------------------------------------------------
# The step contract
# ---------------------------------------------------------------------------


def test_step_is_pure_and_inputs_are_columns():
    ok = Behavior.sampled([0.0, 1.0], [True, True])
    prog = step_program({"held": ok.held_time(), "acc": ok.accumulated_when()}, inputs={"ok": ok}, schedule="tick")
    s0 = prog.init()
    s1, out1 = prog.step(s0, 5.0, {"ok": True})
    assert out1 == {"held": 0.0, "acc": 0.0}                    # dt = 0 at the first step
    s2, out2 = prog.step(s1, 5.25, {"ok": True})
    again, out2b = prog.step(s1, 5.25, {"ok": True})
    assert out2 == out2b == {"held": 0.25, "acc": 0.25}
    assert prog.step(again, 6.0, {"ok": True})[1] == prog.step(s2, 6.0, {"ok": True})[1]
    assert s1.t == 5.0                                           # the old state is unchanged
    _, out3 = prog.step(s2, 5.5, {"ok": Masked(np.nan, True)})   # NaN is missing at ingest
    assert out3 == {"held": 0.0, "acc": 0.25}


def test_live_steps_refuse_repeated_times_and_replay_collapses_them():
    times = [0.0, 0.1, 0.1, 0.2]
    ok = Behavior.sampled(times, [True, False, True, True])
    prog = step_program(ok.held_time())
    s, _ = prog.step(prog.init(), 0.0, {"sampled0": True})
    s, _ = prog.step(s, 0.1, {"sampled0": True})
    with pytest.raises(ValueError, match="increase strictly"):
        prog.step(s, 0.1, {"sampled0": True})
    with pytest.raises(ValueError, match="increase strictly"):
        prog.step(s, 0.05, {"sampled0": True})
    _, outs = prog.replay(times)
    assert outs == [0.0, 0.1, 0.2] == [ok.held_time().at(t) for t in (0.0, 0.1, 0.2)]


def test_held_time_keeps_the_run_start():
    rng = np.random.default_rng(0)
    times = 0.37 + np.cumsum(rng.choice([0.01, 0.02, 0.05], size=2000))
    ok = Behavior.sampled(times, np.ones(2000, dtype=bool))
    _, outs = step_program(ok.held_time()).replay(times)
    assert outs == [float(t) - float(times[0]) for t in times]       # t - since, as offline


def test_a_hold_on_its_own_schedule_needs_every_tick_of_it():
    times = np.round(np.arange(10) * 0.1, 6)
    slow = times[::2]
    ok = Behavior.sampled(times, np.ones(10, dtype=bool)).on(slow)
    prog = step_program(ok.held_time())
    _, outs = prog.replay(times)
    assert outs == [ok.held_time().at(t) for t in times]
    state, out = prog.init(), []
    for t in times:                                                   # override: update every step
        state, o = prog.step(state, t, prog.read_inputs(t), fires={0: True})
        out.append(o)
    assert out[1] == 0.1 and outs[1] == 0.0


def test_numpy_fold_runs_custom_binary_callback_once_per_event():
    calls = []
    events = rt.event_stream([(1, "a"), (1, "b"), (3, "c")])

    def append(acc, value):
        calls.append(value)
        return acc + value

    program = step_program(events.fold("", append))
    _, result = program.replay([0, 1, 2, 3, 4])
    assert result == ["", "ab", "ab", "abc", "abc"]
    assert calls == ["a", "b", "c"]


def test_unsupported_nodes_raise_and_name_the_node():
    times = [0.0, 1.0]
    x = Behavior.sampled(times, [1.0, 2.0])
    with pytest.raises(StepCompileError, match=r"opaque Behavior \(no expr.*map.*\) at out/gt\.0"):
        step_program((x.map(lambda v: v * 2) > 1.0))
    ev = rt.event_stream([(0.0, 1.0), (0.5, 2.0)])
    with pytest.raises(StepCompileError, match="'fold_timed'"):
        step_program({"f": ev.fold_timed(0.0, lambda a, t, v: a + v).on(times) > 0})
    with pytest.raises(StepCompileError, match="data source; list it in inputs="):
        step_program(x + 1.0, inputs={})
    with pytest.raises(StepCompileError, match="reads Behavior.time"):
        step_program((x + Behavior.time()).frozen_after(0.5))
    with pytest.raises(StepCompileError, match="fill that is not a constant"):
        step_program(x.default(x))


def test_a_cycle_changed_into_the_graph_raises_instead_of_hanging():
    times = [0.0, 1.0]
    x = Behavior.sampled(times, [1.0, 2.0])
    a = x + 1.0
    b = a * 2.0
    object.__setattr__(a, "expr", a.expr._replace(operands=(b, a.expr.operands[1])))   # a now reads b
    code = (
        "import sys; sys.setrecursionlimit(10000)\n"
        "from retriever import Behavior\n"
        "from retriever.rt.step import StepCompileError, step_program\n"
        "x = Behavior.sampled([0.0, 1.0], [1.0, 2.0]); a = x + 1.0; b = a * 2.0\n"
        "object.__setattr__(a, 'expr', a.expr._replace(operands=(b, a.expr.operands[1])))\n"
        "try:\n    step_program(b)\nexcept StepCompileError as e:\n    print('raised:', e)\n"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60,
                          env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)})
    assert "raised:" in done.stdout and "cycle" in done.stdout, done.stdout + done.stderr
    with pytest.raises(StepCompileError, match=r"cycle: out reads itself"):
        step_program({"out": b})
    assert step_program(x + 1.0).replay(times)[1] == [2.0, 3.0]          # an ordinary graph still compiles


def test_named_inputs_and_masked_columns():
    times = [0.0, 1.0]
    v = Behavior.sampled(times, np.zeros((2, 3)))
    prog = step_program({"all": (v > 0.5).all(), "sum": v.sum()}, inputs={"v": v})
    assert list(prog.inputs) == ["v"]
    _, out = prog.step(prog.init(), 0.0, {"v": Masked(np.array([1.0, 2.0, np.nan]), np.array([True, True, True]))})
    assert out == {"all": None, "sum": None}
    _, out = prog.step(prog.init(), 0.0, {"v": Masked(np.array([1.0, 0.0, 3.0]), [True, True, False])})
    assert out == {"all": False, "sum": None}
    with pytest.raises(KeyError, match="no column for input 'v'"):
        prog.step(prog.init(), 0.0, {})


def test_step_program_fits_the_flow_contract():
    times = [0.0, 1.0]
    ok = Behavior.sampled(times, [True, True])
    flow = StepFlow(step_program({"held": ok.held_time()}, inputs={"ok": ok}, schedule="tick"))
    flow.reset()
    assert flow.step(StepInput(t=1.0, columns={"ok": True})).values == {"held": 0.0}
    assert flow(StepInput(t=1.5, columns={"ok": True})).values == {"held": 0.5}
    flow.reset()
    assert flow.step(StepInput(t=2.0, columns={"ok": True})).values == {"held": 0.0}


def test_import_retriever_imports_neither_numpy_nor_pyarrow():
    code = "import sys, retriever; print('numpy' in sys.modules, 'pyarrow' in sys.modules)"
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in sys.path if p))
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, check=True)
    assert res.stdout.split() == ["False", "False"]


def test_scalar_int_overflow_raises_as_offline():
    big = Behavior.sampled([0.0], np.array([2**62], dtype=np.int64))
    for b in (big * 4, -Behavior.sampled([0.0], np.array([-(2**63)]))):
        with pytest.raises(OverflowError) as offline:
            b.at(0.0)
        with pytest.raises(OverflowError) as stepped:
            step_program(b).replay([0.0])
        assert str(stepped.value) == str(offline.value)


# ---------------------------------------------------------------------------
# Review fixes: scan and NaN, skipped schedule times, step times, selections
# ---------------------------------------------------------------------------


def test_scan_hands_fn_nan_as_missing_offline_and_stepped():
    T = np.array([0.0, 0.1, 0.2, 0.3])
    a = Behavior.sampled(T, [1.0, np.inf, 2.0, 3.0])
    b = Behavior.sampled(T, [1.0, np.inf, 1.0, 1.0])
    raw = Behavior.sampled(T, [1.0, np.nan, 2.0, 3.0])
    seen = []

    def add(acc, t, dt, v):
        seen.append(v)
        return acc + (0.0 if v is None else v)

    outputs = {"computed": (a - b).scan(0.0, add), "raw": raw.scan(0.0, add)}   # inf - inf is NaN
    mismatches, first, _, outs = parity(outputs, T)
    assert not mismatches, first
    assert [o["computed"] for o in outs] == [0.0, 0.0, 1.0, 3.0]
    assert [o["raw"] for o in outs] == [1.0, 1.0, 3.0, 6.0]
    assert not any(isinstance(v, float) and math.isnan(v) for v in seen)        # fn never sees NaN
    arr = Behavior.sampled(T[:2], np.array([[1.0, np.nan], [2.0, 3.0]]))
    first_seen = []
    arr.scan(0, lambda acc, t, dt, v: first_seen.append(v) or acc).at(0.0)
    assert MA.getmaskarray(first_seen[0]).tolist() == [False, True]


def test_own_schedule_refuses_a_step_that_passes_over_a_schedule_time():
    times = np.array([0.0, 0.5, 1.0, 1.5, 2.0])
    g = Behavior.sampled(times, [True, False, True, True, True])
    prog = step_program({"ht": g.held_time(), "lat": (~g).latch()})
    s, _ = prog.step(prog.init(), 0.0, prog.read_inputs(0.0))
    with pytest.raises(ValueError, match=r"passes over time 0\.5 of schedule 0"):
        prog.step(s, 1.0, prog.read_inputs(1.0))
    with pytest.raises(ValueError, match="passes over time 0.0"):        # the first step, too
        prog.step(prog.init(), 0.5, prog.read_inputs(0.5))
    s2, _ = prog.step(s, 1.0, prog.read_inputs(1.0), fires={0: False})    # fires= takes responsibility
    assert s2.t == 1.0
    # Live placeholders: the recorded schedule does not describe the live times.
    ok = Behavior.sampled([0.0, 1.0], [True, True])
    live = step_program({"held": ok.held_for(0.2), "ht": ok.held_time()}, inputs={"ok": ok})
    with pytest.raises(ValueError, match='schedule="tick"'):
        live.step(live.init(), 5.0, {"ok": True})
    tick = step_program({"held": ok.held_for(0.2), "ht": ok.held_time()}, inputs={"ok": ok}, schedule="tick")
    s = tick.init()
    for t in (5.0, 5.1, 5.2, 5.3):
        s, out = tick.step(s, t, {"ok": True})
    assert out["held"] is True and out["ht"] == pytest.approx(0.3)


def test_a_schedule_without_a_time_between_steps_is_not_refused():
    times = np.round(np.arange(6) * 0.1, 6)
    slow = times[::2]
    ok = Behavior.sampled(times, np.ones(6, dtype=bool))
    prog = step_program({"fast": ok.held_time(), "slow": ok.on(slow).held_time()})
    _, outs = prog.replay(times)                       # the union of both schedules
    assert [o["slow"] for o in outs] == [ok.on(slow).held_time().at(t) for t in times]


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_step_times_must_be_finite(bad):
    x = Behavior.sampled(np.array([0.0, 1.0, 2.0, 3.0]), [True] * 4)
    prog = step_program({"h": x.held_time(), "a": x.accumulated_when()}, inputs={"x": x}, schedule="tick")
    with pytest.raises(ValueError, match="finite"):
        prog.step(prog.init(), bad, {"x": True})
    s, _ = prog.step(prog.init(), 2.0, {"x": True})
    with pytest.raises(ValueError, match="finite"):
        prog.step(s, bad, {"x": True})
    with pytest.raises(ValueError, match="finite"):
        step_program(x.held_time()).replay([0.0, bad])


def test_a_declared_input_that_no_output_reads_needs_no_column():
    T = [0.0, 1.0]
    x, y = Behavior.sampled(T, [True, True]), Behavior.sampled(T, [1.0, 1.0])
    prog = step_program(x.held_time(), inputs={"x": x, "y": y}, schedule="tick")
    _, out = prog.step(prog.init(), 0.0, {"x": True})
    assert out == 0.0
    with pytest.raises(KeyError, match="no column for input 'x'"):
        prog.step(prog.init(), 0.0, {"y": 1.0})


def test_selection_reductions_over_a_tuple_axis_match_offline():
    T = np.array([0.0, 0.1, 0.2])
    p = Behavior.sampled(T, np.arange(36.0).reshape(3, 4, 3))
    pm = Behavior.sampled(T, np.array([[True, False, True, True]] * 3))
    sel = p[pm]
    outputs = {
        "all01": (sel > 3).all(axis=(0, 1)), "any_last": (sel > 30).any(axis=(-1,)),
        "any0": (sel > 30).any(axis=(0,)), "plain_all": (p > 3).all(axis=(0, 1)),
    }
    mismatches, first, _, outs = parity(outputs, T)
    assert not mismatches, first
    assert outs[0]["all01"] is False and outs[2]["any0"].tolist() == [True, True, True]
    # Offline numeric reductions take an integer axis only; the step compiler refuses a tuple.
    with pytest.raises(TypeError):
        sel.sum(axis=(0, 1)).at(0.0)
    with pytest.raises(StepCompileError, match="integer axis"):
        step_program(sel.sum(axis=(0, 1)))


def test_same_mask_selections_of_different_rank_broadcast_as_offline():
    T = np.array([0.0, 0.1])
    m = Behavior.sampled(T, np.array([[True, True, False, True]] * 2))
    x1 = Behavior.sampled(T, np.arange(8.0).reshape(2, 4))
    x = Behavior.sampled(T, np.arange(24.0).reshape(2, 4, 3))
    mismatches, first, _, outs = parity({"sum": x1[m] + x[m], "same_rank": x1[m] * x1[m]}, T)
    assert not mismatches, first
    assert outs[0]["sum"].shape == (3, 3)


def test_frozen_after_refuses_a_skipped_input_row_before_the_cutoff():
    times = np.array([0.0, 0.5, 1.0, 1.5, 2.0])
    x = Behavior.sampled(times, [1.0, 2.0, 3.0, 4.0, 5.0])
    frz = x.frozen_after(1.2)
    prog = step_program(frz, schedule="own")
    _, outs = prog.replay(times)
    assert outs == [frz.at(t) for t in times]
    s = prog.init()
    for t in (0.0, 0.5):
        s, _ = prog.step(s, t, prog.read_inputs(t))
    with pytest.raises(ValueError, match=r"frozen_after .* changes at 1\.0"):
        prog.step(s, 1.5, prog.read_inputs(1.5))
    late = step_program(frz)
    with pytest.raises(ValueError, match="frozen_after"):           # first step after the cutoff
        late.step(late.init(), 1.5, late.read_inputs(1.5))
