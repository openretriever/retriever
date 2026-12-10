"""Per-step evaluation of a Stream graph: one pure ``step(state, t, columns)`` function.

    from retriever.rt.step import step_program

    prog = step_program({"goal": goal, "held": held}, inputs={"ok": ok}, schedule="tick")
    state = prog.init()
    for t, ok_now in samples:                       # a live loop; times increase strictly
        state, out = prog.step(state, t, {"ok": ok_now})

    _, outs = step_program({"goal": goal}).replay(recorded_times)   # replay on the recorded schedules

``step_program`` compiles the expressions (``Behavior.expr``) under its outputs into a list of
nodes in topological order. Inputs are slots that the caller fills at each step; constants are
evaluated once; ``Behavior.time()`` is the step time ``t``; pointwise operations and static
reductions run on the step's values; memory methods (``held_for``, ``latch``, ...) keep their
state in the program state, so a step costs the same at every tick, however long the run is.

Values. Inside the program a value is a pair of arrays, ``data`` and ``known`` (bool, same
shape), the form a device backend uses; a missing scalar has ``known == False``. NaN is missing:
a NaN input element is read as ``known == False``, and so is a NaN that an operation computes.
Outputs are returned in the public form of ``Behavior.at(t)`` (``None``, a Python scalar, a
``numpy`` array, or a ``numpy.ma.MaskedArray``) by default, so ``out[name]`` equals ``output.at(t)`` of
the offline graph at every step time (the parity tests check this), except that a computed NaN
is reported as missing (``None`` or a masked element).
The optional Torch backend returns tensor data and masks instead (see :func:`step_program`).

Inputs. ``inputs`` maps names to the Behaviors that are filled from outside (``None`` takes every
``Behavior.sampled`` and ``Behavior.hold`` source under the outputs). The caller passes one
column per input that an output reads at each step: a value in the public form, or
``Masked(data, known)``; a declared input that no output reads needs no column. Nothing
below an input is compiled. Any other node the compiler cannot run raises
:class:`StepCompileError`, which names the node and the path to it from an output; the program
never falls back to offline sampling.

Time. ``t`` is a finite float (float64); NaN and infinite times raise ``ValueError``. Times
must increase strictly: a step at a time at or before the previous one raises ``ValueError`` (a
live simulator never repeats a tick, so a repeat is a bug). ``StepState.t`` is NaN before the
first step. :meth:`StepProgram.replay` reads recorded inputs and collapses repeated times, keeping the
last row, as offline sampling does.

Schedules. With ``schedule="own"`` (the default) a memory node updates only at the times of its
own sampling schedule (the schedule the offline fold uses), so a program can hold memory nodes
of several rates; it reads the schedule on the host at each step. The caller must then step at
every time of every schedule in ``prog.schedules`` (their union, as a replay of the recorded rows
does): a step that passes over a schedule time raises ``ValueError``, since offline the fold
would have updated there. A program whose inputs are placeholders for live values has
schedules that do not describe the live times, so a live loop uses ``schedule="tick"``: every
memory node updates at every step, and no schedule is checked. ``step(..., fires=...)``
overrides the mode per schedule (``prog.schedules``), and a schedule given in ``fires`` is not
checked. Each memory node keeps its own previous update
time, so ``dt`` is 0 at its first update and ``t - t_prev`` after. ``held_time`` and
``held_for`` keep the run start ``since`` and compute ``t - since``, the same float operation as
offline, so a hold flips at the same tick (a running sum of ``dt`` drifts).

``frozen_after(T)`` is not a fold offline (it samples at ``min(t, origin + T)``). The step form
keeps the operand's value at the last step at or before ``origin + T``. This equals offline when
the operand changes only at step times (recorded and simulated inputs are sample-and-hold), so a
replay must step at every input row up to the cutoff. With ``schedule="own"``, the first step
after the cutoff raises ``ValueError`` if an input the operand reads (through pointwise nodes)
has a sample time after the last step and at or before the cutoff. With ``schedule="tick"``
this is not checked. An operand that depends on ``Behavior.time()`` is refused. One case is not
covered: if the first step is after the cutoff and no input has a time at or before it, the
step form gives missing, while offline gives the operand's value with every input missing
(which differs only for operands such as ``default`` or ``is_missing``).

Masked selection. ``x[mask]`` with a Behavior bool mask over the first axis stays dense: the
value keeps its full shape plus the mask (``sel``). ``.all()``, ``.any()`` and the integer and
bool ``.sum()`` over that axis use neutral elements (``all(where(mask, x, True))``), and
``.single()`` gathers the one selected row. A missing element of the mask makes the whole
selection missing. Other consumers (float sums, ``apply``, indexing, ``stack``) take the compact
selection on the host, as offline does.

Host nodes. ``apply(fn, ...)`` and ``scan(initial, fn)`` call the user's Python function once
per step on the public form of their operands with the NaN rule applied (a NaN scalar is
``None``, NaN array elements are masked), as offline; ``scan`` gets ``t`` and ``dt`` as Python
floats.
They are listed in ``prog.host_nodes``; a batched or device backend needs a batched form of each.

The compiled program fits the ``Flow`` contract through :class:`~retriever.flow.step_flow.StepFlow`: ``reset()`` runs
``init()``, and ``step(input)`` advances one tick.
"""

from __future__ import annotations

import bisect
import math
import operator
from collections.abc import Collection
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Literal, Mapping, NamedTuple, Optional, Sequence, Tuple

from retriever._internal import sample_values as _samples
from retriever._internal.optional import np_module
from retriever.flow import _behavior_values as _bv
from retriever.flow.types import Behavior, EventStream, Stream, _RecordedEvents, _meta

if TYPE_CHECKING:
    from numpy import ndarray
    from torch import Tensor as TorchTensor
    from torch import device as TorchDevice
    from retriever.rt._step._torch import TorchBackend

class Masked(NamedTuple):
    """A value as ``data`` plus ``known`` (bool, broadcast to ``data``); ``known == False`` is missing."""

    data: Any
    known: Any


class StepState(NamedTuple):
    """The last step time (NaN before the first) and slots for memory nodes and optional records."""

    t: float
    slots: Tuple[Any, ...]


class BatchState(NamedTuple):
    """State and row ordering from the previous call to :meth:`StepProgram.step_batch`.

    Treat the row IDs as immutable. Integer array and tensor inputs store a tensor snapshot.
    """

    step: StepState
    row_ids: tuple[int | str, ...] | TorchTensor


class FirstTicks(NamedTuple):
    """First false and unknown step times and the producing tick's known mask.

    Each tensor has shape ``[B]`` and follows the state's row IDs.
    Times are float64 step times ``t``, with NaN for "never". Non-boolean
    nodes have ``first_false=None``. ``known_now`` is False for a row
    whose node was unknown at the tick that produced the state.
    """

    first_false: TorchTensor | None
    first_unknown: TorchTensor
    known_now: TorchTensor


class StepCompileError(TypeError):
    """A node that ``step_program`` cannot compile. The message names the node and its path from an output."""


# ---------------------------------------------------------------------------
# Values: data, known, present, dense selection, and the public form (raw)
# ---------------------------------------------------------------------------

_NORAW = object()


class _V:
    """One value inside a step.

    ``d`` data and ``k`` known (same shape). ``p`` is False when the value is wholly missing (the
    public form is ``None``; ``k`` is then all False); for a scalar ``p == k``. ``sel`` is a dense
    selection over the first axis (``x[mask]`` before compaction) or ``None``. ``raw`` is the
    public form when the value came unchanged from an input or a constant (passed to host
    functions as it is), else ``_NORAW``.
    """

    __slots__ = ("d", "k", "p", "sel", "raw")

    def __init__(self, d: Any, k: Any, p: bool, sel: Any = None, raw: Any = _NORAW):
        self.d, self.k, self.p, self.sel, self.raw = d, k, p, sel, raw


_CACHE: Dict[str, Any] = {}


def _np() -> Any:
    return np_module()


def _missing() -> _V:
    v = _CACHE.get("missing")
    if v is None:
        np = _np()
        d = np.zeros(())
        k = np.zeros((), dtype=bool)
        d.flags.writeable = False
        k.flags.writeable = False
        v = _CACHE["missing"] = _V(d, k, False)
    return v


def _ingest(value: Any, keep_raw: bool = True) -> _V:
    """A public-form value as a step value (NaN is missing)."""
    np = _np()
    if isinstance(value, Masked):
        d = np.asarray(value.data)
        k = np.broadcast_to(np.asarray(value.known, dtype=bool), d.shape)
        if d.dtype.kind in "fc":
            k = k & ~np.isnan(d)
        if d.ndim == 0:
            return _V(d, k, bool(k)) if bool(k) else _missing()
        return _V(d, k, True)
    raw = value if keep_raw else _NORAW
    v = _bv.norm(value)
    if v is None:
        return _V(_missing().d, _missing().k, False, None, raw)
    if isinstance(v, np.ma.MaskedArray):
        d = np.asarray(np.ma.getdata(v))
        k = ~np.ma.getmaskarray(v)
        if d.ndim == 0:
            return _V(d, k, bool(k), None, raw)
        return _V(d, k, True, None, raw)
    d = np.asarray(v)
    return _V(d, np.ones(d.shape, dtype=bool), True, None, raw)


def _compact(v: _V) -> _V:
    """A dense selection as the compacted array (``value[mask]``), as offline indexing gives it."""
    if v.sel is None:
        return v
    if not v.p:
        return _missing()
    return _V(v.d[v.sel], v.k[v.sel], True)


def _public(v: _V) -> Any:
    """The public form of a step value (what ``Behavior.at(t)`` returns)."""
    np = _np()
    if v.sel is not None:
        v = _compact(v)
    if not v.p:
        return None
    d = v.d
    if d.ndim == 0:
        return d.item() if bool(v.k) else None
    if v.k.all():
        return d
    return np.ma.array(d, mask=~v.k)


def _host(v: _V) -> Any:
    """The value passed to a host function: the input or constant itself when unchanged."""
    if v.raw is not _NORAW and v.sel is None:
        return v.raw
    return _public(v)


def _nan_rule(v: _V) -> _V:
    """Mark computed NaN elements as missing (NaN is missing)."""
    d = v.d
    kind = d.dtype.kind
    if not v.p or kind not in "fcO" or d.size == 0:
        return v
    np = _np()
    if kind == "O":
        nan = np.vectorize(_bv._is_nan_scalar, otypes=[bool])(d)
    else:
        nan = np.isnan(d)
    if not nan.any():
        return v
    k = v.k & ~nan
    if d.ndim == 0:
        return _missing()
    return _V(d, k, True, v.sel)


def _copy(v: _V) -> _V:
    """A copy for state that outlives the step (inputs may reuse their buffers)."""
    np = _np()
    raw = v.raw
    if isinstance(raw, np.ndarray):
        raw = raw.copy()
    sel = None if v.sel is None else v.sel.copy()
    return _V(v.d.copy(), np.array(v.k, dtype=bool), v.p, sel, raw)


def _scalar_operand(v: _V) -> Any:
    """The operand value of an arithmetic kernel: a 0-d value as a Python scalar (weak, as offline)."""
    d = v.d
    return d.item() if d.ndim == 0 else d


# ---------------------------------------------------------------------------
# Three-valued logic, branch-free
# ---------------------------------------------------------------------------


def _truth(v: _V) -> Tuple[Any, Any]:
    np = _np()
    if not v.p:
        f = np.zeros((), dtype=bool)
        return f, f
    d = v.d
    val = d if d.dtype == bool else d.astype(bool)
    return val & v.k, v.k


def _pack(val: Any, known: Any, sel: Any = None) -> _V:
    np = _np()
    val, known = np.broadcast_arrays(np.asarray(val, dtype=bool), np.asarray(known, dtype=bool))
    if val.ndim == 0:
        return _V(val, known, bool(known)) if bool(known) else _missing()
    return _V(val, known, True, sel)


def _and3(a: _V, b: _V) -> _V:
    a, b, sel = _align(a, b)
    va, ka = _truth(a)
    vb, kb = _truth(b)
    true = va & vb
    false = (ka & ~va) | (kb & ~vb)
    return _pack(true, true | false, sel)


def _or3(a: _V, b: _V) -> _V:
    a, b, sel = _align(a, b)
    va, ka = _truth(a)
    vb, kb = _truth(b)
    true = va | vb
    false = ka & ~va & kb & ~vb
    return _pack(true, true | false, sel)


def _not3(a: _V) -> _V:
    va, ka = _truth(a)
    return _pack(~va & ka, ka, a.sel if a.p else None)


def _known_true(a: _V) -> _V:
    np = _np()
    _, ka = _truth(a)
    return _pack(np.ones(ka.shape, dtype=bool), ka, a.sel if a.p else None)


def _align(a: _V, b: _V) -> Tuple[_V, _V, Any]:
    """Operands of an elementwise operation and the dense selection the result keeps.

    A selection stays dense when the other operand is a scalar, broadcasts on the trailing axes
    only, or is a selection with the same mask and the same rank; otherwise both are compacted,
    so the result broadcasts as the compact (offline) values do.
    """
    sa, sb = a.sel, b.sel
    if sa is None and sb is None:
        return a, b, None
    np = _np()
    if sa is not None and sb is not None:
        same_mask = sa is sb or (sa.shape == sb.shape and bool(np.array_equal(sa, sb)))
        if same_mask and a.d.ndim == b.d.ndim and a.d.shape[:1] == b.d.shape[:1]:
            return a, b, sa
        return _compact(a), _compact(b), None
    s, other = (a, b) if sa is not None else (b, a)
    if other.d.ndim < s.d.ndim:
        return a, b, s.sel
    return _compact(a), _compact(b), None


# ---------------------------------------------------------------------------
# Pointwise kernels
# ---------------------------------------------------------------------------


def _k_binop(fn: Callable[[Any, Any], Any], a: _V, b: _V, *, divide: bool = False,
             bounds: Optional[Tuple[int, int]] = None, op: str = "", dtype: Any = None) -> _V:
    """``fn(a, b)`` elementwise; missing in, missing out."""
    np = _np()
    a, b, sel = _align(a, b)
    if not (a.p and b.p):
        return _missing()
    x, y = _scalar_operand(a), _scalar_operand(b)
    x, y = _bv._big_int_as(x, y), _bv._big_int_as(y, x)
    with np.errstate(all="ignore"):
        r = fn(x, y)
    if bounds is not None and type(r) is int and not bounds[0] <= r <= bounds[1]:
        _bv.int_overflow(op, r, dtype)
    if isinstance(r, np.ma.MaskedArray):
        r = np.ma.getdata(r)
    r = np.asarray(r)
    k = np.broadcast_to(a.k & b.k, r.shape) if r.shape != () or a.k.shape or b.k.shape else a.k & b.k
    if divide and ((a.d.ndim and not a.k.all()) or (b.d.ndim and not b.k.all())):
        # A masked operand takes numpy.ma's division, which also masks the domain and
        # non-finite results.
        with np.errstate(all="ignore"):
            tiny = np.finfo(float).tiny
            bad = (np.absolute(np.asarray(x)) * tiny >= np.absolute(np.asarray(y))) | ~np.isfinite(r)
        k = k & ~np.broadcast_to(bad, r.shape)
    if r.ndim == 0:
        return _V(r, np.asarray(bool(k)), bool(k)) if bool(k) else _missing()
    return _V(r, np.asarray(k), True, sel)


def _k_unop(fn: Callable[[Any], Any], a: _V, bounds: Optional[Tuple[int, int]] = None, op: str = "",
            dtype: Any = None) -> _V:
    np = _np()
    if not a.p:
        return _missing()
    with np.errstate(all="ignore"):
        r = fn(_scalar_operand(a))
    if bounds is not None and type(r) is int and not bounds[0] <= r <= bounds[1]:
        _bv.int_overflow(op, r, dtype)
    r = np.asarray(r)
    if r.ndim == 0:
        return _V(r, np.asarray(True), True)
    return _V(r, a.k, True, a.sel)


def _k_between(x: _V, *bounds: _V, tol: float, has_lo: bool, has_hi: bool) -> _V:
    if not x.p:
        return _missing()
    tolv = _ingest(tol)
    result = _known_true(x)
    i = 0
    if has_lo:
        low = _nan_rule(_k_binop(operator.sub, bounds[i], tolv))
        result = _and3(result, _k_binop(operator.ge, x, low))
        i += 1
    if has_hi:
        high = _nan_rule(_k_binop(operator.add, bounds[i], tolv))
        result = _and3(result, _k_binop(operator.le, x, high))
    return result


def _k_clip(x: _V, *bounds: _V, has_lo: bool, has_hi: bool) -> _V:
    i = 0
    if has_lo:
        x = _k_binop(_bv.maximum, x, bounds[i])
        i += 1
    if has_hi:
        x = _k_binop(_bv.minimum, x, bounds[i])
    return x


def _k_is_set(a: _V, invert: bool) -> _V:
    np = _np()
    if not a.p:
        return _V(np.asarray(invert), np.asarray(True), True)
    d = ~a.k if invert else a.k
    return _V(np.asarray(d), np.ones(a.k.shape, dtype=bool), True, a.sel)


def _sel_axis(v: _V, axis: Any) -> Tuple[Any, bool]:
    """``(axis, consumes)``: the reduction axis and whether it reduces over the selection axis."""
    ax = None if v.d.ndim == 0 else axis
    if v.sel is None:
        return ax, False
    if ax is None:
        return None, True
    axes = tuple(ax) if isinstance(ax, (tuple, list)) else (ax,)
    nd = v.d.ndim
    return (axes if isinstance(ax, (tuple, list)) else ax), any(operator.index(a) % nd == 0 for a in axes)


def _neutral(v: _V, fill: Any) -> Tuple[Any, Any]:
    """Data and known with the unselected rows set to a neutral element (known)."""
    np = _np()
    s = v.sel.reshape((-1,) + (1,) * (v.d.ndim - 1))
    return np.where(s, v.d, np.asarray(fill, dtype=v.d.dtype)), np.where(s, v.k, True)


def _k_all_any(kind: str, v: _V, axis: Any) -> _V:
    np = _np()
    if not v.p:
        return _missing()
    ax, consumes = _sel_axis(v, axis)
    if consumes:
        d, k = _neutral(v, kind == "all")
        keep = None
    else:
        d, k = v.d, v.k
        keep = v.sel
    val = d if d.dtype == bool else d.astype(bool)
    if kind == "all":
        false_any = np.any(k & ~val, axis=ax)
        miss_any = np.any(~k, axis=ax)
        return _pack(~false_any, false_any | ~miss_any, keep)
    true_any = np.any(k & val, axis=ax)
    miss_any = np.any(~k, axis=ax)
    return _pack(true_any, true_any | ~miss_any, keep)


def _k_reduce_num(kind: str, v: _V, axis: Any) -> _V:
    np = _np()
    if not v.p:
        return _missing()
    ax, consumes = _sel_axis(v, axis)
    keep = None
    if consumes:
        if kind == "sum" and v.d.dtype.kind in "biu":
            d, k = _neutral(v, 0)                     # exact: the order of an integer sum does not matter
        else:
            v = _compact(v)                           # float sums keep numpy's summation order
            d, k = v.d, v.k
            ax = None if d.ndim == 0 else axis
    else:
        d, k = v.d, v.k
        keep = v.sel
    miss_any = np.any(~k, axis=ax)
    size = d.size if ax is None else d.shape[ax]
    with np.errstate(all="ignore"):
        if kind == "sum":
            res = np.sum(d, axis=ax)
        elif kind == "norm":
            res = np.linalg.norm(d, axis=ax)
        elif size == 0:
            if ax is None:
                res = np.asarray(np.nan)
            else:
                drop = ax % d.ndim
                res = np.full(tuple(s for i, s in enumerate(d.shape) if i != drop), np.nan)
        else:
            res = {"max": np.max, "min": np.min, "mean": np.mean}[kind](d, axis=ax)
    res = np.asarray(res)
    if res.ndim == 0:
        return _V(res, np.asarray(True), True) if not bool(miss_any) else _missing()
    return _V(res, np.asarray(~miss_any), True, keep)


def _k_single(v: _V) -> _V:
    np = _np()
    if not v.p or v.d.ndim == 0:
        return _missing()
    if v.sel is not None:
        count = int(np.count_nonzero(v.sel))
        idx = int(np.argmax(v.sel))
    else:
        count = v.d.shape[0]
        idx = 0
    if count != 1:
        return _missing()
    d, k = v.d[idx], v.k[idx]
    if d.ndim == 0:
        return _V(d, k, bool(k)) if bool(k) else _missing()
    return _V(d, k, True)


def _k_getitem(v: _V, key: Any) -> _V:
    np = _np()
    if not v.p:
        return _missing()
    if v.raw is not _NORAW and isinstance(v.raw, (list, tuple, Mapping)) and v.sel is None:
        return _ingest(_bv.index(v.raw, key, False))
    if v.d.ndim == 0 and v.d.dtype == object:
        return _ingest(_bv.index(v.d.item(), key, False))
    if v.sel is not None:
        if isinstance(key, tuple) and key and key[0] == slice(None):
            d, k = v.d[key], v.k[key]
            return _V(d, k, True, v.sel) if d.ndim else _V(d, k, bool(k))
        v = _compact(v)
    if not _bv.is_basic_index(key) and isinstance(key, (list, tuple, np.ndarray)):
        kv = _ingest(key)
        if not kv.p or not kv.k.all():
            return _missing()
        key = kv.d
    d = v.d[key]
    k = v.k[key]
    if np.ndim(d) == 0:
        d, k = np.asarray(d), np.asarray(k)
        return _V(d, k, bool(k)) if bool(k) else _missing()
    return _V(d, k, True)


def _k_getitem_dynamic(v: _V, key: _V) -> _V:
    np = _np()
    if not v.p or not key.p or not key.k.all():
        return _missing()
    kd = key.d
    if key.sel is not None:
        kd = _compact(key).d
    if v.sel is None and kd.dtype == bool and kd.ndim == 1 and v.d.ndim >= 1:
        if kd.shape[0] != v.d.shape[0]:
            raise IndexError(
                f"boolean index did not match indexed array along dimension 0; dimension is "
                f"{v.d.shape[0]} but corresponding boolean dimension is {kd.shape[0]}"
            )
        return _V(v.d, v.k, True, kd)                 # dense selection
    v = _compact(v)
    d, k = v.d[kd], v.k[kd]
    if np.ndim(d) == 0:
        d, k = np.asarray(d), np.asarray(k)
        return _V(d, k, bool(k)) if bool(k) else _missing()
    return _V(d, k, True)


def _k_default(v: _V, fill: Any, dtype: Any, shape: Any) -> _V:
    """``default`` with a constant fill (see ``_behavior_values.default``)."""
    np = _np()
    shaped = shape is not None and len(shape) > 0
    is_array = v.p and v.d.ndim >= 1
    if dtype is None and not shaped:
        if not is_array:
            return v if (v.p and bool(v.k)) else _ingest(fill)
        return _nan_rule(_V(np.asarray(np.where(v.k, v.d, fill)), np.ones(v.d.shape, bool), True, v.sel))
    raw = np.ma.getdata(fill) if isinstance(fill, np.ma.MaskedArray) else fill
    fill_arr = np.asarray(raw, dtype=dtype)
    if shaped:
        fill_arr = np.broadcast_to(fill_arr, shape)
    if not is_array:
        if v.p and bool(v.k):
            return v
        return _ingest(_samples.out(np.array(fill_arr)))
    res = np.where(v.k, v.d, fill if dtype is None else fill_arr)
    if dtype is not None:
        res = res.astype(dtype, copy=False)
    sel = v.sel if not shaped else None
    return _nan_rule(_V(np.asarray(res), np.ones(res.shape, bool), True, sel))


def _k_stack(items: Sequence[_V], *, shape: Any, missing: str, dtype: Any, item_shape: Any) -> _V:
    """``Behavior.stack`` (see ``_behavior_values.stack``)."""
    np = _np()
    vals = [_compact(v) for v in items]
    if shape is None and item_shape and vals and all(not v.p for v in vals):
        shape = item_shape
    target = _bv.stack_shape(shape)
    if missing == "any" and any((not v.p) or not v.k.all() for v in vals):
        return _missing()
    if not vals:
        if target is not None:
            out = _bv.masked_all((0,) + target)
        else:
            out = np.asarray([], dtype=float)
        if dtype is not None:
            out = out.astype(dtype, copy=False)
        return _ingest(out, keep_raw=False)
    present = [v for v in vals if v.p]
    shapes = sorted({tuple(v.d.shape) for v in present})
    if len(shapes) > 1:
        raise ValueError(
            "Behavior.stack: items must all be scalars or all be arrays of one shape; "
            f"got shapes {shapes}"
        )
    if target is not None and shapes and shapes[0] != target:
        raise ValueError(f"Behavior.stack: items must have shape {target}; got {shapes[0]}")
    if not present:
        rows = (len(vals),) + (target if target is not None else ())
        d = np.zeros(rows)
        k = np.zeros(rows, dtype=bool)
    else:
        item = present[0]
        d = np.stack([np.asarray(v.d if v.p else item.d) for v in vals])
        k = np.stack([v.k if v.p else np.zeros(item.d.shape, dtype=bool) for v in vals])
    if dtype is not None:
        d = d.astype(dtype, copy=False)
    return _V(d, k, True)


def _k_apply(values: Sequence[_V], fn: Callable[..., Any], pass_missing: bool, missing: str) -> _V:
    """``Behavior.apply``: a host call of ``fn`` on the public form of the operands."""
    np = _np()
    args = tuple(_bv.nan_as_missing(_host(v)) for v in values)
    if missing == "any":
        for a in args:
            if _bv.has_missing(a):
                return _missing()
    elif not pass_missing:
        for a in args:
            if a is None or a is np.ma.masked:
                return _missing()
    return _ingest(_samples.out(fn(*args)))


# ---------------------------------------------------------------------------
# The compiled program
# ---------------------------------------------------------------------------

_ARITH: Dict[str, Callable[..., Any]] = {
    "add": operator.add,
    "sub": operator.sub,
    "mul": operator.mul,
    "truediv": operator.truediv,
    "lt": operator.lt,
    "le": operator.le,
    "gt": operator.gt,
    "ge": operator.ge,
    "eq": operator.eq,
    "ne": operator.ne,
    "maximum": _bv.maximum,
    "minimum": _bv.minimum,
}
_UNARY: Dict[str, Callable[..., Any]] = {"neg": operator.neg, "abs": operator.abs}
_POINTWISE = frozenset(_ARITH) | frozenset(_UNARY) | {
    "and", "or", "not", "between", "is_set", "is_missing", "sum", "max", "min", "mean", "norm", "all", "any",
    "clip", "default", "single", "stack", "getitem", "apply", "on",
}
_FOLDS = frozenset({
    "held_time", "held_for", "accumulated_when", "latch", "prev", "captured_at", "last_when", "running_max",
    "running_min", "scan", "rising", "hold",
})
_GATE_FOLDS = frozenset({"latch", "accumulated_when", "held_time", "held_for"})
_START = ("start",)
_FROZEN = "frozen_after"


class _Node:
    __slots__ = ("index", "op", "stream", "args", "params", "slot", "group", "path", "run")

    def __init__(self, index: int, op: str, stream: Any, args: Tuple[int, ...], path: str):
        self.index, self.op, self.stream, self.args, self.path = index, op, stream, args, path
        self.params: Mapping[str, Any] = stream.expr.params if stream.expr is not None else {}
        self.slot: Optional[int] = None
        self.group: Optional[int] = None
        self.run: Any = None


class _FirstRecord(NamedTuple):
    node: int
    slot: int
    aliases: tuple[str, ...]


class _Schedule:
    """One sampling schedule of the memory nodes and how to tell whether ``t`` is one of its times."""

    def __init__(self, schedule: Any, edge_node: Optional[int]):
        self.schedule = schedule
        self.edge_node = edge_node          # EventTimes of a compiled rising(): its edge is the update
        self._cache: Tuple[Any, Any] = (None, None)

    def _times(self) -> Any:
        times = self.schedule()
        if times is None:
            raise ValueError("step_program: a sampling schedule returned None (unknown)")
        np = _np()
        if isinstance(times, tuple):
            src, arr = self._cache
            if src is not times:
                arr = np.asarray(times, dtype=float)
                self._cache = (times, arr)
            return arr
        return times

    def fires(self, t: float, values: List[Any]) -> bool:
        if self.edge_node is not None:
            v = values[self.edge_node]
            return bool(v.d) if v.p else False
        times = self._times()
        if isinstance(times, _np().ndarray):
            k = int(times.searchsorted(t, side="left"))
            return k < len(times) and float(times[k]) == t
        k = bisect.bisect_left(times, t)
        return k < len(times) and times[k] == t

    def first_in(self, lo: float, hi: float, closed: bool = False) -> Optional[float]:
        """The first schedule time in ``(lo, hi)`` (``(lo, hi]`` when ``closed``), or ``None``."""
        times = self._times()
        if isinstance(times, _np().ndarray):
            k = int(times.searchsorted(lo, side="right"))
        else:
            k = bisect.bisect_right(times, lo)
        if k >= len(times):
            return None
        tk = float(times[k])
        return tk if (tk < hi or (closed and tk == hi)) else None


def _built_events(stream: Any) -> bool:
    """True for an event stream made by a built-in operation (``Behavior.rising``, ...).

    False for a data event stream: one with no ``expr``, or a leaf that only
    names its source (``StreamExpr("events", (), {"source": ...})``, as
    ``Storage.events`` records it). A data event stream is an input."""
    e = getattr(stream, "expr", None)
    return e is not None and not (e.op == "events" and not e.operands)


def _describe(stream: Any) -> str:
    e = getattr(stream, "expr", None)
    if e is None:
        return f"an opaque {type(stream).__name__} (no expr: built from a function, map, lift or select)"
    src = e.params.get("source") if hasattr(e.params, "get") else None
    return f"{e.op!r}" + (f" (source {src!r})" if src else "")


class StepProgram:
    """A compiled step program. Make one with :func:`step_program`."""

    def __init__(self, outputs: Any, inputs: Any = None, *, schedule: str = "own",
                 backend: Literal["numpy", "torch"] = "numpy", device: str | TorchDevice | None = None,
                 record_first: bool | Collection[str] = False):
        if record_first is not False and (backend != "torch" or schedule != "tick"):
            raise StepCompileError('step_program: record_first requires backend="torch" and schedule="tick"')
        if schedule not in ("own", "tick"):
            raise ValueError(f'step_program: schedule must be "own" or "tick" (got {schedule!r})')
        self._torch: TorchBackend | None = None
        self._tensor_ops: frozenset[str] = frozenset()
        self._torch_binary_arithmetic: frozenset[str] = frozenset()
        if backend == "torch":
            from retriever.rt._step._torch import BINARY_ARITH, POINTWISE, TEMPORAL, TorchBackend

            self._torch = TorchBackend(device)
            self._tensor_ops = TEMPORAL | POINTWISE | {"constant", "time"}
            self._torch_binary_arithmetic = BINARY_ARITH
        elif backend != "numpy":
            raise ValueError(f'step_program: backend must be "numpy" or "torch" (got {backend!r})')
        elif device is not None:
            raise ValueError('step_program: device= requires backend="torch"')
        self._schedule_mode = schedule
        self._out_kind, self._out_names, out_streams = _outputs(outputs)
        if record_first is not False and any("/" in name or "." in name for name in self._out_names):
            raise ValueError("step_program: output names cannot contain '/' or '.' with record_first enabled")
        self._auto_inputs = inputs is None
        self.inputs: Dict[str, Behavior] = {} if inputs is None else _inputs(inputs)
        self._input_ids = {id(b): name for name, b in self.inputs.items()}
        self._nodes: List[_Node] = []
        self._ids: Dict[int, int] = {}
        self._keep: List[Any] = []
        self._consts: Dict[int, _V] = {}
        self._weak_int_checks: dict[int, tuple[tuple[int, int], ...]] = {}
        self._large_int_constants: dict[int, int] = {}
        self._input_nodes: Dict[str, int] = {}
        self.schedules: List[Any] = []
        self._groups: List[_Schedule] = []
        self.host_nodes: List[str] = []
        self._frozen_sources: Dict[int, List[_Schedule]] = {}
        output_keys: dict[int, str] = {}
        for name, stream in zip(self._out_names, out_streams):
            output_keys.setdefault(id(stream), name)
        self._out_index = [self._compile(s, name, output_keys) for name, s in zip(self._out_names, out_streams)]
        if self._auto_inputs:
            nodes = [node for node in self._nodes if node.op == "input"]
            reserved = {node.run for node in nodes if node.run is not None}
            for ordinal, node in enumerate(nodes):
                name = node.run
                if name is None or name in self.inputs:
                    index = ordinal
                    name = f"{node.stream.expr.op}{index}"
                    while name in reserved or name in self.inputs:
                        index += 1
                        name = f"{node.stream.expr.op}{index}"
                node.run = name
                self.inputs[name] = node.stream
                self._input_nodes[name] = node.index
        for name in self.inputs:
            if name not in self._input_nodes:
                self._input_nodes[name] = -1            # declared but not used by any output
        self._n_slots = sum(1 for n in self._nodes if n.slot is not None)
        self._first_records = {} if record_first is False else self._compile_first_records(record_first)
        self._n_slots += len(self._first_records)
        self._needs_tensor_time = self._torch is not None and any(
            n.op in ("time", "held_time", "held_for", "accumulated_when") for n in self._nodes)

    # compile --------------------------------------------------------------------------------

    def _compile_first_records(self, select: bool | Collection[str]) -> dict[str, _FirstRecord]:
        deps = [
            tuple(self._ids[id(s)] for s in self._deps(node.stream, node.path))
            for node in self._nodes
        ]
        routes: dict[int, list[str]] = {}
        by_key: dict[str, int] = {}
        stack = list(reversed(list(zip(self._out_index, self._out_names))))
        while stack:
            i, key = stack.pop()
            by_key[key] = i
            routes.setdefault(i, []).append(key)
            op = _op_name(self._nodes[i].stream)
            stack.extend((dep, f"{key}/{op}.{j}") for j, dep in reversed(list(enumerate(deps[i]))))
        explicit: set[int] = set()
        if select is True:
            selected = set(routes)
        else:
            if isinstance(select, str):
                raise StepCompileError("step_program: record_first expects a collection of node keys")
            for key in select:
                if key not in by_key:
                    raise StepCompileError(f"step_program: unknown record_first node key {key!r}")
                explicit.add(by_key[key])
            selected = explicit.copy()
            todo = list(explicit)
            while todo:
                for i in deps[todo.pop()]:
                    if i not in selected:
                        selected.add(i)
                        todo.append(i)

        shapes = self._record_shapes()
        records = {}
        for i, keys in routes.items():
            if i not in selected:
                continue
            node = self._nodes[i]
            if shapes[i] != ():
                if shapes[i] and i in explicit:
                    if node.op == "fold":
                        raise StepCompileError(
                            f"step_program: record_first at {node.path} requires a scalar sample")
                    if node.stream.dtype == _np().dtype(bool) or node.op in ("lt", "le", "eq", "ne", "ge", "gt"):
                        raise StepCompileError(
                            f"step_program: record_first at {node.path} requires a scalar boolean sample; "
                            "add .all() or .any() to reduce its sample axes")
                continue
            records[node.path] = _FirstRecord(i, self._n_slots + len(records),
                                               tuple(key for key in keys if key != node.path))
        return records

    def _record_shapes(self) -> list[tuple[int, ...] | None]:
        # Torch broadcasts dense samples even where eager metadata is
        # conservative about wholly absent values or mismatched sample ranks.
        shapes: list[tuple[int, ...] | None] = []
        for node in self._nodes:
            shape = node.stream.shape
            args = [shapes[i] for i in node.args]
            if node.index in self._consts:
                shape = self._consts[node.index].d.shape
            elif node.op == "getitem":
                shape = node.run[1].shape
            elif node.op == "fold":
                event_shape = node.params["stream"].shape
                initial = node.params["initial"]
                init_shape = tuple(initial.shape) if hasattr(initial, "shape") else _np().shape(initial)
                shape = _bv.broadcast_shape(init_shape, event_shape)
            elif node.op in ("all", "any", "norm"):
                axis = node.params["axis"]
                if axis is None or args[0] == ():
                    shape = ()
                elif args[0] is not None:
                    dims = (axis,) if isinstance(axis, int) else axis
                    rank = len(args[0])
                    if all(-rank <= dim < rank for dim in dims):
                        dropped = {dim % rank for dim in dims}
                        shape = tuple(size for i, size in enumerate(args[0]) if i not in dropped)
            elif shape is None and args:
                shape = _bv.broadcast_shape(*args)
            shapes.append(shape)
        return shapes

    def _compile(self, root: Any, name: str, output_keys: Mapping[int, str]) -> int:
        """Add ``root`` and everything under it; return its node index.

        Raises :class:`StepCompileError` if a stream reads itself through its operands.
        A Behavior graph built with the public API cannot do that; one changed in place can,
        and without this check the walk would not end."""
        stack: List[Tuple[Any, str, bool]] = [(root, name, False)]
        open_ids: set = set()                               # expanded, operands not yet all added
        while stack:
            s, route, ready = stack.pop()
            if id(s) in self._ids:
                continue
            path = output_keys.get(id(s), route)
            if not ready:
                if id(s) in open_ids:
                    raise StepCompileError(
                        f"step_program: the expression graph has a cycle: {path} reads itself")
                open_ids.add(id(s))
                deps = self._deps(s, path)
                stack.append((s, route, True))
                for i in range(len(deps) - 1, -1, -1):
                    d = deps[i]
                    if id(d) not in self._ids:
                        stack.append((d, f"{route}/{_op_name(s)}.{i}", False))
                continue
            open_ids.discard(id(s))
            self._add(s, path)
        return self._ids[id(root)]

    def _deps(self, s: Any, path: str) -> List[Any]:
        """The streams a node reads (operands, a compiled event stream, a schedule's stream)."""
        if id(s) in self._input_ids or self._is_auto_input(s):
            return []
        e = getattr(s, "expr", None)
        if e is None:
            raise StepCompileError(f"step_program: cannot compile {_describe(s)} at {path}. "
                                   "List it in inputs= if it is a data source.")
        if self._torch is not None and e.op == "getitem" and len(e.operands) != 1:
            raise StepCompileError(f'step_program: getitem at {path} requires a constant key on backend="torch"; '
                                   'the NumPy backend supports Behavior-valued keys')
        deps = list(e.operands)
        if e.op == "hold":
            stream = e.params.get("stream")
            deps.append(stream)
        if e.op == "fold_timed":
            raise StepCompileError(f"step_program: does not support 'fold_timed' at {path}")
        if e.op == "fold":
            stream = e.params["stream"]
            return [stream] if _built_events(stream) else []
        for sched in (getattr(s, "schedule", None), e.params.get("schedule") if e.op == "on" else None):
            if isinstance(sched, _bv.EventTimes) and _built_events(sched.stream):
                deps.append(sched.stream)
        return deps

    def _is_auto_input(self, s: Any) -> bool:
        if not self._auto_inputs or not isinstance(s, Behavior) or s.expr is None:
            return False
        e = s.expr
        if e.op == "sampled":
            return True
        return e.op == "hold" and not _built_events(e.params.get("stream"))

    def _add(self, s: Any, path: str) -> None:
        idx = len(self._nodes)
        self._keep.append(s)
        if id(s) in self._input_ids or self._is_auto_input(s):
            name = self._input_ids.get(id(s))
            if name is None:
                src = s.expr.params.get("source")
                if src is None and s.expr.op == "hold":       # a held data event stream: its source
                    held = getattr(s.expr.params.get("stream"), "expr", None)
                    src = held.params.get("source") if held is not None else None
                name = src if isinstance(src, str) else None
            else:
                self._input_nodes[name] = idx
            node = _Node(idx, "input", s, (), path)
            node.run = name
            self._nodes.append(node)
            self._ids[id(s)] = idx
            return
        e = s.expr
        op = e.op
        if self._torch is not None and op not in self._tensor_ops:
            raise StepCompileError(f'step_program: backend="torch" does not support {op!r} at {path}')
        args = tuple(self._ids[id(o)] for o in e.operands)
        node = _Node(idx, op, s, args, path)
        self._nodes.append(node)
        self._ids[id(s)] = idx
        if op == "constant":
            value = e.params.get("value")
            if self._torch is None:
                self._consts[idx] = _ingest(value)
            else:
                constant = _copy(_ingest(value, keep_raw=False))
                if type(value) is int and constant.d.dtype.kind == "O":
                    self._large_int_constants[idx] = value
                else:
                    self._consts[idx] = constant
            return
        if op == "time":
            return
        if op == "fold":
            stream = e.params["stream"]
            if _built_events(stream):
                node.args = (self._ids[id(stream)],)
            reducer = _bv.fold_reducer(e.params["fn"])
            if self._torch is None:
                if reducer is None:
                    self.host_nodes.append(f"fold at {path}")
            else:
                if reducer is None:
                    raise StepCompileError(
                        f"step_program: backend=\"torch\" does not support 'fold' at {path} with this callback. "
                        f"Supported reducers: {_bv.FOLD_REDUCER_NAMES}")
                select = None
                initial = e.params["initial"]
                if node.args:
                    self._torch.check_rising_reducer(reducer, initial, path)
                elif reducer in ("max", "min"):
                    if not isinstance(initial, self._torch.torch.Tensor):
                        initial = _np().asarray(initial)
                    if (isinstance(initial, self._torch.torch.Tensor) or stream.dtype != initial.dtype
                            or stream.shape != initial.shape or initial.dtype.kind == "c"):
                        # Track the winning operand's representation for heterogeneous host logs.
                        select = e.params["fn"]
                node.run = (reducer, select)
            node.slot = self._new_slot()
            return
        if op == "sampled" or (op == "hold" and not _built_events(e.params.get("stream"))):
            raise StepCompileError(
                f"step_program: {_describe(s)} at {path} is a data source; list it in inputs= "
                "(or pass inputs=None to take every sampled and held source)")
        if op in _POINTWISE:
            if self._torch is None and all(a in self._consts for a in args):
                # A constant subgraph: evaluate it once.
                self._consts[idx] = _ingest(s.at(0.0))
                return
            if self._torch is None:
                self._compile_pointwise(node)
            elif op == "getitem":
                node.run = self._torch.compile_getitem(e.params["key"], e.operands[0].shape, path)
            elif op == "between":
                tolerance = _ingest(e.params["tol"], keep_raw=False)
                node.run = Masked(tolerance.d, tolerance.k)
            elif op == "norm":
                axis = e.params["axis"]
                if axis is not None and not isinstance(axis, int):
                    raise StepCompileError(f"step_program: norm at {path} requires an integer axis or None")
            elif op == "default":
                sample, fill = map(_meta, e.operands)
                dtype = self._torch.default_dtype(sample, fill, path)
                node.run = (dtype if sample.shape is not None else None, fill)
            elif op in self._torch_binary_arithmetic:
                checks = []
                for position, arg in enumerate(args):
                    operand = self._nodes[arg]
                    while operand.op == "on":
                        operand = self._nodes[operand.args[0]]
                    value = operand.params.get("value") if operand.op == "constant" else None
                    if type(value) is int:
                        other = self._nodes[args[1 - position]].stream
                        if other.shape and other.dtype is not None:
                            self._torch.check_weak_int(value, _np().dtype(other.dtype))
                        checks.append((position, value))
                if checks:
                    self._weak_int_checks[idx] = tuple(checks)
            return
        if op == _FROZEN:
            if self._reads_time(node):
                raise StepCompileError(
                    f"step_program: frozen_after at {path} reads Behavior.time(); the step form keeps the "
                    "operand's value at the last step before the cutoff, which equals offline only for "
                    "sample-and-hold operands")
            if args[0] in self._consts:
                self._consts[idx] = self._consts[args[0]]
                return
            node.slot = self._new_slot()
            self._frozen_sources[idx] = self._sources(node)
            return
        if op in _FOLDS:
            if op == "hold":
                stream = e.params["stream"]
                node.args = (self._ids[id(stream)],)
            if op in ("scan",):
                self.host_nodes.append(f"scan at {path}")
            if self._torch is not None and op == "prev" and e.params["initial"] is not None:
                sample = e.operands[0]
                initial = self._torch.ingest(e.params["initial"], self._torch.torch.device("cpu"))
                dtype = self._torch._numpy_dtype(initial.data.dtype)
                if (sample.shape != initial.data.shape or sample.dtype is None
                        or not _np().can_cast(dtype, sample.dtype, casting="safe")):
                    raise StepCompileError(
                        f'step_program: prev at {path} requires an initial value with the sample shape '
                        'and a dtype that casts safely to the sample dtype on backend="torch"')
                node.run = Masked(initial.data.clone(), initial.known.clone())
            node.slot = self._new_slot()
            node.group = self._group(s, path, node)
            return
        raise StepCompileError(f"step_program: cannot compile {_describe(s)} at {path}: step evaluation "
                               "does not support this operation yet")

    def _sources(self, node: _Node) -> List[_Schedule]:
        """The schedules of the inputs under ``node`` that reach it through pointwise nodes only.

        A memory node below is not followed: it changes only at its own schedule times, which the
        step check of ``schedule="own"`` already covers."""
        found: List[_Schedule] = []
        todo = [self._nodes[a] for a in node.args]
        seen = set()
        while todo:
            n = todo.pop()
            if n.index in seen:
                continue
            seen.add(n.index)
            if n.op == "input":
                sched = getattr(n.stream, "schedule", None)
                if sched is not None and not any(_bv.same_schedule(f.schedule, sched) for f in found):
                    found.append(_Schedule(sched, None))
                continue
            if n.slot is not None:
                continue
            todo.extend(self._nodes[a] for a in n.args)
        return found

    def _reads_time(self, node: _Node) -> bool:
        todo = [self._nodes[a] for a in node.args]
        seen = set()
        while todo:
            n = todo.pop()
            if n.index in seen:
                continue
            seen.add(n.index)
            if n.op == "time":
                return True
            todo.extend(self._nodes[a] for a in n.args)
        return False

    def _new_slot(self) -> int:
        n = sum(1 for x in self._nodes if x.slot is not None)
        return n

    def _group(self, s: Any, path: str, node: _Node) -> int:
        if node.op == "rising":
            sched = s.expr.operands[0].schedule
        elif node.op == "hold":
            sched = s.schedule
        else:
            sched = s.schedule
        if sched is None:
            raise StepCompileError(f"step_program: {node.op} at {path} has no sampling schedule")
        for i, other in enumerate(self.schedules):
            if _bv.same_schedule(other, sched):
                return i
        edge = None
        if isinstance(sched, _bv.EventTimes) and _built_events(sched.stream):
            edge = self._ids[id(sched.stream)]
        self.schedules.append(sched)
        self._groups.append(_Schedule(sched, edge))
        return len(self.schedules) - 1

    def _compile_pointwise(self, node: _Node) -> None:
        op, p, s = node.op, node.params, node.stream
        if op in _ARITH:
            fn = _ARITH[op]
            bounds = _bv.int_result_bounds(op, s.dtype, s.shape)
            divide = op == "truediv"
            node.run = lambda t, a, fn=fn, b=bounds, d=divide, op=op, dt=s.dtype: _k_binop(
                fn, a[0], a[1], divide=d, bounds=b, op=op, dtype=dt)
        elif op in _UNARY:
            fn = _UNARY[op]
            bounds = _bv.int_result_bounds(op, s.dtype, s.shape)
            node.run = lambda t, a, fn=fn, b=bounds, op=op, dt=s.dtype: _k_unop(fn, a[0], b, op, dt)
        elif op == "and":
            node.run = lambda t, a: _and3(a[0], a[1])
        elif op == "or":
            node.run = lambda t, a: _or3(a[0], a[1])
        elif op == "not":
            node.run = lambda t, a: _not3(a[0])
        elif op == "between":
            tol, lo, hi = p["tol"], bool(p["has_lo"]), bool(p["has_hi"])
            node.run = lambda t, a: _k_between(a[0], *a[1:], tol=tol, has_lo=lo, has_hi=hi)
        elif op == "clip":
            lo, hi = bool(p["has_lo"]), bool(p["has_hi"])
            node.run = lambda t, a: _k_clip(a[0], *a[1:], has_lo=lo, has_hi=hi)
        elif op in ("is_set", "is_missing"):
            inv = op == "is_missing"
            node.run = lambda t, a: _k_is_set(a[0], inv)
        elif op in ("all", "any"):
            axis = p.get("axis")
            node.run = lambda t, a, op=op: _k_all_any(op, a[0], axis)
        elif op in ("sum", "max", "min", "mean", "norm"):
            axis = p.get("axis")
            if axis is not None and not isinstance(axis, int):
                raise StepCompileError(f"step_program: {op} at {node.path} has axis={axis!r}; numeric "
                                       "reductions take an integer axis or None (as offline)")
            node.run = lambda t, a, op=op: _k_reduce_num(op, a[0], axis)
        elif op == "single":
            node.run = lambda t, a: _k_single(a[0])
        elif op == "getitem":
            if len(node.args) == 2:
                node.run = lambda t, a: _k_getitem_dynamic(a[0], a[1])
            else:
                key = p.get("key")
                node.run = lambda t, a: _k_getitem(a[0], key)
        elif op == "default":
            if node.args[1] not in self._consts:
                raise StepCompileError(f"step_program: default at {node.path} has a fill that is not a "
                                       "constant; step evaluation supports constant fills only")
            x, fill = s.expr.operands
            dtype, shape = _bv.default_meta(_meta(x), _meta(fill))
            fill_value = fill.expr.params.get("value") if fill.expr is not None and fill.expr.op == "constant" \
                else fill.at(0.0)
            node.run = lambda t, a: _k_default(a[0], fill_value, dtype, shape)
        elif op == "stack":
            items = s.expr.operands
            target = _bv.stack_shape(p.get("shape"))
            metas = tuple(_meta(v) for v in items)
            dtype, _ = _bv.stack_meta(metas, target)
            shapes = {m.shape for m in metas}
            item_shape = next(iter(shapes)) if len(shapes) == 1 else None
            missing = p.get("missing", "none")
            node.run = lambda t, a: _k_stack(a, shape=target, missing=missing, dtype=dtype, item_shape=item_shape)
        elif op == "apply":
            fn, pm, miss = p["fn"], bool(p.get("pass_missing")), p.get("missing", "none")
            self.host_nodes.append(f"apply({getattr(fn, '__name__', repr(fn))}) at {node.path}")
            node.run = lambda t, a: _k_apply(a, fn, pm, miss)
        elif op == "on":
            node.run = lambda t, a: a[0]
        else:  # pragma: no cover - guarded by _POINTWISE
            raise StepCompileError(f"step_program: cannot compile {op!r} at {node.path}")

    # run --------------------------------------------------------------------------------------

    def init(self) -> StepState:
        """The state before the first step."""
        return StepState(math.nan, tuple(_START for _ in range(self._n_slots)))

    def node_keys(self) -> dict[str, tuple[str, ...]]:
        """Map each recorded node's canonical key to every other route to it.

        Routes follow declared output order and include hidden dependencies
        such as a schedule's stream. A node with one route has no aliases.
        """
        return {key: record.aliases for key, record in self._first_records.items()}

    def first_ticks(self, state: BatchState) -> dict[str, FirstTicks]:
        """Read the records from a batch state without moving tensors to the host.

        Treat the returned tensors as immutable, like the state's row IDs.
        """
        if not isinstance(state, BatchState):
            raise TypeError("first_ticks(): state must be a BatchState")
        records = {}
        for key, record in self._first_records.items():
            slot = state.step.slots[record.slot]
            if slot is not _START:
                first_unknown, known_now, first_false = slot
                records[key] = FirstTicks(first_false, first_unknown, known_now)
        return records

    def step(self, state: StepState, t: float, columns: Mapping[str, Any],
             fires: Optional[Mapping[int, bool]] = None) -> Tuple[StepState, Any]:
        """Advance one tick: ``(state, out)``; ``state`` is not changed.

        ``columns`` maps every input name that an output reads to its value at ``t`` (public form or
        ``Masked``).
        ``fires`` (optional) maps a schedule index (``prog.schedules``) to whether memory nodes on
        that schedule update at ``t``; others follow the program's ``schedule`` mode.
        Torch holds restart when a non-scalar predicate changes shape. Use :meth:`step_batch`
        to preserve state for rows with stable identities when the batch changes.
        """
        if isinstance(state, BatchState):
            raise TypeError("step(): BatchState requires step_batch()")
        return self._step(state, t, columns, fires)

    def step_batch(self, state: BatchState | None, t: float, columns: Mapping[str, Any], *,
                   row_ids: Sequence[int | str] | ndarray | TorchTensor) -> tuple[BatchState, Any]:
        """Step a live Torch batch on one shared tick; pass ``state=None`` on the first tick.

        Each column and output has a leading row axis. Sample shape, broadcasting, and
        reduction axes exclude this axis. Use ``None`` for a column missing in every row, or
        ``Masked`` for missing elements. State follows the IDs present on consecutive ticks,
        not their positions. IDs absent for a tick lose their state, including on an empty tick.
        IDs are integers or strings. A one-dimensional NumPy array or Torch tensor can
        supply them. CUDA ID tensors stay on device, with host synchronization for exact
        ID comparisons and duplicate validation.

        A ``captured_at`` slot keeps the dtype and shape of its first capture and casts
        later captures to that dtype. Use a consistent sample shape across ticks.
        With ``skip_missing=True``, an all-``None`` column does not establish the slot's
        dtype or shape. For tensor-valued samples, keep the dtype and shape stable
        across wholly masked ticks because the masks are evaluated on device.
        """
        tensor = self._torch
        if tensor is None or self._schedule_mode != "tick":
            raise ValueError('step_batch requires backend="torch" and schedule="tick"')
        if state is not None and not isinstance(state, BatchState):
            raise TypeError("step_batch(): state must be a BatchState or None")
        previous = self.init() if state is None else state.step
        state_device = next((slot[0].device for slot in previous.slots if slot is not _START), None)
        ids, indices = tensor.batch_rows(row_ids, None if state is None else state.row_ids, state_device)
        if indices is not None and state_device is not None:
            slots = list(previous.slots)
            for node in self._nodes:
                if (node.slot is not None and slots[node.slot] is not _START
                        and (node.op != "fold" or node.args)):
                    slots[node.slot] = tensor.reorder_slot(node.op, slots[node.slot], indices)
            for record in self._first_records.values():
                if slots[record.slot] is not _START:
                    slots[record.slot] = tensor.reorder_slot("first_ticks", slots[record.slot], indices)
            previous = StepState(previous.t, tuple(slots))
        next_step, out = self._step(previous, t, columns, None, batch_size=len(ids))
        return BatchState(next_step, ids), out

    def _step(self, state: StepState, t: float, columns: Mapping[str, Any],
              fires: Optional[Mapping[int, bool]], batch_size: int | None = None) -> Tuple[StepState, Any]:
        t = float(t)
        if not math.isfinite(t):
            raise ValueError(f"step_program: t must be a finite number (got {t!r})")
        if not math.isnan(state.t) and not t > state.t:
            raise ValueError(
                f"step_program: times must increase strictly; got {t!r} after {state.t!r}. "
                "Replay collapses repeated times, keeping the last row (StepProgram.replay)."
            )
        inputs = {}
        for name, idx in self._input_nodes.items():
            if idx < 0:
                continue                                # declared, but no output reads it
            if name not in columns:
                raise KeyError(f"step_program: no column for input {name!r} at t={t!r}")
            inputs[name] = columns[name]
        values: List[Any] = [None] * len(self._nodes)
        tensor = self._torch
        device = None
        tick = None
        missing_columns: set[int] = set()
        if tensor is not None:
            previous = next((slot[0].device for slot in state.slots if slot is not _START), None)
            inputs, device = tensor.prepare(inputs, previous)
            # Oversized weak ints need the other operand's dtype before conversion.
            for idx, literal in self._large_int_constants.items():
                values[idx] = literal
            for idx, v in self._consts.items():
                constant = tensor.constant(idx, Masked(v.d, v.k), device)
                values[idx] = constant if batch_size is None else tensor.repeat_rows(constant, batch_size)
            if self._needs_tensor_time:
                tick = tensor.tick(t, device)
        else:
            for idx, v in self._consts.items():
                values[idx] = v
        for name, value in inputs.items():
            idx = self._input_nodes[name]
            if tensor is None:
                values[idx] = _ingest(value)
                continue
            if value is None:
                stream = self._nodes[idx].stream
                shape = () if batch_size is None else (batch_size, *(stream.shape or ()))
                sample = tensor.missing(shape, device, stream.dtype)
                missing_columns.add(id(sample))
            else:
                sample = tensor.ingest(value, device)
                if batch_size is not None and (not sample.data.ndim or sample.data.shape[0] != batch_size):
                    raise ValueError(f"step_batch: input {name!r} needs a leading batch dimension of {batch_size}")
            values[idx] = sample
        slots = list(state.slots)
        fired: Dict[int, bool] = {}
        tick_mode = self._schedule_mode == "tick"
        prev = -math.inf if math.isnan(state.t) else state.t
        if not tick_mode:
            self._check_skipped(prev, t, fires)
        for node in self._nodes:
            i = node.index
            if values[i] is not None:
                continue
            op = node.op
            args = [values[a] for a in node.args]
            if self._large_int_constants and op != "on" and i not in self._weak_int_checks:
                for arg in args:
                    if type(arg) is int:
                        raise OverflowError(f"Python integer {arg} exceeds Torch's integer range")
            if op == "time":
                if tensor is not None:
                    assert tick is not None
                    values[i] = tick if batch_size is None else tensor.repeat_rows(tick, batch_size)
                else:
                    np = _np()
                    values[i] = _V(np.asarray(t), np.asarray(True), True)
                continue
            if node.slot is None:
                if tensor is not None and i in self._weak_int_checks:
                    for position, literal in self._weak_int_checks[i]:
                        other = args[1 - position]
                        if isinstance(other, Masked) and id(other) not in missing_columns:
                            tensor.check_weak_int_tensor(literal, other.data, batched=batch_size is not None)
                        if type(args[position]) is not int:
                            continue
                        other = args[1 - position]
                        if not isinstance(other, Masked) or not (
                            other.data.is_floating_point() or other.data.is_complex()
                        ):
                            raise OverflowError(f"Python integer {literal} exceeds Torch's integer range")
                        constant = tensor.constant(node.args[position], Masked(float(literal), True), device)
                        args[position] = constant if batch_size is None else tensor.repeat_rows(constant, batch_size)
                if tensor is None:
                    values[i] = _nan_rule(node.run(t, args))
                    continue
                batched = batch_size is not None
                missing = id(args[0]) in missing_columns
                if op == "getitem":
                    shape, offsets = node.run
                    indices = tensor.constant(i, Masked(offsets, True), device).data
                    values[i] = tensor.getitem(args[0], indices, shape, missing=missing,
                                               batched=batched, path=node.path)
                elif op == "between":
                    tolerance = tensor.constant(i, node.run, device)
                    if batched:
                        tolerance = tensor.repeat_rows(tolerance, batch_size)
                    values[i] = tensor.between(args, tolerance, has_lo=node.params["has_lo"], batched=batched)
                elif op == "norm":
                    values[i] = tensor.norm(args[0], node.params["axis"], batched=batched)
                elif op == "default":
                    fill = self._nodes[node.args[1]]
                    dtype, fill_meta = node.run
                    if missing and not batched:
                        source = self._nodes[node.args[0]].stream
                        args[0] = tensor.missing(source.shape or (), device, source.dtype)
                    values[i] = tensor.default(
                        *args, dtype, fill_meta, missing=missing, batched=batched, path=node.path,
                        fill_is_none=fill.op == "constant" and fill.params["value"] is None)
                else:
                    values[i] = tensor.pointwise(op, args, node.params.get("axis"), batched=batched)
                continue
            if op == "fold":
                slot = slots[node.slot]
                initial = node.params["initial"]
                if args:
                    if tensor is None:
                        acc = initial if slot is _START else slot
                        if bool(args[0].d):
                            acc = node.params["fn"](acc, True)
                        slots[node.slot], v = acc, _fold_output(acc)
                    else:
                        slots[node.slot], v = tensor.fold_rising(
                            node.run[0], args[0].data, initial,
                            None if slot is _START else slot, batched=batch_size is not None)
                else:
                    slots[node.slot], v = self._step_logged_fold(node, slot, t, device)
                    if tensor is not None and batch_size is not None:
                        v = tensor.repeat_rows(v, batch_size)
                values[i] = v
                continue
            if op == _FROZEN:
                slot = slots[node.slot]
                if tensor is None:
                    v, slots[node.slot] = _frozen_after(node, t, args[0], slot,
                                                        None if tick_mode else self._frozen_sources[i])
                else:
                    cutoff = node.params["origin"] + node.params["T"]
                    if not tick_mode and prev <= cutoff < t:
                        _check_frozen_sources(node, prev, cutoff, self._frozen_sources[i])
                    slots[node.slot], v = tensor.frozen_after(
                        args[0], None if slot is _START else slot, update=t <= cutoff)
                values[i] = v
                continue
            g = node.group
            assert g is not None  # compile gives every fold node (a slot, not frozen) a group
            if g in fired:
                fire = fired[g]
            elif fires is not None and g in fires:
                fire = fired[g] = bool(fires[g])
            elif tick_mode:
                fire = fired[g] = True
            else:
                fire = fired[g] = self._groups[g].fires(t, values)
            if tensor is not None:
                slot = slots[node.slot]
                if op == "rising":
                    slots[node.slot], v = tensor.rising(
                        args[0], None if slot is _START else slot, fire=fire, batched=batch_size is not None)
                elif op == "prev":
                    sample = args[0]
                    missing = id(sample) in missing_columns
                    batched = batch_size is not None
                    if missing and not batched:
                        source = self._nodes[node.args[0]].stream
                        sample = tensor.missing(source.shape or (), device, source.dtype)
                    initial = None if node.run is None else tensor.constant(i, node.run, device)
                    if initial is not None and not missing:
                        tensor.check_prev_initial(initial, sample, node.path, batched=batched)
                    memory, v = tensor.prev(sample, None if slot is _START else slot, initial,
                                            fire=fire, batched=batched, missing=missing)
                    slots[node.slot] = _START if memory is None else memory
                elif op == "captured_at":
                    p = node.params
                    memory, v = tensor.captured_at(
                        args[0], None if slot is _START else slot,
                        eligible=fire and t >= p["origin"] + p["T"] - p["eps"],
                        skip_missing=p.get("skip_missing", False), batched=batch_size is not None,
                        missing=id(args[0]) in missing_columns)
                    slots[node.slot] = _START if memory is None else memory
                elif fire:
                    shape = node.stream.shape
                    batched = batch_size is not None
                    if batched and shape is not None:
                        shape = (batch_size, *shape)
                    memory = None if slot is _START else slot[0]
                    if op == "accumulated_when":
                        assert tick is not None
                        slots[node.slot], v = tensor.accumulated_when(
                            args, tick.data, None if slot is _START else slot, shape=shape, batched=batched)
                    elif op == "latch":
                        slots[node.slot] = tensor.latch_step(args, memory, shape=shape, batched=batched)
                        v = slots[node.slot][1]
                    else:
                        assert tick is not None
                        since, v = tensor.hold_step(
                            args[0], tick.data, memory, duration=node.params.get("d"),
                            eps=node.params.get("eps", 0.0), shape=shape)
                        slots[node.slot] = (since, v)
                elif slot is _START:
                    v = tensor.ingest(None, device)
                else:
                    v = tensor.ingest(slot[1], device)
            else:
                v, slots[node.slot] = _FOLD_KERNELS[op](node, t, args, slots[node.slot], fire)
            values[i] = v
        if tensor is not None:
            if batch_size is not None and self._first_records:
                for record in self._first_records.values():
                    value = values[record.node]
                    if type(value) is int:
                        value = Masked(None, tensor.torch.ones(batch_size, device=device, dtype=tensor.torch.bool))
                    if value.known.ndim == 1:
                        slot = slots[record.slot]
                        slots[record.slot] = tensor.record_first(value, t, None if slot is _START else slot)
                    else:
                        slots[record.slot] = _START
            if self._large_int_constants:
                for i in self._out_index:
                    if type(values[i]) is int:
                        raise OverflowError(f"Python integer {values[i]} exceeds Torch's integer range")
            out = [Masked(values[i].data.clone(), values[i].known.clone()) for i in self._out_index]
        else:
            out = [_public_out(values[i]) for i in self._out_index]
        new_state = StepState(t, tuple(slots))
        if self._out_kind == "single":
            return new_state, out[0]
        if self._out_kind == "sequence":
            return new_state, out
        return new_state, dict(zip(self._out_names, out))

    def _step_logged_fold(self, node: _Node, slot: Any, t: float, device: TorchDevice | None) -> tuple:
        initial = node.params["initial"]
        events, start, stop, reset = _fold_events(node.params["stream"], t, None if slot is _START else slot[2])
        cursor = (stop, events[0][0], events[stop - 1][0]) if stop else (0, None, None)
        tensor = self._torch
        if tensor is None:
            acc = initial if reset else slot[0]
            for k in range(start, stop):
                acc = node.params["fn"](acc, events[k][1])
            return (acc, None, cursor), _fold_output(acc)

        acc = tensor.fold_value(initial, device) if reset else tensor.move_fold_value(slot[1], device)
        winner = initial if reset else slot[3]
        op, select = node.run
        for k in range(start, stop):
            raw = events[k][1]
            if op == "add" and (isinstance(raw, (list, tuple)) or isinstance(initial, (list, tuple))):
                raise TypeError("fold: use NumPy arrays for numeric operator.add. Python sequences concatenate.")
            event = tensor.fold_value(raw, device)
            if select is not None:
                left, right = acc[0].data, event[0].data
                heterogeneous = left.dtype != right.dtype or left.shape != right.shape or left.is_complex()
                if isinstance(winner, tensor.torch.Tensor) or isinstance(raw, tensor.torch.Tensor):
                    if heterogeneous:
                        raise TypeError("fold: max and min on tensor events require a common real dtype and shape")
                    if isinstance(raw, tensor.torch.Tensor):
                        winner = raw
                else:
                    selected = select(winner, raw)
                    if heterogeneous:
                        acc = event if selected is raw else acc
                        winner = selected
                        continue
                    winner = selected
            acc = tensor.reduce_event(op, acc, event)
        return (acc[0].data, acc, cursor, winner), tensor.fold_output(acc)

    def _check_skipped(self, prev: float, t: float, fires: Optional[Mapping[int, bool]]) -> None:
        """Refuse a step that passes over a time of a memory node's schedule (``schedule="own"``).

        Offline, a fold updates at every time of its schedule; a step program updates only at the
        times it is stepped at, so a skipped time would change the result with no error."""
        for g, grp in enumerate(self._groups):
            if grp.edge_node is not None or (fires is not None and g in fires):
                continue
            missed = grp.first_in(prev, t)
            if missed is not None:
                raise ValueError(
                    f"step_program: t={t!r} passes over time {missed!r} of schedule {g} "
                    f"({self.schedules[g]!r}) after the previous step ({prev!r}). With schedule=\"own\" "
                    "the caller must step at every time of every schedule in prog.schedules (their "
                    "union). Step at that time, pass fires= for that schedule, or use schedule=\"tick\" "
                    "when every memory node updates at every step.")

    def read_inputs(self, t: float) -> Dict[str, Any]:
        """Each input Behavior sampled at ``t`` (for replaying recorded inputs)."""
        return {name: b.at(t) for name, b in self.inputs.items()}

    def replay(self, times: Any, state: Optional[StepState] = None) -> Tuple[StepState, List[Any]]:
        """Step at each of ``times`` (sorted) with the inputs read offline; repeated times are collapsed.

        Returns the final state and the outputs at each distinct time.
        """
        state = self.init() if state is None else state
        outs = []
        last = None
        for t in times:
            t = float(t)
            if not math.isfinite(t):
                raise ValueError(f"StepProgram.replay: times must be finite numbers (got {t!r})")
            if last is not None and t == last:
                continue
            if last is not None and t < last:
                raise ValueError(f"StepProgram.replay: times must be sorted; got {t!r} after {last!r}")
            state, o = self.step(state, t, self.read_inputs(t))
            outs.append(o)
            last = t
        return state, outs


def _public_out(v: _V) -> Any:
    np = _np()
    # An input, constant or host result passed through unchanged is returned as it is, as
    # offline sampling returns it.
    value = v.raw if v.raw is not _NORAW and v.sel is None else _public(v)
    if isinstance(value, np.ndarray):
        return value.copy()
    return value


def _op_name(s: Any) -> str:
    e = getattr(s, "expr", None)
    return "opaque" if e is None else e.op


def _fold_events(stream: EventStream, t: float, cursor: tuple | None) -> tuple:
    """Find the next span using the same consumed-prefix checks as TimeFold."""
    read = stream.events
    events = read.pairs if isinstance(read, _RecordedEvents) else read()
    if events is None:
        raise ValueError("EventStream.fold: the sampling schedule returned None (unknown)")
    start, first, last = (0, None, None) if cursor is None else cursor
    reset = cursor is None or bool(start and (
        start > len(events) or events[0][0] != first or events[start - 1][0] != last))
    if reset:
        start, last = 0, None
    stop = start
    while stop < len(events):
        ts = events[stop][0]
        if ts > t:
            break
        if last is not None and ts < last:
            raise ValueError(f"EventStream.fold: times must be non-decreasing; got {ts!r} after {last!r}")
        stop += 1
        last = ts
    return events, start, stop, reset


def _fold_output(acc: Any) -> _V:
    """Keep the reducer's raw accumulator for the next event, and mask NaN on output."""
    return _ingest(_bv.nan_as_missing(acc))


def _outputs(outputs: Any) -> Tuple[str, List[str], List[Any]]:
    if not isinstance(outputs, list) and isinstance(outputs, Stream):
        return "single", ["out"], [outputs]
    if isinstance(outputs, Mapping):
        names = [str(k) for k in outputs]
        return "mapping", names, list(outputs.values())
    if isinstance(outputs, Sequence) and not isinstance(outputs, (str, bytes)):
        items = list(outputs)
        return "sequence", [str(i) for i in range(len(items))], items
    raise TypeError("step_program: outputs must be a Behavior, a rising() EventStream, a sequence or a mapping")


def _inputs(inputs: Any) -> Dict[str, Behavior]:
    if isinstance(inputs, Mapping):
        items = {str(k): v for k, v in inputs.items()}
    elif isinstance(inputs, Sequence) and not isinstance(inputs, (str, bytes)):
        items = {f"in{i}": v for i, v in enumerate(inputs)}
    else:
        raise TypeError("step_program: inputs must be None, a mapping of names to Behaviors, or a sequence")
    for name, b in items.items():
        if not isinstance(b, Behavior):
            raise TypeError(f"step_program: input {name!r} is not a Behavior (got {type(b).__name__})")
    return items


# ---------------------------------------------------------------------------
# Memory kernels: (node, t, args, slot, fires) -> (value, slot)
# ---------------------------------------------------------------------------


def _dt(slot_t_prev: float, t: float) -> float:
    return 0.0 if math.isnan(slot_t_prev) else t - slot_t_prev


def _fill_gate(node: _Node, v: _V) -> _V:
    """A gate fold's output with the gate's static shape (a scalar state before the first array sample)."""
    shape = node.stream.shape
    if not shape or not v.p or tuple(v.d.shape) == tuple(shape):
        return v
    np = _np()
    if v.d.ndim == 0:
        return _V(np.full(shape, v.d), np.ones(shape, dtype=bool), True)
    try:
        return _V(np.array(np.broadcast_to(v.d, shape)), np.ones(shape, dtype=bool), True)
    except ValueError:
        return v


def _k_held(node: _Node, t: float, args: List[_V], slot: Any, fire: bool) -> Tuple[_V, Any]:
    if not fire:
        return (_missing() if slot is _START else slot[2]), slot
    np = _np()
    since = math.nan if slot is _START else slot[1]
    vv, _ = _truth(args[0])
    since = np.where(vv, np.where(np.isnan(since), t, since), np.nan)
    with np.errstate(invalid="ignore"):
        held = np.where(vv, t - since, 0.0)
        if node.op == "held_for":
            d, eps = node.params["d"], node.params["eps"]
            res = vv & (held >= (d - eps))
        else:
            res = held
    res = np.asarray(res)
    v = _fill_gate(node, _V(res, np.ones(res.shape, dtype=bool), True))
    return v, (t, since, v)


def _k_accumulated(node: _Node, t: float, args: List[_V], slot: Any, fire: bool) -> Tuple[_V, Any]:
    if not fire:
        return (_missing() if slot is _START else slot[2]), slot
    np = _np()
    t_prev, acc = (math.nan, 0.0) if slot is _START else (slot[0], slot[1])
    dt = _dt(t_prev, t)
    vv, _ = _truth(args[0])
    base = np.asarray(acc, dtype=float)
    if len(args) > 1:
        rv, _ = _truth(args[1])
        base = np.where(rv, 0.0, base)
    acc = np.asarray(base + np.where(vv, float(dt), 0.0))
    v = _fill_gate(node, _V(acc, np.ones(acc.shape, dtype=bool), True))
    return v, (t, acc, v)


def _k_latch(node: _Node, t: float, args: List[_V], slot: Any, fire: bool) -> Tuple[_V, Any]:
    if not fire:
        return (_missing() if slot is _START else slot[1]), slot
    np = _np()
    prev = False if slot is _START else slot[0]
    vv, _ = _truth(args[0])
    prev_arr = np.asarray(prev, dtype=bool)
    if len(args) > 1:
        rv, _ = _truth(args[1])
        lat = vv | (prev_arr & ~rv)
    else:
        lat = vv | prev_arr
    lat = np.asarray(lat)
    v = _fill_gate(node, _V(lat, np.ones(lat.shape, dtype=bool), True))
    return v, (lat, v)


def _initial(node: _Node) -> _V:
    return _ingest(node.params.get("initial"))


def _k_prev(node: _Node, t: float, args: List[_V], slot: Any, fire: bool) -> Tuple[_V, Any]:
    if slot is _START:
        if not fire:
            return _initial(node), slot
        init = _initial(node)
        return init, (_copy(args[0]), init)
    last, out = slot
    if not fire:
        return out, slot
    return last, (_copy(args[0]), last)


def _wholly_missing(v: _V) -> bool:
    if not v.p:
        return True
    if v.d.ndim and v.d.size == 0:
        return False
    return not bool(v.k.any())


def _k_captured(node: _Node, t: float, args: List[_V], slot: Any, fire: bool) -> Tuple[_V, Any]:
    if slot is not _START:
        return slot, slot
    if not fire:
        return _missing(), slot
    p = node.params
    cutoff = p["origin"] + p["T"] - p["eps"]
    v = args[0]
    take = t >= cutoff and not (p.get("skip_missing", False) and _wholly_missing(v))
    if not take:
        return _missing(), slot
    v = _copy(v)
    return v, v


def _frozen_after(node: _Node, t: float, v: _V, slot: Any, sources: Optional[Sequence[Any]]) -> Tuple[_V, Any]:
    """The operand's value at the last step at or before the cutoff; ``slot`` is ``(t_last, value)``.

    ``sources`` are the schedules the operand's value changes at (``None``: not checked). On the
    first step after the cutoff, a source time in ``(t_last, cutoff]`` means the operand may have
    changed after the last step before the cutoff, so the step form would differ from offline."""
    p = node.params
    cutoff = p["origin"] + p["T"]
    if t <= cutoff:
        v = _copy(v)
        return v, (t, v)
    t_last, held = (-math.inf, _missing()) if slot is _START else slot
    if t_last == math.inf:
        return held, slot
    _check_frozen_sources(node, t_last, cutoff, sources)
    return held, (math.inf, held)                      # checked once; t_last = inf marks it


def _check_frozen_sources(node: _Node, t_last: float, cutoff: float,
                          sources: Optional[Sequence[Any]]) -> None:
    for g in sources or ():
        missed = g.first_in(t_last, cutoff, closed=True)
        if missed is not None:
            raise ValueError(
                f"step_program: frozen_after at {node.path} keeps the operand's value at the last step at "
                f"or before the cutoff {cutoff!r}, but its operand changes at {missed!r}, after that step "
                f"({t_last!r}). Step at every input time up to the cutoff.")


def _k_last_when(node: _Node, t: float, args: List[_V], slot: Any, fire: bool) -> Tuple[_V, Any]:
    held = _initial(node) if slot is _START else slot
    if not fire:
        return held, slot
    gv, _ = _truth(args[1])
    if gv.ndim != 0:
        raise TypeError("Behavior.last_when needs a scalar boolean value (got an array value)")
    if bool(gv):
        held = _copy(args[0])
    return held, held


def _k_running(node: _Node, t: float, args: List[_V], slot: Any, fire: bool) -> Tuple[_V, Any]:
    acc = _missing() if slot is _START else slot
    if not fire:
        return acc, slot
    np = _np()
    v = _compact(args[0])
    if not v.p:
        return acc, acc
    if not acc.p:
        acc = _copy(v)
        return acc, acc
    a, b = _scalar_operand(v), _scalar_operand(acc)
    kind = "max" if node.op == "running_max" else "min"
    if _bv._int_pair(a, b):
        r = np.asarray(int(max(a, b)) if kind == "max" else int(min(a, b)))
        acc = _V(r, np.asarray(True), True)
        return acc, acc
    fn = np.maximum if kind == "max" else np.minimum
    dv = _bv._weak_as(a, np.asarray(v.d), np.asarray(acc.d))
    da = _bv._weak_as(b, np.asarray(acc.d), np.asarray(v.d))
    kv, ka = v.k, acc.k
    new = np.asarray(np.where(kv & ka, fn(dv, da), np.where(kv, dv, da)))
    known = np.asarray(kv | ka)
    if new.ndim == 0:
        acc = _V(new, known, bool(known)) if bool(known) else _missing()
    else:
        acc = _V(new, np.broadcast_to(known, new.shape).copy(), True)
    return acc, acc


def _k_rising(node: _Node, t: float, args: List[_V], slot: Any, fire: bool) -> Tuple[_V, Any]:
    np = _np()
    last = False if slot is _START else slot
    if not fire:
        return _V(np.asarray(False), np.asarray(True), True), slot
    cv, _ = _truth(args[0])
    if cv.ndim != 0:
        raise TypeError("Behavior.rising needs a scalar boolean value (got an array value)")
    cur = bool(cv)
    edge = cur and not last
    return _V(np.asarray(edge), np.asarray(True), True), cur


def _k_hold(node: _Node, t: float, args: List[_V], slot: Any, fire: bool) -> Tuple[_V, Any]:
    held = _initial(node) if slot is _START else slot
    edge = args[0]
    if edge.p and bool(edge.d):
        held = _ingest(True)
    return held, held


def _k_scan(node: _Node, t: float, args: List[_V], slot: Any, fire: bool) -> Tuple[_V, Any]:
    initial = node.params.get("initial")
    if slot is _START:
        if not fire:
            return _ingest(initial), slot
        t_prev, acc = math.nan, initial
    else:
        t_prev, acc, out = slot
        if not fire:
            return out, slot
    acc = node.params["fn"](acc, t, _dt(t_prev, t), _bv.nan_as_missing(_host(args[0])))
    out = _ingest(acc)
    return out, (t, acc, out)


_FOLD_KERNELS: Dict[str, Callable[..., Tuple[_V, Any]]] = {
    "held_time": _k_held,
    "held_for": _k_held,
    "accumulated_when": _k_accumulated,
    "latch": _k_latch,
    "prev": _k_prev,
    "captured_at": _k_captured,
    "last_when": _k_last_when,
    "running_max": _k_running,
    "running_min": _k_running,
    "rising": _k_rising,
    "hold": _k_hold,
    "scan": _k_scan,
}


def step_program(outputs: Any, inputs: Any = None, *, schedule: str = "own",
                 backend: Literal["numpy", "torch"] = "numpy", device: str | TorchDevice | None = None,
                 record_first: bool | Collection[str] = False) -> StepProgram:
    """Compile a Stream graph into a pure per-step program (see the module text).

    ``outputs`` is a Behavior (or a ``rising()`` EventStream), a sequence or a mapping of them;
    ``step`` returns the outputs in the same structure. ``inputs`` maps names to the Behaviors the
    caller fills at each step (``None``: every ``Behavior.sampled`` and ``Behavior.hold`` source).
    ``schedule="own"`` updates each memory node at the times of its own sampling schedule;
    ``schedule="tick"`` updates every memory node at every step.

    ``backend="torch"`` supports constants, time, addition, subtraction, multiplication,
    true division, negation, absolute value, comparisons (using PyTorch dtype promotion),
    boolean logic, ``all``, ``any``, ``between``, ``norm``, ``getitem``, ``default``, ``prev``,
    missingness checks, ``on``, ``held_time``, ``held_for``, ``latch``, ``captured_at``,
    ``frozen_after``, ``accumulated_when``, ``rising``, and ``fold`` with
    ``operator.add``, ``max``, ``min``, ``numpy.add``, ``numpy.maximum`` or
    ``numpy.minimum``. Logged folds consume every event with timestamp ``<= t``
    in logged order. A live fold over ``rising()`` consumes the ``True`` events
    separately for each row. It requires an initial value whose dtype and shape
    remain valid after an event. The NumPy backend can also run custom ``fold``
    callbacks. ``fold_timed`` is available for direct sampling. Unsupported nodes raise
    :class:`StepCompileError` with the node key. Inputs can also be tensors or DLPack producers. Outputs are
    ``Masked(data, known)`` with tensors, including for scalars, so reading an output does not
    require transferring it to the host. ``device=None`` uses the input tensors' device, then
    the temporal state device, then CPU. Pass ``device=`` to pin the program to one device.
    Hold and accumulation kernels require float64 support on that device.

    Torch ``getitem`` requires a per-row result shape fixed at compile time.
    Use constant integers, slices, Ellipsis, None, tuples of these indices,
    or constant integer index arrays. The NumPy backend supports boolean
    masks, Behavior-valued keys, and data-dependent shapes. Those forms
    raise :class:`StepCompileError` with the node key on Torch.
    Indexing and norm axes are relative to a single sample.
    Torch ``default(fill)`` requires the NumPy-promoted dtype to represent every
    value of the sample dtype exactly. For example, a floating-point fill can
    promote int32 to float64 exactly, while int64 and uint64 require a fill of
    their own dtype or the NumPy backend. A lossy promotion raises
    :class:`StepCompileError` with the node key during compilation or at the
    first tick that supplies a previously unknown sample dtype.
    Torch ``prev(initial=None)`` starts unknown. A non-None initializer
    must match the sample shape exactly (scalar for a scalar sample) and
    cast safely to the sample dtype, or compilation raises
    :class:`StepCompileError`.

    Torch division by zero marks the affected elements unknown. NumPy ``step()``
    raises ``ZeroDivisionError`` for zero divisors in scalar pairs. A weak Python int
    constant outside the range of an integer array operand raises ``OverflowError``.
    Integer overflow in runtime tensor arithmetic wraps. Complex arithmetic on CPU
    and CUDA, and integer scalar division on CUDA, can differ from NumPy by a few
    units in the last place. For finite, well-scaled results, use a relative
    tolerance of four machine epsilons at the result precision.

    ``record_first=True`` records every row-scalar node in a Torch tick
    program. A collection of output names or node keys selects their
    subtrees. Reduce an explicitly selected boolean array with ``.all()``
    or ``.any()``. Use :meth:`StepProgram.node_keys` to find aliases and
    :meth:`StepProgram.first_ticks` to read a batch state's records.
    A node key starts at its output name and adds ``/op.i`` per dependency,
    where ``i`` is its position, including schedule and stream dependencies.
    The first route in declared output order is canonical unless the node
    is an output, in which case it uses the bare output name. Keys are
    stable for a fixed outputs mapping. Edits outside a node's subtree
    preserve its key when the route is unchanged. Inserting an earlier
    sibling shifts positional segments. Name a check as its own output
    to give it a stable label. Output names cannot contain ``/`` or ``.``.
    """
    return StepProgram(outputs, inputs, schedule=schedule, backend=backend, device=device, record_first=record_first)
