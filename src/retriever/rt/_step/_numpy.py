"""NumPy values and kernels for per-step stream programs."""

from __future__ import annotations


import math
import operator
from enum import Enum
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from retriever._internal import sample_values as _samples
from retriever._internal.optional import np_module
from retriever.flow import _behavior_values as _bv
from retriever.rt._step._inputs import _INPUT_KINDS, _cast_array, _cast_scalar, checks_dtype
from retriever.rt._step._types import Masked

if TYPE_CHECKING:
    from retriever.rt._step.program import _Node


# ---------------------------------------------------------------------------
# Values: data, known, present, dense selection, and the public form (raw)
# ---------------------------------------------------------------------------

class _Marker(Enum):
    """Identity markers carried by copied and serialized step states."""

    NORAW = "noraw"
    START = "start"


_NORAW = _Marker.NORAW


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

    def __reduce__(self) -> tuple:
        return _V, (self.d, self.k, self.p, self.sel, self.raw)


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


def _ingest_admitted(value: Any) -> _V:
    """Use the dtype and mask already established by strict admission."""
    if isinstance(value, Masked):
        data, known = value
        return _V(data, known, data.ndim != 0 or bool(known))
    return _V(value, _np().ones(value.shape, dtype=bool), True)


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
             mask_zero_divisor: bool = False, bounds: Optional[Tuple[int, int]] = None,
             op: str = "", dtype: Any = None) -> _V:
    """``fn(a, b)`` elementwise; missing in, missing out."""
    np = _np()
    a, b, sel = _align(a, b)
    if not (a.p and b.p):
        return _missing()
    x, y = _scalar_operand(a), _scalar_operand(b)
    x, y = _bv._big_int_as(x, y), _bv._big_int_as(y, x)
    if mask_zero_divisor and a.d.ndim == b.d.ndim == 0 and y == 0:
        return _missing()
    with np.errstate(all="ignore"):
        r = fn(x, y)
    if bounds is not None and type(r) is int and not bounds[0] <= r <= bounds[1]:
        _bv.int_overflow(op, r, dtype)
    if isinstance(r, np.ma.MaskedArray):
        r = np.ma.getdata(r)
    r = np.asarray(r)
    k = np.broadcast_to(a.k & b.k, r.shape) if r.shape != () or a.k.shape or b.k.shape else a.k & b.k
    if mask_zero_divisor:
        k = k & (b.d != 0)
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


def _public_out(v: _V) -> Any:
    np = _np()
    # An input, constant or host result passed through unchanged is returned as it is, as
    # offline sampling returns it.
    value = v.raw if v.raw is not _NORAW and v.sel is None else _public(v)
    if isinstance(value, np.ndarray):
        return value.copy()
    return value


def _fold_output(acc: Any) -> _V:
    """Keep the reducer's raw accumulator for the next event, and mask NaN on output."""
    return _ingest(_bv.nan_as_missing(acc))


_START = _Marker.START


def _record_first(value: _V, t: float, slot: tuple, dtype: Any, path: str) -> tuple:
    if value.d.ndim:
        raise ValueError(f"step_program: record_first at {path} requires a scalar sample")
    known = bool(value.k)
    first_unknown, _, first_false = (math.nan, False, None) if slot is _START else slot
    if not known and math.isnan(first_unknown):
        first_unknown = t
    is_bool = value.d.dtype.kind == "b" if known else dtype == bool or first_false is not None
    if is_bool:
        first_false = math.nan if first_false is None else first_false
        if known and not bool(value.d) and math.isnan(first_false):
            first_false = t
    else:
        first_false = None
    return first_unknown, known, first_false


def _batch_first_ticks(rows: list[tuple], dtype: Any) -> tuple:
    np = _np()
    unknown = np.asarray([row[0] for row in rows], dtype=np.float64)
    known = np.asarray([row[1] for row in rows], dtype=bool)
    times = [row[2] for row in rows]
    first_false = None
    if (not rows and dtype == bool) or any(time is not None for time in times):
        first_false = np.asarray([math.nan if time is None else time for time in times], dtype=np.float64)
    return unknown, known, first_false


def _exact_output_data(row: _V, dtype: Any) -> Any:
    """Cast known output values to the declared dtype if the cast is exact."""
    if row.d.dtype == dtype:
        return row.d
    np = _np()
    allowed, expected = _INPUT_KINDS[dtype.kind]
    known = row.d[row.k]
    if known.dtype.kind == "O":
        cast = np.empty(known.shape, dtype=dtype)
        for i, value in enumerate(known):
            value, reason = _cast_scalar(value, dtype, allowed, expected, np)
            if reason is not None:
                return None
            cast[i] = value
    elif known.size:
        if dtype.kind in "iu" and known.dtype.kind == "f":
            if not np.equal(known, np.trunc(known)).all():
                return None
            allowed += "f"
        cast, reason = _cast_array(known, dtype, allowed, expected, np)
        if reason is not None:
            return None
    else:
        cast = known
    data = np.zeros(row.d.shape, dtype=dtype)
    data[row.k] = cast
    return data


def _batch_output(rows: list[_V], stream: Any, *, strict: bool = False) -> Masked:
    np = _np()
    rows = [_compact(row) for row in rows]
    present = next((row for row in rows if row.p), None)
    shape = (stream.shape or ()) if present is None else present.d.shape
    if any(row.p and row.d.shape != shape for row in rows):
        raise ValueError("step_batch: each output needs the same sample shape across rows")
    prepared = None
    if present is None:
        dtype = stream.dtype
    else:
        dtypes = [row.d.dtype for row in rows if row.p]
        dtype = None
        if strict:
            if all(d == present.d.dtype for d in dtypes):
                dtype = present.d.dtype
            declared = stream.dtype
            if checks_dtype(declared) and dtype != declared:
                candidates = [_exact_output_data(row, declared) for row in rows if row.p]
                if all(value is not None for value in candidates):
                    dtype, prepared = declared, iter(candidates)
        if dtype is None:
            dtype = np.result_type(*dtypes)
            if dtype.kind in "fc":
                # Compare integer values as integers so NumPy's comparison
                # cannot round them to the same floating-point value.
                float_dtype = np.empty((), dtype=dtype).real.dtype
                for row in rows:
                    if row.p and row.d.dtype.kind in "iu":
                        _, reason = _cast_array(row.d[row.k], float_dtype, "iu", "integer", np)
                        if reason is not None:
                            raise ValueError(f"step_batch: output precision: {reason}")
    data = np.zeros((len(rows), *shape), dtype=dtype)
    known = np.zeros(data.shape, dtype=bool)
    for i, row in enumerate(rows):
        if row.p:
            data[i], known[i] = row.d if prepared is None else next(prepared), row.k
    return Masked(data, known)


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


def _k_running(node: _Node, t: float, args: List[_V], slot: Any, fire: bool, *,
               strict: bool = False) -> Tuple[_V, Any]:
    acc = _missing() if slot is _START else slot
    if not fire:
        return acc, slot
    np = _np()
    v = _compact(args[0])
    if not v.p:
        return acc, acc
    if not acc.p:
        acc = _copy(v)
    else:
        a, b = _scalar_operand(v), _scalar_operand(acc)
        kind = "max" if node.op == "running_max" else "min"
        if _bv._int_pair(a, b):
            r = np.asarray(int(max(a, b)) if kind == "max" else int(min(a, b)))
            acc = _V(r, np.asarray(True), True)
        else:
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
    if strict and acc.p and checks_dtype(node.stream.dtype):
        cast = _exact_output_data(acc, node.stream.dtype)
        if cast is not None:
            acc.d = cast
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


# ---------------------------------------------------------------------------
# Vectorized batch values and kernels (leading axis = batch lanes)
# ---------------------------------------------------------------------------


class _BV:
    """One batched value inside a vectorized NumPy step.

    ``d`` and ``k`` always have a leading batch axis of length ``B`` (or ``1`` for
    broadcastable constants, ``time``, and wholly missing columns). ``scalar`` holds
    the Python scalar when the value is a 0-d constant or ``time`` so NumPy preserves
    NEP 50 weak-scalar typing.
    """

    __slots__ = ("d", "k", "scalar")

    def __init__(self, d: Any, k: Any, scalar: Any = None):
        self.d = d
        self.k = k
        self.scalar = scalar


def _batch_const(v: _V) -> _BV:
    np = _np()
    if not v.p:
        return _BV(np.zeros((1,), dtype=float), np.zeros((1,), dtype=bool))
    if v.d.ndim == 0:
        return _BV(v.d.reshape((1,)), v.k.reshape((1,)), v.d.item())
    return _BV(v.d[None, ...], v.k[None, ...])


def _batch_align(a: _BV, b: _BV) -> Tuple[Any, Any, Any, Any]:
    ad, ak, bd, bk = a.d, a.k, b.d, b.k
    if ad.ndim < bd.ndim:
        shape = (ad.shape[0],) + (1,) * (bd.ndim - ad.ndim) + ad.shape[1:]
        ad, ak = ad.reshape(shape), ak.reshape(shape)
    elif bd.ndim < ad.ndim:
        shape = (bd.shape[0],) + (1,) * (ad.ndim - bd.ndim) + bd.shape[1:]
        bd, bk = bd.reshape(shape), bk.reshape(shape)
    return ad, ak, bd, bk


def _batch_nan_rule(d: Any, k: Any) -> Tuple[Any, Any]:
    if d.dtype.kind in "fc" and d.size:
        nan = _np().isnan(d)
        if nan.any():
            k = k & ~nan
    return d, k


def _batch_arith(node: _Node, fn: Callable[[Any, Any], Any], args: List[_BV],
                 prev_predicates: set[int]) -> _BV:
    a, b = args
    # An initializer or the other operand can itself be floating point.
    # Compare exactly on first and stable ticks as well as on row changes.
    if not prev_predicates.isdisjoint(node.args) and a.d.dtype != b.d.dtype and (
        _prev_needs_exact_merge(a.d.dtype, b.d.dtype) or _prev_needs_exact_merge(b.d.dtype, a.d.dtype)
    ):
        if a.scalar is None:
            a = _BV(a.d.astype(object), a.k)
        else:
            b = _BV(b.d.astype(object), b.k)
    div = node.op == "truediv"
    return _batch_binop(fn, a, b, divide=div, mask_zero_divisor=div)


def _batch_binop(fn: Callable[[Any, Any], Any], a: _BV, b: _BV, *, divide: bool = False,
                 mask_zero_divisor: bool = False) -> _BV:
    np = _np()
    if a.scalar is not None and b.scalar is not None:
        x, y = a.scalar, b.scalar
        ak, bk = a.k, b.k
        if mask_zero_divisor and y == 0:
            return _BV(np.zeros((1,), dtype=float), np.zeros((1,), dtype=bool))
        with np.errstate(all="ignore"):
            r = np.asarray(fn(x, y)).reshape((1,))
        k = ak & bk
        d, k = _batch_nan_rule(r, k)
        return _BV(d, k)
    if b.scalar is not None:
        ad, ak, bd, bk = a.d, a.k, b.scalar, b.k
        if ad.ndim > 1:
            bk = bk.reshape((1,) * ad.ndim)
        x, y = ad, bd
    elif a.scalar is not None:
        ad, ak, bd, bk = a.scalar, a.k, b.d, b.k
        if bd.ndim > 1:
            ak = ak.reshape((1,) * bd.ndim)
        x, y = ad, bd
    else:
        ad, ak, bd, bk = _batch_align(a, b)
        x, y = ad, bd
    with np.errstate(all="ignore"):
        r = np.asarray(fn(x, y))
    k = np.broadcast_to(ak & bk, r.shape)
    if mask_zero_divisor:
        if b.scalar is not None:
            if b.scalar == 0:
                k = np.zeros(r.shape, dtype=bool)
        else:
            k = k & (bd != 0)
    if divide:
        a_mask_rows = (
            ~a.k.all(axis=tuple(range(1, a.k.ndim))).reshape((a.k.shape[0],) + (1,) * (r.ndim - 1))
            if a.scalar is None and a.d.ndim > 1 else None
        )
        b_mask_rows = (
            ~b.k.all(axis=tuple(range(1, b.k.ndim))).reshape((b.k.shape[0],) + (1,) * (r.ndim - 1))
            if b.scalar is None and b.d.ndim > 1 else None
        )
        if a_mask_rows is not None and b_mask_rows is not None:
            masked_rows = a_mask_rows | b_mask_rows
        else:
            masked_rows = a_mask_rows if a_mask_rows is not None else b_mask_rows
        if masked_rows is not None and bool(masked_rows.any()):
            with np.errstate(all="ignore"):
                tiny = np.finfo(float).tiny
                bad = (np.absolute(np.asarray(x)) * tiny >= np.absolute(np.asarray(y))) | ~np.isfinite(r)
            k = k & ~(np.broadcast_to(bad, r.shape) & np.broadcast_to(masked_rows, r.shape))
    d, k = _batch_nan_rule(r, np.asarray(k))
    return _BV(d, k)


_EXACT_INT = 2 ** 53
_CMP_OPS = frozenset(("lt", "le", "gt", "ge", "eq", "ne"))


def _float64_exact(v: _BV) -> bool:
    """True when ``v`` combines with float64 exactly as the Python scalar the reference uses."""
    np = _np()
    if v.scalar is not None:
        x = v.scalar
        return type(x) is float or (type(x) in (int, bool) and abs(x) <= _EXACT_INT)
    return v.d.dtype == np.float64


def _lane_operand(v: _BV, i: int) -> Any:
    if v.scalar is not None:
        return v.scalar
    val = v.d[i if v.d.shape[0] != 1 else 0]
    return val.item() if hasattr(val, "item") else val


def _lane_known(v: _BV, i: int) -> bool:
    return bool(v.k[i if v.k.shape[0] != 1 else 0])


def _lanes_to_bv(values: List[Any], known: List[bool], dtype: Any = None) -> _BV:
    np = _np()
    present = [v for v in values if v is not None]
    if not present:
        dt = dtype if dtype is not None and checks_dtype(dtype) else float
        return _BV(np.zeros((len(values),), dtype=dt), np.zeros((len(values),), dtype=bool))
    proto = np.asarray(present)
    fill = proto.dtype.type(0)
    d = np.asarray([fill if v is None else v for v in values], dtype=proto.dtype)
    k = np.asarray(known, dtype=bool)
    d, k = _batch_nan_rule(d, k)
    return _BV(d, k)


def _batch_scalar_binop(fn: Callable[[Any, Any], Any], a: _BV, b: _BV, batch_size: int, *,
                        mask_zero_divisor: bool, bounds: Optional[Tuple[int, int]], op: str,
                        dtype: Any) -> _BV:
    """A binary operator on scalar samples, with the reference's Python-scalar semantics."""
    np = _np()
    if (_float64_exact(a) and _float64_exact(b) and (a.scalar is None or b.scalar is None)) or (
        op in _CMP_OPS and a.scalar is None and b.scalar is None
        and a.d.dtype == b.d.dtype and a.d.dtype.kind in "biuf"
    ):
        return _batch_binop(fn, a, b, divide=op == "truediv", mask_zero_divisor=mask_zero_divisor)
    values: List[Any] = []
    known: List[bool] = []
    for i in range(batch_size):
        if not (_lane_known(a, i) and _lane_known(b, i)):
            values.append(None)
            known.append(False)
            continue
        x, y = _lane_operand(a, i), _lane_operand(b, i)
        if mask_zero_divisor and y == 0:
            values.append(None)
            known.append(False)
            continue
        with np.errstate(all="ignore"):
            r = fn(x, y)
        if bounds is not None and type(r) is int and not bounds[0] <= r <= bounds[1]:
            _bv.int_overflow(op, r, dtype)
        values.append(r)
        known.append(True)
    return _lanes_to_bv(values, known, dtype)


def _batch_scalar_unop(fn: Callable[[Any], Any], a: _BV, batch_size: int, *,
                       bounds: Optional[Tuple[int, int]], op: str, dtype: Any) -> _BV:
    """A unary operator on scalar samples, with the reference's Python-scalar semantics."""
    np = _np()
    if a.scalar is None and a.d.dtype == np.float64:
        return _batch_unop(fn, a)
    values: List[Any] = []
    known: List[bool] = []
    for i in range(batch_size):
        if not _lane_known(a, i):
            values.append(None)
            known.append(False)
            continue
        with np.errstate(all="ignore"):
            r = fn(_lane_operand(a, i))
        if bounds is not None and type(r) is int and not bounds[0] <= r <= bounds[1]:
            _bv.int_overflow(op, r, dtype)
        values.append(r)
        known.append(True)
    return _lanes_to_bv(values, known, dtype)


def _batch_unop(fn: Callable[[Any], Any], a: _BV) -> _BV:
    np = _np()
    with np.errstate(all="ignore"):
        r = np.asarray(fn(a.d))
    d, k = _batch_nan_rule(r, a.k)
    return _BV(d, k)


def _batch_truth(a: _BV) -> Tuple[Any, Any]:
    val = a.d if a.d.dtype == bool else a.d.astype(bool)
    return val & a.k, a.k


def _batch_and3(a: _BV, b: _BV) -> _BV:
    ad, ak, bd, bk = _batch_align(a, b)
    va = (ad if ad.dtype == bool else ad.astype(bool)) & ak
    vb = (bd if bd.dtype == bool else bd.astype(bool)) & bk
    true = va & vb
    false = (ak & ~va) | (bk & ~vb)
    return _BV(true, true | false)


def _batch_or3(a: _BV, b: _BV) -> _BV:
    ad, ak, bd, bk = _batch_align(a, b)
    va = (ad if ad.dtype == bool else ad.astype(bool)) & ak
    vb = (bd if bd.dtype == bool else bd.astype(bool)) & bk
    true = va | vb
    false = ak & ~va & bk & ~vb
    return _BV(true, true | false)


def _batch_not3(a: _BV) -> _BV:
    va, ka = _batch_truth(a)
    return _BV(~va & ka, ka)


def _batch_is_set(a: _BV, invert: bool) -> _BV:
    np = _np()
    d = ~a.k if invert else a.k
    return _BV(d, np.ones(d.shape, dtype=bool))


def _batch_between(x: _BV, bounds: Sequence[_BV], tol: float, has_lo: bool, has_hi: bool) -> _BV:
    np = _np()
    tolv = _BV(np.asarray([tol]), np.asarray([True]), tol)
    res = _BV(np.ones(x.k.shape, dtype=bool), x.k)
    i = 0
    if has_lo:
        low = _batch_binop(operator.sub, bounds[i], tolv)
        res = _batch_and3(res, _batch_binop(operator.ge, x, low))
        i += 1
    if has_hi:
        high = _batch_binop(operator.add, bounds[i], tolv)
        res = _batch_and3(res, _batch_binop(operator.le, x, high))
    return res


def _batch_clip(x: _BV, bounds: Sequence[_BV], has_lo: bool, has_hi: bool) -> _BV:
    i = 0
    if has_lo:
        x = _batch_binop(_bv.maximum, x, bounds[i])
        i += 1
    if has_hi:
        x = _batch_binop(_bv.minimum, x, bounds[i])
    return x


def _batch_default(v: _BV, fill: Any, dtype: Any, shape: Any, batch_size: int) -> _BV:
    np = _np()
    shaped = shape is not None and len(shape) > 0
    sample_ndim = v.d.ndim - 1
    if dtype is None and not shaped:
        if sample_ndim == 0 and v.k.all():
            return v
        res = np.asarray(np.where(v.k, v.d, fill))
        d, k = _batch_nan_rule(res, np.ones(res.shape, dtype=bool))
        return _BV(d, k)
    raw = np.ma.getdata(fill) if isinstance(fill, np.ma.MaskedArray) else fill
    fill_arr = np.asarray(raw, dtype=dtype)
    if shaped:
        fill_arr = np.broadcast_to(fill_arr, shape)
    if sample_ndim == 0 and shaped:
        fill_b = np.broadcast_to(fill_arr[None, ...], (v.d.shape[0], *shape))
        v_d = v.d.reshape((v.d.shape[0],) + (1,) * len(shape))
        v_k = v.k.reshape((v.k.shape[0],) + (1,) * len(shape))
        res = np.where(v_k, v_d, fill_b)
    else:
        res = np.where(v.k, v.d, fill if dtype is None else fill_arr)
    if dtype is not None:
        res = res.astype(dtype, copy=False)
    d, k = _batch_nan_rule(np.asarray(res), np.ones(res.shape, dtype=bool))
    return _BV(d, k)


def _batch_select(cond: _BV, a: _BV, b: _BV) -> _BV:
    np = _np()
    cd, ck = _batch_truth(cond)
    ad, ak, bd, bk = _batch_align(a, b)
    max_ndim = max(cd.ndim, ad.ndim)
    if cd.ndim < max_ndim:
        c_shape = (cd.shape[0],) + (1,) * (max_ndim - cd.ndim) + cd.shape[1:]
        cd, ck = cd.reshape(c_shape), ck.reshape(c_shape)
    if ad.ndim < max_ndim:
        a_shape = (ad.shape[0],) + (1,) * (max_ndim - ad.ndim) + ad.shape[1:]
        ad, ak = ad.reshape(a_shape), ak.reshape(a_shape)
        bd, bk = bd.reshape(a_shape), bk.reshape(a_shape)
    d = np.where(cd, ad, bd)
    k = ck & np.where(cd, ak, bk)
    return _BV(d, k)


def _batch_axis(ndim: int, axis: Any) -> Any:
    if ndim <= 1 or axis is None:
        return tuple(range(1, ndim)) if ndim > 1 else ()
    np = _np()
    sample_ndim = ndim - 1
    if isinstance(axis, (tuple, list)):
        out = []
        for a in axis:
            if a < -sample_ndim or a >= sample_ndim:
                raise np.exceptions.AxisError(a, sample_ndim)
            out.append(a + 1 if a >= 0 else a)
        return tuple(out)
    if axis < -sample_ndim or axis >= sample_ndim:
        raise np.exceptions.AxisError(axis, sample_ndim)
    return axis + 1 if axis >= 0 else axis


def _batch_all_any(kind: str, v: _BV, axis: Any) -> _BV:
    np = _np()
    ax = _batch_axis(v.d.ndim, axis)
    val = v.d if v.d.dtype == bool else v.d.astype(bool)
    if ax == ():
        if kind == "all":
            false_any = v.k & ~val
            miss_any = ~v.k
            return _BV(~false_any, false_any | ~miss_any)
        true_any = v.k & val
        miss_any = ~v.k
        return _BV(true_any, true_any | ~miss_any)
    if kind == "all":
        false_any = np.any(v.k & ~val, axis=ax)
        miss_any = np.any(~v.k, axis=ax)
        return _BV(~false_any, false_any | ~miss_any)
    true_any = np.any(v.k & val, axis=ax)
    miss_any = np.any(~v.k, axis=ax)
    return _BV(true_any, true_any | ~miss_any)


def _batch_reduce_num(kind: str, v: _BV, axis: Any) -> _BV:
    np = _np()
    ax = _batch_axis(v.d.ndim, axis)
    if ax == ():
        if kind == "norm":
            res = np.abs(v.d) if v.d.dtype.kind in "fc" else np.abs(v.d.astype(np.float64))
        elif kind == "mean" and v.d.dtype.kind not in "fc":
            res = v.d.astype(np.float64)
        elif kind == "sum" and v.d.dtype.kind in "bi":
            res = v.d.astype(np.int64)
        elif kind == "sum" and v.d.dtype.kind == "u" and v.d.dtype.itemsize < 8:
            res = v.d.astype(np.uint64)
        else:
            res = v.d
        d, k = _batch_nan_rule(res, v.k)
        return _BV(d, k)
    miss_any = np.any(~v.k, axis=ax)
    size = int(np.prod([v.d.shape[a] for a in ax])) if isinstance(ax, tuple) else v.d.shape[ax]
    with np.errstate(all="ignore"):
        if kind == "sum":
            res = np.sum(v.d, axis=ax)
        elif kind == "norm":
            res = np.linalg.norm(v.d, axis=ax)
        elif size == 0:
            drop = set(ax) if isinstance(ax, tuple) else {ax % v.d.ndim}
            res = np.full(tuple(s for i, s in enumerate(v.d.shape) if i not in drop), np.nan)
        else:
            res = {"max": np.max, "min": np.min, "mean": np.mean}[kind](v.d, axis=ax)
    res = np.asarray(res)
    d, k = _batch_nan_rule(res, np.asarray(~miss_any))
    return _BV(d, k)


def _batch_getitem(v: _BV, key: Any) -> _BV:
    idx = (slice(None),) + key if isinstance(key, tuple) else (slice(None), key)
    return _BV(v.d[idx], v.k[idx])


def _batch_stack(items: Sequence[_BV], *, shape: Any, missing: str, dtype: Any,
                 item_shape: Any, batch_size: int) -> _BV:
    np = _np()
    if shape is None and item_shape and items and all(not it.k.any() for it in items):
        shape = item_shape
    target = _bv.stack_shape(shape)
    if not items:
        rows = (batch_size, 0) + (target if target is not None else ())
        d = np.zeros(rows, dtype=dtype if dtype is not None else float)
        k = np.zeros(rows, dtype=bool)
        return _BV(d, k)
    sample_shapes = sorted({tuple(it.d.shape[1:]) for it in items})
    if len(sample_shapes) > 1:
        raise ValueError(
            "Behavior.stack: items must all be scalars or all be arrays of one shape; "
            f"got shapes {sample_shapes}"
        )
    if target is not None and sample_shapes[0] != target:
        raise ValueError(f"Behavior.stack: items must have shape {target}; got {sample_shapes[0]}")
    ds = [np.broadcast_to(it.d, (batch_size, *it.d.shape[1:])) for it in items]
    ks = [np.broadcast_to(it.k, (batch_size, *it.k.shape[1:])) for it in items]
    d = np.stack(ds, axis=1)
    k = np.stack(ks, axis=1)
    if missing == "any":
        reduce_axes = tuple(range(1, k.ndim))
        row_ok = np.all(k, axis=reduce_axes).reshape((batch_size,) + (1,) * (k.ndim - 1))
        k = k & row_ok
    if dtype is not None:
        d = d.astype(dtype, copy=False)
    return _BV(d, k)


def _batch_ensure_rows(v: _BV, batch_size: int) -> Tuple[Any, Any]:
    np = _np()
    d, k = v.d, v.k
    if d.shape[0] != batch_size:
        d = np.broadcast_to(d, (batch_size, *d.shape[1:])).copy()
        k = np.broadcast_to(k, (batch_size, *k.shape[1:])).copy()
    return d, k


def _batch_fill_gate(node: _Node, d: Any, k: Any, batch_size: int) -> Tuple[Any, Any]:
    shape = node.stream.shape
    if not shape or tuple(d.shape[1:]) == tuple(shape):
        return d, k
    np = _np()
    if d.ndim == 1:
        d = np.broadcast_to(d.reshape((batch_size,) + (1,) * len(shape)), (batch_size, *shape)).copy()
        k = np.ones((batch_size, *shape), dtype=bool)
        return d, k
    try:
        d = np.array(np.broadcast_to(d, (batch_size, *shape)))
        k = np.ones((batch_size, *shape), dtype=bool)
        return d, k
    except ValueError:
        return d, k


def _batch_k_prev(node: _Node, args: List[_BV], slot: Any, batch_size: int) -> Tuple[_BV, Any]:
    np = _np()
    d_in, k_in = _batch_ensure_rows(args[0], batch_size)
    new_slot = (d_in.copy(), k_in.copy())
    if slot is _START:
        init_raw = node.params.get("initial")
        if init_raw is None:
            return _BV(np.zeros(d_in.shape, dtype=d_in.dtype), np.zeros(k_in.shape, dtype=bool)), new_slot
        init_v = _ingest(init_raw)
        if not init_v.p:
            return _BV(np.zeros(d_in.shape, dtype=d_in.dtype), np.zeros(k_in.shape, dtype=bool)), new_slot
        init_d = np.broadcast_to(init_v.d, d_in.shape).copy()
        init_k = np.broadcast_to(init_v.k, k_in.shape).copy()
        return _BV(init_d, init_k), new_slot
    return _BV(slot[0], slot[1]), new_slot


def _batch_k_rising(args: List[_BV], slot: Any, batch_size: int) -> Tuple[_BV, Any]:
    np = _np()
    d_in, k_in = _batch_ensure_rows(args[0], batch_size)
    if d_in.ndim > 1:
        raise TypeError("Behavior.rising needs a scalar boolean value (got an array value)")
    cur = (d_in if d_in.dtype == bool else d_in.astype(bool)) & k_in
    last = np.zeros(batch_size, dtype=bool) if slot is _START else slot
    edge = cur & ~last
    return _BV(edge, np.ones(batch_size, dtype=bool)), cur


def _batch_pad_ndim(arr: Any, target_ndim: int) -> Any:
    if arr.ndim < target_ndim:
        return arr.reshape((arr.shape[0],) + (1,) * (target_ndim - arr.ndim) + arr.shape[1:])
    return arr


def _batch_k_held(node: _Node, t: float, args: List[_BV], slot: Any, batch_size: int) -> Tuple[_BV, Any]:
    np = _np()
    d_in, k_in = _batch_ensure_rows(args[0], batch_size)
    vv = (d_in if d_in.dtype == bool else d_in.astype(bool)) & k_in
    if slot is _START:
        since = np.full(vv.shape, np.nan, dtype=np.float64)
    else:
        ndim = max(vv.ndim, slot.ndim)
        vv = _batch_pad_ndim(vv, ndim)
        since = _batch_pad_ndim(slot, ndim)
    since = np.where(vv, np.where(np.isnan(since), t, since), np.nan)
    with np.errstate(invalid="ignore"):
        held = np.where(vv, t - since, 0.0)
        if node.op == "held_for":
            d, eps = node.params["d"], node.params["eps"]
            res = vv & (held >= (d - eps))
        else:
            res = held
    res, k = _batch_fill_gate(node, np.asarray(res), np.ones(res.shape, dtype=bool), batch_size)
    return _BV(res, k), since


def _batch_align_arrays(a: Any, b: Any) -> Tuple[Any, Any]:
    if a.ndim < b.ndim:
        a = a.reshape((a.shape[0],) + (1,) * (b.ndim - a.ndim) + a.shape[1:])
    elif b.ndim < a.ndim:
        b = b.reshape((b.shape[0],) + (1,) * (a.ndim - b.ndim) + b.shape[1:])
    return a, b


def _batch_k_accumulated(node: _Node, t: float, args: List[_BV], slot: Any, batch_size: int) -> Tuple[_BV, Any]:
    np = _np()
    d_in, k_in = _batch_ensure_rows(args[0], batch_size)
    vv = (d_in if d_in.dtype == bool else d_in.astype(bool)) & k_in
    if len(args) > 1:
        r_d, r_k = _batch_ensure_rows(args[1], batch_size)
        rv = (r_d if r_d.dtype == bool else r_d.astype(bool)) & r_k
        vv, rv = _batch_align_arrays(vv, rv)
    else:
        rv = None
    target_shape = np.broadcast_shapes(vv.shape, rv.shape) if rv is not None else vv.shape
    if slot is _START:
        t_prev = np.full(batch_size, np.nan, dtype=np.float64)
        base = np.zeros(target_shape, dtype=np.float64)
        ndim = len(target_shape)
    else:
        t_prev, base = slot
        ndim = max(len(target_shape), base.ndim)
        vv = _batch_pad_ndim(vv, ndim)
        if rv is not None:
            rv = _batch_pad_ndim(rv, ndim)
        base = _batch_pad_ndim(base, ndim)
    dt = np.where(np.isnan(t_prev), 0.0, t - t_prev)
    if ndim > 1:
        dt = dt.reshape((batch_size,) + (1,) * (ndim - 1))
    if rv is not None:
        base = np.where(rv, 0.0, base)
    acc = np.asarray(base + np.where(vv, dt, 0.0))
    d_out, k_out = _batch_fill_gate(node, acc, np.ones(acc.shape, dtype=bool), batch_size)
    t_next = np.full(batch_size, t, dtype=np.float64)
    return _BV(d_out, k_out), (t_next, acc)


def _batch_k_latch(node: _Node, args: List[_BV], slot: Any, batch_size: int) -> Tuple[_BV, Any]:
    np = _np()
    d_in, k_in = _batch_ensure_rows(args[0], batch_size)
    vv = (d_in if d_in.dtype == bool else d_in.astype(bool)) & k_in
    if len(args) > 1:
        r_d, r_k = _batch_ensure_rows(args[1], batch_size)
        rv = (r_d if r_d.dtype == bool else r_d.astype(bool)) & r_k
        vv, rv = _batch_align_arrays(vv, rv)
        target_shape = np.broadcast_shapes(vv.shape, rv.shape)
    else:
        rv = None
        target_shape = vv.shape
    if slot is _START:
        prev = np.zeros(target_shape, dtype=bool)
    else:
        ndim = max(len(target_shape), slot.ndim)
        vv = _batch_pad_ndim(vv, ndim)
        if rv is not None:
            rv = _batch_pad_ndim(rv, ndim)
        prev = _batch_pad_ndim(slot, ndim)
    if rv is not None:
        lat = vv | (prev & ~rv)
    else:
        lat = vv | prev
    lat = np.asarray(lat)
    d_out, k_out = _batch_fill_gate(node, lat, np.ones(lat.shape, dtype=bool), batch_size)
    return _BV(d_out, k_out), lat


def _batch_k_hold(node: _Node, args: List[_BV], slot: Any, batch_size: int) -> Tuple[_BV, Any]:
    np = _np()
    d_in, k_in = _batch_ensure_rows(args[0], batch_size)
    edge = (d_in if d_in.dtype == bool else d_in.astype(bool)) & k_in
    if slot is _START:
        init_raw = node.params.get("initial")
        init_v = _ingest(init_raw)
        if not init_v.p:
            held_d = np.zeros(d_in.shape, dtype=bool)
            held_k = np.zeros(d_in.shape, dtype=bool)
        else:
            held_d = np.broadcast_to(init_v.d.astype(bool, copy=False), d_in.shape).copy()
            held_k = np.broadcast_to(init_v.k, d_in.shape).copy()
    else:
        held_d, held_k = slot
        ndim = max(edge.ndim, held_d.ndim)
        edge = _batch_pad_ndim(edge, ndim)
        held_d = _batch_pad_ndim(held_d, ndim)
        held_k = _batch_pad_ndim(held_k, ndim)
    held_d = np.where(edge, True, held_d)
    held_k = np.where(edge, True, held_k)
    return _BV(held_d, held_k), (held_d, held_k)


def _batch_k_last_when(node: _Node, args: List[_BV], slot: Any, batch_size: int) -> Tuple[_BV, Any]:
    np = _np()
    val_d, val_k = _batch_ensure_rows(args[0], batch_size)
    g_d, g_k = _batch_ensure_rows(args[1], batch_size)
    if g_d.ndim > 1:
        raise TypeError("Behavior.last_when needs a scalar boolean value (got an array value)")
    gv = (g_d if g_d.dtype == bool else g_d.astype(bool)) & g_k
    if slot is _START:
        init_raw = node.params.get("initial")
        init_v = _ingest(init_raw)
        if not init_v.p:
            if not bool(gv.any()):
                held_d = np.zeros((batch_size,), dtype=val_d.dtype)
                held_k = np.zeros((batch_size,), dtype=bool)
                return _BV(held_d, held_k), (held_d, held_k)
            held_d = np.zeros(val_d.shape, dtype=val_d.dtype)
            held_k = np.zeros(val_k.shape, dtype=bool)
        else:
            held_d = np.broadcast_to(init_v.d, val_d.shape).copy()
            held_k = np.broadcast_to(init_v.k, val_k.shape).copy()
        ndim = val_d.ndim
    else:
        held_d, held_k = slot
        if not bool(gv.any()):
            return _BV(held_d, held_k), (held_d, held_k)
        ndim = max(val_d.ndim, held_d.ndim)
        val_d = _batch_pad_ndim(val_d, ndim)
        val_k = _batch_pad_ndim(val_k, ndim)
        held_d = _batch_pad_ndim(held_d, ndim)
        held_k = _batch_pad_ndim(held_k, ndim)
    gv_b = gv.reshape((batch_size,) + (1,) * (ndim - 1)) if ndim > 1 else gv
    held_d = np.where(gv_b, val_d, held_d)
    held_k = np.where(gv_b, val_k, held_k)
    return _BV(held_d, held_k), (held_d, held_k)


def _batch_k_running(node: _Node, args: List[_BV], slot: Any, batch_size: int, *,
                     strict: bool = False) -> Tuple[_BV, Any]:
    np = _np()
    d_in, k_in = _batch_ensure_rows(args[0], batch_size)
    fn = np.maximum if node.op == "running_max" else np.minimum
    if slot is _START:
        acc_d, acc_k = d_in.copy(), k_in.copy()
    else:
        acc_d, acc_k = slot
        ndim = max(d_in.ndim, acc_d.ndim)
        d_in = _batch_pad_ndim(d_in, ndim)
        k_in = _batch_pad_ndim(k_in, ndim)
        acc_d = _batch_pad_ndim(acc_d, ndim)
        acc_k = _batch_pad_ndim(acc_k, ndim)
        both = k_in & acc_k
        acc_d = np.where(both, fn(d_in, acc_d), np.where(k_in, d_in, acc_d))
        acc_k = k_in | acc_k
    if strict and checks_dtype(node.stream.dtype) and acc_d.dtype != node.stream.dtype:
        cast = _exact_output_data(_V(acc_d, acc_k, True), node.stream.dtype)
        if cast is not None:
            acc_d = cast
    return _BV(acc_d, acc_k), (acc_d, acc_k)


def _batch_k_captured(node: _Node, t: float, args: List[_BV], slot: Any, batch_size: int) -> Tuple[_BV, Any]:
    np = _np()
    p = node.params
    cutoff = p["origin"] + p["T"] - p["eps"]
    d_in, k_in = _batch_ensure_rows(args[0], batch_size)
    if slot is _START:
        captured = np.zeros(batch_size, dtype=bool)
        cap_d = np.zeros(d_in.shape, dtype=d_in.dtype)
        cap_k = np.zeros(k_in.shape, dtype=bool)
        ndim = d_in.ndim
    else:
        captured, cap_d, cap_k = slot
        ndim = max(d_in.ndim, cap_d.ndim)
        d_in = _batch_pad_ndim(d_in, ndim)
        k_in = _batch_pad_ndim(k_in, ndim)
        cap_d = _batch_pad_ndim(cap_d, ndim)
        cap_k = _batch_pad_ndim(cap_k, ndim)
    if t >= cutoff and not bool(captured.all()):
        if p.get("skip_missing", False):
            if k_in.ndim == 1:
                has_val = k_in
            elif k_in.size == 0:
                has_val = np.ones(batch_size, dtype=bool)
            else:
                has_val = np.any(k_in, axis=tuple(range(1, k_in.ndim)))
            take = ~captured & has_val
        else:
            take = ~captured
        if bool(take.any()):
            take_b = take.reshape((batch_size,) + (1,) * (ndim - 1)) if ndim > 1 else take
            cap_d = np.where(take_b, d_in, cap_d)
            cap_k = np.where(take_b, k_in, cap_k)
            captured = captured | take
    return _BV(cap_d, cap_k), (captured, cap_d, cap_k)


def _batch_frozen_after(node: _Node, t: float, v: _BV, slot: Any,
                        sources: Optional[Sequence[Any]], batch_size: int) -> Tuple[_BV, Any]:
    np = _np()
    p = node.params
    cutoff = p["origin"] + p["T"]
    d_in, k_in = _batch_ensure_rows(v, batch_size)
    if t <= cutoff:
        return v, (t, d_in.copy(), k_in.copy())
    if slot is _START:
        return _BV(np.zeros(d_in.shape, dtype=d_in.dtype), np.zeros(k_in.shape, dtype=bool)), (math.inf, None, None)
    t_last, held_d, held_k = slot
    if t_last == math.inf:
        if held_d is None:
            return _BV(np.zeros(d_in.shape, dtype=d_in.dtype), np.zeros(k_in.shape, dtype=bool)), slot
        return _BV(held_d, held_k), slot
    _check_frozen_sources(node, t_last, cutoff, sources)
    if held_d is None:
        return _BV(np.zeros(d_in.shape, dtype=d_in.dtype), np.zeros(k_in.shape, dtype=bool)), (math.inf, None, None)
    return _BV(held_d, held_k), (math.inf, held_d, held_k)


def _batch_record_first(value: _BV, t: float, slot: Any, dtype: Any, path: str, batch_size: int) -> tuple:
    np = _np()
    d, k = _batch_ensure_rows(value, batch_size)
    if d.ndim > 1:
        raise ValueError(f"step_program: record_first at {path} requires a scalar sample")
    if slot is _START:
        unknown = np.full(batch_size, np.nan, dtype=np.float64)
        is_bool = d.dtype.kind == "b" or dtype == bool
        first_false = np.full(batch_size, np.nan, dtype=np.float64) if is_bool else None
    else:
        unknown, _, first_false = slot
        is_bool = first_false is not None
    unknown = np.where(~k & np.isnan(unknown), t, unknown)
    if is_bool:
        val = d if d.dtype == bool else d.astype(bool)
        first_false = np.where(k & ~val & np.isnan(first_false), t, first_false)
    return unknown, k.copy(), first_false


def _prev_needs_exact_merge(dtype: Any, initial: Any) -> bool:
    """Would a new row promote 64-bit integer history to floating point?"""
    return dtype.kind in "iu" and dtype.itemsize == 8 and _np().promote_types(dtype, initial).kind == "f"


def _can_batch_prev_output(source: Any, initial: Any) -> bool:
    """Batch planning must not impose a common dtype on scalar steps."""
    if source is None:
        return False
    if source.kind not in "iu" or source.itemsize != 8:
        return True
    try:
        value = _ingest(initial)
        return not value.p or not _prev_needs_exact_merge(source, value.d.dtype)
    except (TypeError, ValueError):
        return False


def _prev_fill(data: Any, known: Any, initial: Any, kept: Any, predicate_only: bool) -> Any:
    """Keep integer comparisons exact when initializing newly added rows."""
    if not _prev_needs_exact_merge(data.dtype, initial.dtype):
        return initial
    if predicate_only:
        # Even an exactly representable counter can round the next reading
        # during comparison. Box only the temporary merge, never the slot.
        return initial.astype(object)
    # Permissive inputs can differ from the compiled dtype. Apply the same
    # precision check as _batch_output, ignoring dropped and masked values.
    np = _np()
    target = np.promote_types(data.dtype, initial.dtype)
    _, reason = _cast_array(data[kept][known[kept]], target, "iu", "integer", np)
    if reason is not None:
        raise ValueError(f"step_batch: output precision: {reason}")
    return initial


def _reorder_batch_slot(op: str, slot: Any, src_idx: Any, keep_mask: Any,
                        node: Any = None, *, predicate_only: bool = False) -> Any:
    """Reorder a vectorized batch slot to match new row_ids, resetting new rows to start state."""
    np = _np()
    if slot is _START:
        return _START
    n = len(keep_mask)
    keep_all = bool(keep_mask.all())

    def _gather(arr: Any, fill: Any) -> Any:
        out = arr[src_idx]
        if not keep_all:
            k_b = keep_mask.reshape((n,) + (1,) * (out.ndim - 1)) if out.ndim > 1 else keep_mask
            out = np.where(k_b, out, fill)
        return out

    if op == "first_ticks":
        unknown, known, first_false = slot
        return (
            _gather(unknown, np.nan),
            _gather(known, False),
            None if first_false is None else _gather(first_false, np.nan),
        )
    if op == "prev":
        d, k = slot
        if keep_all:
            return d[src_idx], k[src_idx]
        init = _ingest(node.params.get("initial"))
        if not init.p:
            return _gather(d, 0), _gather(k, False)
        fill = _prev_fill(d, k, init.d, src_idx[keep_mask], predicate_only)
        return _gather(d, fill), _gather(k, init.k)
    if op == "rising":
        return _gather(slot, False)
    if op in ("held_time", "held_for"):
        return _gather(slot, np.nan)
    if op == "accumulated_when":
        t_prev, acc = slot
        return _gather(t_prev, np.nan), _gather(acc, 0.0)
    if op == "latch":
        return _gather(slot, False)
    if op == "hold":
        held_d, held_k = slot
        init_v = _ingest(node.params.get("initial"))
        if not init_v.p:
            return _gather(held_d, False), _gather(held_k, False)
        return _gather(held_d, init_v.d.astype(bool, copy=False)), _gather(held_k, init_v.k)
    if op == "last_when":
        held_d, held_k = slot
        init_v = _ingest(node.params.get("initial"))
        if not init_v.p:
            return _gather(held_d, 0), _gather(held_k, False)
        return _gather(held_d, init_v.d), _gather(held_k, init_v.k)
    if op in ("running_max", "running_min"):
        acc_d, acc_k = slot
        return _gather(acc_d, 0), _gather(acc_k, False)
    if op == "captured_at":
        captured, cap_d, cap_k = slot
        return _gather(captured, False), _gather(cap_d, 0), _gather(cap_k, False)
    # _FROZEN
    t_last, held_d, held_k = slot
    if held_d is None:
        return slot
    return t_last, _gather(held_d, 0), _gather(held_k, False)
