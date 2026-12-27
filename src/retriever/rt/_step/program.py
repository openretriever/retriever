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
shape), the form a device backend uses; a missing scalar has ``known == False``. By default a NaN
input element is read as ``known == False``, and so is a NaN that an operation computes.
Outputs are returned in the public form of ``Behavior.at(t)`` (``None``, a Python scalar, a
``numpy`` array, or a ``numpy.ma.MaskedArray``) by default, so ``out[name]`` equals ``output.at(t)`` of
the offline graph at every step time (the parity tests check this), except that a computed NaN
is reported as missing (``None`` or a masked element).
The optional Torch backend returns tensor data and masks instead (see :func:`step_program`).

Inputs. ``inputs`` maps names to the Behaviors that are filled from outside (``None`` takes every
``Behavior.sampled`` and ``Behavior.hold`` data source and named dynamic Binding leaf under the
outputs). The caller passes one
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
from typing import TYPE_CHECKING, Any, Callable, Dict, Iterable, List, Literal, Mapping, NamedTuple, Optional, Sequence, Tuple

from retriever.flow import _behavior_values as _bv
from retriever.flow._op_kinds import _FOLDS, _FROZEN, _POINTWISE, _built_events, _is_source_leaf
from retriever.flow.types import (
    Behavior, EventStream, Stream, _all_so_far, _meta, _RecordedEvents, _recording_only)
from retriever.rt._step import _numpy
from retriever.rt._step._inputs import admit_input, checks_dtype
from retriever.rt._step._numpy import (
    _START,
    _V,
    _and3,
    _check_frozen_sources,
    _copy,
    _fold_output,
    _frozen_after,
    _ingest,
    _k_all_any,
    _k_apply,
    _k_between,
    _k_binop,
    _k_clip,
    _k_default,
    _k_getitem,
    _k_getitem_dynamic,
    _k_is_set,
    _k_reduce_num,
    _k_single,
    _k_stack,
    _k_unop,
    _nan_rule,
    _not3,
    _np,
    _or3,
    _public,
    _public_out,
)
from retriever.rt._step._types import (
    BatchState, FirstTicks, Masked, StepCompileError, StepInputError, StepInputTypeError, StepState, _row_id_tuple,
)

if TYPE_CHECKING:
    from numpy import ndarray
    from torch import Tensor as TorchTensor
    from torch import device as TorchDevice
    from retriever.rt._step._torch import TorchKernels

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


def _describe(stream: Any) -> str:
    e = getattr(stream, "expr", None)
    if e is None:
        return f"an opaque {type(stream).__name__} (no expr: built from a function, map or lift)"
    src = e.params.get("source") if hasattr(e.params, "get") else None
    return f"{e.op!r}" + (f" (source {src!r})" if src else "")


class StepProgram:
    """A compiled step program. Make one with :func:`step_program`."""

    def __init__(self, outputs: Any, inputs: Any = None, *, schedule: str = "own",
                 backend: Literal["numpy", "torch"] = "numpy", device: str | TorchDevice | None = None,
                 record_first: bool | Collection[str] = False,
                 refusal_observers: Iterable[Behavior] = (), strict_inputs: bool = False):
        if record_first is not False and schedule != "tick":
            raise StepCompileError('step_program: record_first requires schedule="tick"')
        if schedule not in ("own", "tick"):
            raise ValueError(f'step_program: schedule must be "own" or "tick" (got {schedule!r})')
        observers = tuple(refusal_observers)
        if observers and schedule != "tick":
            raise StepCompileError('step_program: refusal_observers requires schedule="tick"')
        self._torch: TorchKernels | None = None
        self._tensor_ops: frozenset[str] = frozenset()
        self._torch_binary_arithmetic: frozenset[str] = frozenset()
        if backend == "torch":
            from retriever.rt._step._torch import BINARY_ARITH, POINTWISE, TEMPORAL, TorchKernels

            self._torch = TorchKernels(device)
            self._tensor_ops = TEMPORAL | POINTWISE | {"constant", "time"}
            self._torch_binary_arithmetic = BINARY_ARITH
        elif backend != "numpy":
            raise ValueError(f'step_program: backend must be "numpy" or "torch" (got {backend!r})')
        elif device is not None:
            raise ValueError('step_program: device= requires backend="torch"')
        self._schedule_mode = schedule
        self._strict_inputs = strict_inputs
        self._out_kind, self._out_names, out_streams = _outputs(outputs)
        if record_first is not False and any("/" in name or "." in name for name in self._out_names):
            raise ValueError("step_program: output names cannot contain '/' or '.' with record_first enabled")
        self._auto_inputs = inputs is None
        self.inputs: Dict[str, Behavior] = {} if inputs is None else _inputs(inputs)
        self._input_ids = {id(b): name for name, b in self.inputs.items()}
        self._nodes: List[_Node] = []
        self._ids: Dict[int, int] = {}
        self._lowered: Dict[int, Any] = {}
        self._keep: List[Any] = []
        self._consts: Dict[int, _V] = {}
        self._torch_clock_meta: dict[int, _bv.Meta] = {}
        self._weak_int_checks: dict[int, tuple[tuple[int, int], ...]] = {}
        self._large_int_constants: dict[int, int] = {}
        self._input_nodes: Dict[str, int] = {}
        self._select_input_paths: dict[int, str] = {}
        self.schedules: List[Any] = []
        self._groups: List[_Schedule] = []
        self.host_nodes: List[str] = []
        self._frozen_sources: Dict[int, List[_Schedule]] = {}
        output_keys: dict[int, str] = {}
        for name, stream in zip(self._out_names, out_streams):
            output_keys.setdefault(id(stream), name)
        self._out_index = [self._compile(s, name, output_keys) for name, s in zip(self._out_names, out_streams)]
        observer_roots = []
        for i, observer in enumerate(observers):
            if not isinstance(observer, Behavior):
                raise TypeError("step_program: refusal_observers must contain Behaviors")
            index = self._ids.get(id(observer))
            if index is None:
                raise StepCompileError(f"step_program: refusal_observers[{i}] is not reachable from the outputs")
            observer_roots.append(index)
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
        self._required_inputs = tuple(name for name, index in self._input_nodes.items() if index >= 0)
        self._refusal_needed, self._refusal_inputless = self._compile_refusal_dependencies(observer_roots)
        self._refusal_inputs = tuple(name for name in self._required_inputs
                                     if self._input_nodes[name] in self._refusal_needed)
        self._n_slots = sum(1 for n in self._nodes if n.slot is not None)
        self._first_records = {} if record_first is False else self._compile_first_records(record_first)
        self._n_slots += len(self._first_records)
        self._needs_tensor_time = self._torch is not None and any(
            n.op in ("time", "held_time", "held_for", "accumulated_when") for n in self._nodes)
        self._numpy_prev_predicates: set[int] = set()
        self._numpy_batch_ok = self._can_vectorize_numpy_batch()
        self._batch_consts: Dict[int, _numpy._BV] = (
            {idx: _numpy._batch_const(v) for idx, v in self._consts.items()}
            if self._numpy_batch_ok else {}
        )

    # compile --------------------------------------------------------------------------------

    def _compile_refusal_dependencies(self, roots: list[int]) -> tuple[set[int], list[int]]:
        """Find the declared observers' dependencies and their input-less memory nodes."""
        if not roots:
            return set(), []
        deps = [
            tuple(self._ids[id(s)] for s in self._deps(node.stream, node.path))
            for node in self._nodes
        ]
        reads_input: list[bool] = []
        for node in self._nodes:
            # Refusal observers run in tick mode, so schedules do not supply values.
            reads_input.append(node.op == "input" or any(reads_input[i] for i in node.args))

        def subgraph(todo: list[int]) -> set[int]:
            seen: set[int] = set()
            while todo:
                index = todo.pop()
                if index not in seen:
                    seen.add(index)
                    todo.extend(deps[index])
            return seen

        memory: set[int] = set()
        for ordinal, root in enumerate(roots):
            observed = {i for i in subgraph([root]) if self._nodes[i].slot is not None}
            if not any(reads_input[i] for i in observed):
                raise StepCompileError(
                    f"step_program: refusal_observers[{ordinal}] needs a memory node with an input leaf")
            memory.update(observed)
        inputless = [i for i in sorted(memory) if not reads_input[i]]
        return subgraph(list(memory)), inputless

    def _compile_first_records(self, select: bool | Collection[str]) -> dict[str, _FirstRecord]:
        deps = [
            tuple(self._ids[id(s)] for s in self._deps(node.stream, node.path))
            for node in self._nodes
        ]
        self._record_deps = deps
        roots = dict(zip(self._out_names, self._out_index))
        explicit: set[int] = set()
        if select is True:
            selected = set(range(len(self._nodes)))
        else:
            if isinstance(select, str):
                raise StepCompileError("step_program: record_first expects a collection of node keys")
            for key in select:
                root, *route = key.split("/")
                i = roots.get(root)
                for edge in route:
                    if i is None:
                        break
                    op = _op_name(self._nodes[i].stream)
                    i = next((dep for j, dep in enumerate(deps[i]) if edge == f"{op}.{j}"), None)
                if i is None:
                    raise StepCompileError(f"step_program: unknown record_first node key {key!r}")
                explicit.add(i)
            selected = explicit.copy()
            todo = list(explicit)
            while todo:
                for i in deps[todo.pop()]:
                    if i not in selected:
                        selected.add(i)
                        todo.append(i)

        # Count each node once, in the order of its first route from the outputs.
        order: dict[int, None] = {}
        todo = list(reversed(self._out_index))
        while todo:
            i = todo.pop()
            if i not in order:
                order[i] = None
                todo.extend(reversed(deps[i]))

        shapes = self._record_shapes()
        records = {}
        for i in order:
            if i not in selected:
                continue
            node = self._nodes[i]
            dynamic_selection = self._torch is None and i in explicit and shapes[i] is None
            if shapes[i] != () and not dynamic_selection:
                if shapes[i] and i in explicit:
                    if node.op == "fold":
                        raise StepCompileError(
                            f"step_program: record_first at {node.path} requires a scalar sample")
                    if node.stream.dtype == _np().dtype(bool) or node.op in ("lt", "le", "eq", "ne", "ge", "gt"):
                        raise StepCompileError(
                            f"step_program: record_first at {node.path} requires a scalar boolean sample; "
                            "add .all() or .any() to reduce its sample axes")
                    if self._torch is None:
                        raise StepCompileError(
                            f"step_program: record_first at {node.path} requires a scalar sample")
                continue
            records[node.path] = _FirstRecord(i, self._n_slots + len(records))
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
            elif node.op == "getitem" and self._torch is not None:
                shape = node.run[1].shape
            elif node.op in ("getitem", "apply"):
                pass  # The result shape can differ from the operands' shapes.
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

    def _lower(self, s: Any) -> Any:
        """``always`` without a window is compiled from the operators that define it."""
        e = getattr(s, "expr", None)
        if e is None or e.op != "always" or e.params or id(s) in self._input_ids:
            return s
        if id(s) not in self._lowered:
            self._lowered[id(s)] = _all_so_far(e.operands[0])
        return self._lowered[id(s)]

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
            rule = self._lower(s)
            if not ready:
                if id(s) in open_ids:
                    raise StepCompileError(
                        f"step_program: the expression graph has a cycle: {path} reads itself")
                open_ids.add(id(s))
                deps = self._deps(rule, path)
                stack.append((s, route, True))
                for i in range(len(deps) - 1, -1, -1):
                    d = deps[i]
                    if id(d) not in self._ids:
                        stack.append((d, f"{route}/{_op_name(rule)}.{i}", False))
                continue
            open_ids.discard(id(s))
            self._add(rule, path)
            self._ids[id(s)] = self._ids[id(rule)]
        return self._ids[id(root)]

    def _deps(self, s: Any, path: str) -> List[Any]:
        """The streams a node reads (operands, a compiled event stream, a schedule's stream)."""
        if id(s) in self._input_ids or self._is_auto_input(s):
            return []
        e = getattr(s, "expr", None)
        if e is None:
            raise StepCompileError(f"step_program: cannot compile {_describe(s)} at {path}. "
                                   "List it in inputs= if it is a data source.")
        if getattr(s, "sample", None) is _recording_only:
            raise StepCompileError(f"step_program: {_describe(s)} at {path} needs the finished recording. "
                                   "Check it with retriever.temporal.evaluate_batch")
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
        return self._auto_inputs and isinstance(s, Behavior) and _is_source_leaf(s)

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
            if self._torch is not None:
                self._torch_clock_meta[idx] = _bv.Meta(_np().dtype("float64"), ())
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
            if self._torch is not None and any(arg in self._torch_clock_meta for arg in args):
                metas = [self._torch_clock_meta[arg] if arg in self._torch_clock_meta else _meta(operand)
                         for arg, operand in zip(args, e.operands)]
                if op == "on":
                    self._torch_clock_meta[idx] = metas[0]
                else:
                    self._torch_clock_meta[idx] = _bv.Meta(*_bv.pointwise_meta(op, metas, e.params))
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
            elif op == "select":
                node.run = tuple(self._compile_torch_select_branch(arg, path) for arg in args[1:])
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
                sample = self._torch_clock_meta.get(args[0], e.operands[0])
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

    def _compile_torch_select_branch(self, index: int, path: str) -> bool:
        tensor = self._torch
        assert tensor is not None
        branch = self._nodes[index]
        while branch.op == "on":
            branch = self._nodes[branch.args[0]]
        stream = branch.stream
        if branch.op == "input":
            self._select_input_paths.setdefault(branch.index, path)
        if stream.dtype is not None:
            tensor.check_select_dtype(stream.dtype, path)
        elif stream.expr is not None:
            op, params = stream.expr.op, stream.expr.params
            if op == "constant" and branch.index not in self._large_int_constants:
                tensor.check_select_sample(params["value"], path)
            elif op == "sampled":
                values = params["values"]
                for value in values if isinstance(values, (list, tuple)) else (values,):
                    tensor.check_select_sample(value, path)
                tensor.check_select_sample(params["initial"], path)
        const = self._consts.get(branch.index)
        return const is not None and not const.p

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
            node.run = lambda t, a, *, mask_zero_divisor=False: _k_binop(
                fn, a[0], a[1], divide=divide, mask_zero_divisor=mask_zero_divisor,
                bounds=bounds, op=op, dtype=s.dtype)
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
        elif op == "select":
            node.run = lambda t, a: _ingest(_bv.select_value(*map(_public, a)), keep_raw=False)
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

    @property
    def schedule_mode(self) -> str:
        """The schedule selected when this program was compiled."""
        return self._schedule_mode

    def _check_live_schedule(self, t: float) -> None:
        if self._schedule_mode != "own":
            return
        t = float(t)
        if not math.isfinite(t):
            return
        for group in self._groups:
            # Event and callable schedules may still acquire more times.
            if not isinstance(group.schedule, (_bv.FixedTimes, _bv.SampleTimes)):
                return
            times = group._times()
            if len(times) and t <= times[-1]:
                return
        if self._groups:
            raise ValueError(
                f"StepFlow: every memory schedule is exhausted at t={t!r}. "
                "For a live loop, compile with schedule='tick'")

    def node_keys(self) -> dict[str, tuple[str, ...]]:
        """Map each recorded node's canonical key to every other route to it.

        Routes follow declared output order and include hidden dependencies
        such as a schedule's stream. A node with one route has no aliases.
        """
        aliases = {key: [] for key in self._first_records}
        if aliases:
            recorded = {record.node for record in self._first_records.values()}
            reaches_record = []
            for i, deps in enumerate(self._record_deps):
                reaches_record.append(i in recorded or any(reaches_record[d] for d in deps))
            stack = list(reversed(list(zip(self._out_index, self._out_names))))
            while stack:
                i, key = stack.pop()
                if not reaches_record[i]:
                    continue
                node = self._nodes[i]
                if i in recorded and key != node.path:
                    aliases[node.path].append(key)
                op = _op_name(node.stream)
                stack.extend((dep, f"{key}/{op}.{j}")
                             for j, dep in reversed(list(enumerate(self._record_deps[i]))))
        return {key: tuple(routes) for key, routes in aliases.items()}

    def first_ticks(self, state: BatchState) -> dict[str, FirstTicks]:
        """Read the records from a batch state as NumPy arrays or device tensors.

        Treat the returned arrays as immutable, like the state's row IDs.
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

    def refuse(self, state: StepState, t: float, columns: Mapping[str, Any]) -> StepState:
        """Observe a refused row without publishing outputs or moving the admitted clock.

        Declare at least one refusal observer when compiling the program.
        A refusal observer covers all memory its declared Behavior reads.
        A refused row updates that memory exactly as an ordinary step with the refused columns missing.
        Under ``strict_inputs``, ``refuse()`` records a column that fails the strict check as missing
        instead of raising.
        Memory outside that closure is unchanged.
        As in an ordinary step, reducers receive the existing accumulator and must
        return their result without mutating it.
        Refusal times must strictly increase and follow the last admitted time.
        A corrected step at the latest refusal time uses the refused row's committed state
        and reruns memory that read a strict-invalid column from before the refusal.
        Value operands determine per-time caching. Memory that depends only on time
        or the event log updates once per time, and a same-time retry reuses its cached output.
        Declared schedules count toward observer eligibility and the refusal closure.
        For example, ``.on(start.rising())`` can supply the input-backed rising-edge
        memory that makes an observer eligible.
        Batch refusal is unsupported.
        """
        if isinstance(state, BatchState):
            raise TypeError("refuse(): BatchState is not supported")
        if not self._refusal_needed:
            raise ValueError("refuse() needs refusal_observers")
        try:
            t = float(t)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("refuse(): t must be a finite number") from exc
        updated, _ = self._step(state, t, columns, None, refusing=True)
        return updated

    def step_batch(self, state: BatchState | None, t: float, columns: Mapping[str, Any], *,
                   row_ids: Sequence[int | str] | ndarray | TorchTensor) -> tuple[BatchState, Any]:
        """Step a live batch on one shared tick; pass ``state=None`` on the first tick.

        Each column and output has a leading row axis. Sample shape, broadcasting, and
        reduction axes exclude this axis. Use ``None`` for a column missing in every row, or
        ``Masked`` for missing elements. State follows the IDs present on consecutive ticks,
        not their positions. IDs absent for a tick lose their state, including on an empty tick.
        IDs are integers or strings. A one-dimensional NumPy array can supply them.
        Torch also accepts tensor IDs. CUDA ID tensors stay on device, with host
        synchronization for exact ID comparisons and duplicate validation.
        Outputs are ``Masked`` and each output must have a common sample shape across rows.
        NumPy evaluates rows one at a time for reference use and small batches.

        A ``captured_at`` slot keeps the dtype and shape of its first capture and casts
        later captures to that dtype. Use a consistent sample shape across ticks.
        With ``skip_missing=True``, an all-``None`` column does not establish the slot's
        dtype or shape. For tensor-valued samples, keep the dtype and shape stable
        across wholly masked ticks because the masks are evaluated on device.
        """
        tensor = self._torch
        if self._schedule_mode != "tick":
            raise ValueError('step_batch requires schedule="tick"')
        if state is not None and not isinstance(state, BatchState):
            raise TypeError("step_batch(): state must be a BatchState or None")
        if tensor is None:
            return self._step_numpy_batch(state, t, columns, row_ids)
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

    _NUMPY_BATCH_OPS = frozenset({
        "input", "constant", "time", "on", "and", "or", "not", "is_set", "is_missing",
        "between", "clip", "default", "all", "any", "sum", "max", "min", "mean", "norm",
        "stack", "select", "getitem", "prev", "rising", "held_time", "held_for",
        "accumulated_when", "latch", "hold", "captured_at", "last_when",
        "running_max", "running_min", _FROZEN,
    }) | frozenset(_ARITH) | frozenset(_UNARY)

    def _can_vectorize_numpy_batch(self) -> bool:
        if self._torch is not None or self._schedule_mode != "tick":
            return False
        for v in self._consts.values():
            if v.d.dtype.kind == "O" or isinstance(v.raw, (list, tuple, Mapping)):
                return False
        for node in self._nodes:
            op = node.op
            if op not in self._NUMPY_BATCH_OPS:
                return False
            if op == "getitem":
                key = node.params.get("key")
                parts = key if isinstance(key, tuple) else (key,)
                if len(node.args) != 1 or not all(
                    isinstance(k, (int, slice, type(None), type(Ellipsis))) for k in parts
                ):
                    return False
            elif op == "select":
                da = self._nodes[node.args[1]].stream.dtype
                db = self._nodes[node.args[2]].stream.dtype
                if da is None or db is None or (da != db and (da.kind in "iu" or db.kind in "iu")):
                    return False
            elif op == "default":
                fill = self._nodes[node.args[1]].stream
                fill_val = fill.expr.params.get("value") if fill.expr is not None and fill.expr.op == "constant" else None
                if fill_val is None or isinstance(fill_val, (str, bytes)):
                    return False
            elif op == "stack":
                if node.stream.dtype is not None and node.stream.dtype.kind == "O":
                    return False
            dt = node.stream.dtype
            if dt is not None and dt.kind == "O":
                return False
        return self._plan_numpy_prev()

    def _plan_numpy_prev(self) -> bool:
        """Decide before the first tick which prev slots can stay vectorized."""
        prev = {n.index for n in self._nodes if n.op == "prev" and n.params.get("initial") is not None}
        if not prev:
            return True
        # Comparisons produce booleans and presence queries only read the
        # mask. A temporary mixed dtype cannot escape through either.
        predicates = prev.difference(self._out_index)
        for consumer in self._nodes:
            if consumer.op not in ("lt", "le", "gt", "ge", "eq", "ne", "is_set", "is_missing"):
                predicates.difference_update(consumer.args)
        for index in prev - predicates:
            node = self._nodes[index]
            source = self._nodes[node.args[0]].stream.dtype
            if not _numpy._can_batch_prev_output(source, node.params["initial"]):
                return False
        self._numpy_prev_predicates = predicates
        return True

    def _step_numpy_batch(self, state: BatchState | None, t: float,
                          columns: Mapping[str, Any], row_ids: Any) -> tuple[BatchState, Any]:
        np = _np()
        if isinstance(row_ids, np.ndarray):
            if row_ids.ndim != 1:
                raise ValueError("step_batch: row IDs must be one-dimensional")
            row_ids = row_ids.tolist()
        if (self._numpy_batch_ok and state is not None
                and isinstance(row_ids, (list, tuple))
                and len(row_ids) == len(state.row_ids)
                and (row_ids is state.row_ids
                     or all(type(a) is type(b) and a == b for a, b in zip(row_ids, state.row_ids)))):
            ids = state.row_ids
        else:
            ids = _row_id_tuple(row_ids)
            if len(set(ids)) != len(ids):
                raise ValueError("step_batch: duplicate row ID")
        previous = self.init() if state is None else state.step
        t = self._step_time(previous, t)
        columns = self._step_inputs(t, columns)
        if self._strict_inputs:
            self._check_input_types(t, columns, len(ids))
        if self._numpy_batch_ok and len(ids) > 0:
            vec_res = self._step_numpy_batch_vec(state, previous, t, columns, ids)
            if vec_res is not None:
                return vec_res
        positions = {} if state is None else {row: i for i, row in enumerate(state.row_ids)}
        inputs = {}
        admitted = {}
        for name, value in columns.items():
            if value is None:
                continue
            if self._strict_inputs and checks_dtype(self._nodes[self._input_nodes[name]].stream.dtype):
                admitted[name] = value if isinstance(value, Masked) else Masked(
                    value, np.broadcast_to(True, value.shape))
                continue
            if isinstance(value, Masked):
                data = np.asarray(value.data)
                value = np.ma.array(data, mask=~np.broadcast_to(np.asarray(value.known, dtype=bool), data.shape))
            value = np.asanyarray(value)
            if not value.ndim or len(value) != len(ids):
                raise ValueError(f"step_batch: input {name!r} needs a leading batch dimension of {len(ids)}")
            inputs[name] = value

        record_start = self._n_slots - len(self._first_records)
        rows, outputs = [], []
        for i, row in enumerate(ids):
            pos = positions.get(row)
            row_slots = [_START] * self._n_slots
            if pos is not None:
                for j, slot in enumerate(previous.slots):
                    if slot is _START:
                        continue
                    if j < record_start:
                        row_slots[j] = slot[pos]
                    else:
                        unknown, known, false = slot
                        row_slots[j] = (unknown[pos], known[pos], None if false is None else false[pos])
            row_columns = {name: inputs[name][i] if name in inputs else None for name in self._input_nodes
                           if self._input_nodes[name] >= 0}
            for name, (data, known) in admitted.items():
                # Slicing with a range keeps the leaf's ndarray dtype for scalar rows.
                row_columns[name] = Masked(data[i:i+1].reshape(data.shape[1:]),
                                           known[i:i+1].reshape(known.shape[1:]))
            next_row, out = self._step(StepState(previous.t, tuple(row_slots)), t, row_columns, None, numpy_row=True)
            rows.append(next_row.slots)
            outputs.append(out)

        slots = [tuple(row[j] for row in rows) for j in range(record_start)]
        for record in self._first_records.values():
            samples = [row[record.slot] for row in rows]
            dtype = self._nodes[record.node].stream.dtype
            slots.append(_numpy._batch_first_ticks(samples, dtype))
        out = [_numpy._batch_output([row[i] for row in outputs], self._nodes[index].stream,
                                    strict=self._strict_inputs)
               for i, index in enumerate(self._out_index)]
        return BatchState(StepState(t, tuple(slots)), ids), self._format_outputs(out)

    def _step_numpy_batch_vec(self, state: BatchState | None, previous: StepState, t: float,
                              columns: Mapping[str, Any], ids: tuple) -> tuple[BatchState, Any] | None:
        np = _np()
        batch_size = len(ids)
        values: List[Any] = [None] * len(self._nodes)
        for idx, bv in self._batch_consts.items():
            values[idx] = bv
        for name, value in columns.items():
            idx = self._input_nodes[name]
            if value is None:
                stream = self._nodes[idx].stream
                shape = (1, *(stream.shape or ()))
                dt = stream.dtype if stream.dtype is not None else np.float64
                values[idx] = _numpy._BV(np.zeros(shape, dtype=dt), np.zeros(shape, dtype=bool))
                continue
            if isinstance(value, Masked):
                d = np.asarray(value.data)
                k = np.broadcast_to(np.asarray(value.known, dtype=bool), d.shape)
                if not d.ndim or len(d) != batch_size:
                    raise ValueError(f"step_batch: input {name!r} needs a leading batch dimension of {batch_size}")
                if d.dtype.kind == "O":
                    if state is None:
                        return None
                    raise TypeError(f"step_batch: object dtype not supported in vectorized batch for {name!r}")
                if d.dtype.kind in "fc":
                    k = k & ~np.isnan(d)
                values[idx] = _numpy._BV(d, k)
                continue
            v = np.asanyarray(value)
            if not v.ndim or len(v) != batch_size:
                raise ValueError(f"step_batch: input {name!r} needs a leading batch dimension of {batch_size}")
            if v.dtype.kind == "O":
                v = _bv.norm(value)
                if not isinstance(v, np.ndarray) or v.dtype.kind == "O":
                    if state is None:
                        return None
                    raise TypeError(f"step_batch: object dtype not supported in vectorized batch for {name!r}")
            if isinstance(v, np.ma.MaskedArray):
                d = np.asarray(np.ma.getdata(v))
                k = ~np.ma.getmaskarray(v)
                if d.dtype.kind in "fc":
                    k = k & ~np.isnan(d)
            else:
                d = v
                k = ~np.isnan(d) if d.dtype.kind in "fc" else np.ones(d.shape, dtype=bool)
            values[idx] = _numpy._BV(d, k)

        slots = list(previous.slots)
        if state is not None and len(state.row_ids) == 0:
            slots = [_START] * self._n_slots
        elif state is not None and ids != state.row_ids:
            positions = {row: i for i, row in enumerate(state.row_ids)}
            src_list = []
            keep_list = []
            for row in ids:
                pos = positions.get(row)
                if pos is None:
                    src_list.append(0)
                    keep_list.append(False)
                else:
                    src_list.append(pos)
                    keep_list.append(True)
            src_idx = np.asarray(src_list, dtype=np.intp)
            keep_mask = np.asarray(keep_list, dtype=bool)
            for node in self._nodes:
                if node.slot is not None and slots[node.slot] is not _START:
                    slots[node.slot] = _numpy._reorder_batch_slot(
                        node.op, slots[node.slot], src_idx, keep_mask, node,
                        predicate_only=node.index in self._numpy_prev_predicates)
            for record in self._first_records.values():
                if slots[record.slot] is not _START:
                    slots[record.slot] = _numpy._reorder_batch_slot(
                        "first_ticks", slots[record.slot], src_idx, keep_mask)

        tick_bv = None
        for node in self._nodes:
            i = node.index
            if values[i] is not None:
                continue
            op = node.op
            args = [values[a] for a in node.args]
            if op == "time":
                if tick_bv is None:
                    tick_bv = _numpy._BV(np.asarray([t], dtype=np.float64),
                                         np.asarray([True], dtype=bool), float(t))
                values[i] = tick_bv
            elif node.slot is None:
                if op in _ARITH and all(a.d.ndim == 1 for a in args):
                    s = node.stream
                    values[i] = _numpy._batch_scalar_binop(
                        _ARITH[op], args[0], args[1], batch_size, mask_zero_divisor=op == "truediv",
                        bounds=_bv.int_result_bounds(op, s.dtype, s.shape), op=op, dtype=s.dtype)
                elif op in _ARITH:
                    values[i] = _numpy._batch_arith(node, _ARITH[op], args, self._numpy_prev_predicates)
                elif op in _UNARY and args[0].d.ndim == 1:
                    s = node.stream
                    values[i] = _numpy._batch_scalar_unop(
                        _UNARY[op], args[0], batch_size,
                        bounds=_bv.int_result_bounds(op, s.dtype, s.shape), op=op, dtype=s.dtype)
                elif op in _UNARY:
                    values[i] = _numpy._batch_unop(_UNARY[op], args[0])
                elif op == "and":
                    values[i] = _numpy._batch_and3(args[0], args[1])
                elif op == "or":
                    values[i] = _numpy._batch_or3(args[0], args[1])
                elif op == "not":
                    values[i] = _numpy._batch_not3(args[0])
                elif op in ("is_set", "is_missing"):
                    values[i] = _numpy._batch_is_set(args[0], op == "is_missing")
                elif op == "on":
                    values[i] = args[0]
                elif op == "between":
                    p = node.params
                    values[i] = _numpy._batch_between(
                        args[0], args[1:], p["tol"], bool(p["has_lo"]), bool(p["has_hi"]))
                elif op == "clip":
                    p = node.params
                    values[i] = _numpy._batch_clip(
                        args[0], args[1:], bool(p["has_lo"]), bool(p["has_hi"]))
                elif op == "default":
                    x_s, fill_s = node.stream.expr.operands
                    dt, sh = _bv.default_meta(_meta(x_s), _meta(fill_s))
                    fv = (fill_s.expr.params.get("value")
                          if fill_s.expr is not None and fill_s.expr.op == "constant"
                          else fill_s.at(0.0))
                    values[i] = _numpy._batch_default(args[0], fv, dt, sh, batch_size)
                elif op == "select":
                    values[i] = _numpy._batch_select(args[0], args[1], args[2])
                elif op in ("all", "any"):
                    values[i] = _numpy._batch_all_any(op, args[0], node.params.get("axis"))
                elif op in ("sum", "max", "min", "mean", "norm"):
                    values[i] = _numpy._batch_reduce_num(op, args[0], node.params.get("axis"))
                elif op == "getitem":
                    values[i] = _numpy._batch_getitem(args[0], node.params.get("key"))
                elif op == "stack":
                    p = node.params
                    items = node.stream.expr.operands
                    target = _bv.stack_shape(p.get("shape"))
                    metas = tuple(_meta(v) for v in items)
                    dt, _ = _bv.stack_meta(metas, target)
                    shapes = {m.shape for m in metas}
                    item_shape = next(iter(shapes)) if len(shapes) == 1 else None
                    values[i] = _numpy._batch_stack(
                        args, shape=target, missing=p.get("missing", "none"),
                        dtype=dt, item_shape=item_shape, batch_size=batch_size)
            elif op == _FROZEN:
                values[i], slots[node.slot] = _numpy._batch_frozen_after(
                    node, t, args[0], slots[node.slot], None, batch_size)
            elif op == "prev":
                values[i], slots[node.slot] = _numpy._batch_k_prev(
                    node, args, slots[node.slot], batch_size)
            elif op == "rising":
                values[i], slots[node.slot] = _numpy._batch_k_rising(
                    args, slots[node.slot], batch_size)
            elif op in ("held_time", "held_for"):
                values[i], slots[node.slot] = _numpy._batch_k_held(
                    node, t, args, slots[node.slot], batch_size)
            elif op == "accumulated_when":
                values[i], slots[node.slot] = _numpy._batch_k_accumulated(
                    node, t, args, slots[node.slot], batch_size)
            elif op == "latch":
                values[i], slots[node.slot] = _numpy._batch_k_latch(
                    node, args, slots[node.slot], batch_size)
            elif op == "hold":
                values[i], slots[node.slot] = _numpy._batch_k_hold(
                    node, args, slots[node.slot], batch_size)
            elif op == "captured_at":
                values[i], slots[node.slot] = _numpy._batch_k_captured(
                    node, t, args, slots[node.slot], batch_size)
            elif op == "last_when":
                values[i], slots[node.slot] = _numpy._batch_k_last_when(
                    node, args, slots[node.slot], batch_size)
            elif op in ("running_max", "running_min"):
                values[i], slots[node.slot] = _numpy._batch_k_running(
                    node, args, slots[node.slot], batch_size, strict=self._strict_inputs)

        for path, record in self._first_records.items():
            dtype = self._nodes[record.node].stream.dtype
            slots[record.slot] = _numpy._batch_record_first(
                values[record.node], t, slots[record.slot], dtype, path, batch_size)

        out = []
        for index in self._out_index:
            d, k = _numpy._batch_ensure_rows(values[index], batch_size)
            if self._strict_inputs:
                declared = self._nodes[index].stream.dtype
                if checks_dtype(declared) and d.dtype != declared:
                    cast = _numpy._exact_output_data(_numpy._V(d, k, True), declared)
                    if cast is not None:
                        d = cast
            out.append(Masked(d, k))
        return BatchState(StepState(t, tuple(slots)), ids), self._format_outputs(out)

    @staticmethod
    def _step_time(state: StepState, t: float) -> float:
        t = float(t)
        if not math.isfinite(t):
            raise ValueError(f"step_program: t must be a finite number (got {t!r})")
        if not math.isnan(state.t) and not t > state.t:
            raise ValueError(
                f"step_program: times must increase strictly; got {t!r} after {state.t!r}. "
                "Replay collapses repeated times, keeping the last row (StepProgram.replay)."
            )
        return t

    def _step_inputs(self, t: float, columns: Mapping[str, Any], *, refusing: bool = False) -> dict[str, Any]:
        missing = tuple(name for name in self._required_inputs if name not in columns)
        if missing:
            raise StepInputError(missing, t=t)
        names = self._refusal_inputs if refusing else self._required_inputs
        return {name: columns[name] for name in names}

    def _check_input_types(self, t: float, inputs: dict[str, Any], batch_size: int | None,
                           *, device: Any = None, refusing: bool = False) -> dict[str, str]:
        invalid = {}
        for name, value in inputs.items():
            stream = self._nodes[self._input_nodes[name]].stream
            admitted, reason = admit_input(value, stream.dtype, stream.shape, batch_size, self._torch, device=device)
            if admitted is not value:
                inputs[name] = admitted
            if reason is not None:
                invalid[name] = reason
        if invalid:
            if not refusing:
                raise StepInputTypeError(invalid, t)
            inputs.update(dict.fromkeys(invalid))
        return invalid

    def _step(self, state: StepState, t: float, columns: Mapping[str, Any],
              fires: Optional[Mapping[int, bool]], batch_size: int | None = None, *,
              numpy_row: bool = False, refusing: bool = False) -> Tuple[StepState, Any]:
        t = self._step_time(state, t)
        # Refused states may cache outputs and pre-refusal slots before the refusal time.
        previous_slots = state.slots
        retry_outputs = ()
        retry_slots = ()
        if len(previous_slots) > self._n_slots:
            latest_refused = previous_slots[-1]
            if t < latest_refused or (refusing and t == latest_refused):
                rule = "be later than" if refusing else "be at or after"
                raise ValueError(f"step_program: t={t!r} must {rule} the latest refused time {latest_refused!r}")
            if t == latest_refused:
                cache = previous_slots[self._n_slots:-1]
                if cache:
                    retry_outputs = cache[0]
                if len(cache) == 2:
                    retry_slots = cache[1]
            previous_slots = previous_slots[:self._n_slots]
        inputs = self._step_inputs(t, columns, refusing=refusing)
        tensor = self._torch
        device = None
        invalid = None
        if tensor is not None:
            previous = next((slot[0].device for slot in previous_slots if slot is not _START), None)
            checked = None
            if self._strict_inputs:
                numeric = {name: value for name, value in inputs.items()
                           if checks_dtype(self._nodes[self._input_nodes[name]].stream.dtype)}
                checked = numeric.copy()
                invalid = self._check_input_types(t, numeric, batch_size, device=tensor.device, refusing=refusing)
                inputs.update(numeric)
                for name, value in numeric.items():
                    if value is None:
                        checked[name] = None
            inputs, device = tensor.prepare(
                inputs, previous, checked=checked,
                missing_placeholders=self._strict_inputs and batch_size is None)
        elif self._strict_inputs and not numpy_row:
            invalid = self._check_input_types(t, inputs, batch_size, device=device, refusing=refusing)
        slots = list(previous_slots)
        for slot_index, slot in retry_slots:
            slots[slot_index] = slot
        values: List[Any] = [None] * len(self._nodes)
        tick = None
        missing_columns: set[int] = set()
        if tensor is not None:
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
                if self._strict_inputs and value is not None and checks_dtype(self._nodes[idx].stream.dtype):
                    values[idx] = _numpy._ingest_admitted(value)
                else:
                    values[idx] = _ingest(value)
                continue
            if value is None:
                stream = self._nodes[idx].stream
                shape = () if batch_size is None else (batch_size, *(stream.shape or ()))
                sample = tensor.missing(shape, device, stream.dtype)
                missing_columns.add(id(sample))
            else:
                try:
                    sample = tensor.ingest(value, device)
                except (TypeError, ValueError):
                    if idx in self._select_input_paths:
                        tensor.check_select_sample(value, self._select_input_paths[idx])
                    raise
                if batch_size is not None and (not sample.data.ndim or sample.data.shape[0] != batch_size):
                    raise ValueError(f"step_batch: input {name!r} needs a leading batch dimension of {batch_size}")
            values[idx] = sample
        for i, value in zip(self._refusal_inputless, retry_outputs):
            if tensor is not None:
                if value.data.device != device:
                    value = tensor.move_sample(value, device)
                node = self._nodes[i]
                slot = slots[node.slot]
                if slot is not _START and slot[0].device != device:
                    slots[node.slot] = tensor.move_slot(
                        slot, device, logged_fold=node.op == "fold" and not node.args)
            values[i] = value
        needed = self._refusal_needed
        fired: Dict[int, bool] = {}
        tick_mode = self._schedule_mode == "tick"
        prev = -math.inf if math.isnan(state.t) else state.t
        if not tick_mode:
            self._check_skipped(prev, t, fires)
        for node in self._nodes:
            i = node.index
            if values[i] is not None or (refusing and i not in needed):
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
                    result = (node.run(t, args, mask_zero_divisor=True)
                              if numpy_row and op == "truediv" else node.run(t, args))
                    values[i] = _nan_rule(result)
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
                elif op == "select":
                    missing_a, missing_b = node.run
                    values[i] = tensor.select(
                        *args, missing_a=missing_a or id(args[1]) in missing_columns,
                        missing_b=missing_b or id(args[2]) in missing_columns, batched=batched,
                        path=node.path)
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
            elif self._strict_inputs and op in ("running_max", "running_min"):
                v, slots[node.slot] = _numpy._k_running(node, t, args, slots[node.slot], fire, strict=True)
            else:
                v, slots[node.slot] = _numpy._FOLD_KERNELS[op](node, t, args, slots[node.slot], fire)
            values[i] = v
        if refusing:
            retry_slots = []
            if invalid:
                # Keep the missing sample in history and allow a correction at this time.
                affected = {self._input_nodes[name] for name in invalid}
                for node in self._nodes:
                    if node.index in needed and not affected.isdisjoint(node.args):
                        affected.add(node.index)
                        if node.slot is not None:
                            retry_slots.append((node.slot, previous_slots[node.slot]))
            if self._refusal_inputless or retry_slots:
                slots.append(tuple(values[i] for i in self._refusal_inputless))
            if retry_slots:
                slots.append(tuple(retry_slots))
            slots.append(t)
            return StepState(state.t, tuple(slots)), None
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
        elif numpy_row:
            for path, record in self._first_records.items():
                value = values[record.node]
                dtype = self._nodes[record.node].stream.dtype
                slots[record.slot] = _numpy._record_first(value, t, slots[record.slot], dtype, path)
            return StepState(t, tuple(slots)), [values[i] for i in self._out_index]
        else:
            out = [_public_out(values[i]) for i in self._out_index]
        return StepState(t, tuple(slots)), self._format_outputs(out)

    def _format_outputs(self, out: list[Any]) -> Any:
        if self._out_kind == "single":
            return out[0]
        if self._out_kind == "sequence":
            return out
        return dict(zip(self._out_names, out))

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


def step_program(outputs: Any, inputs: Any = None, *, schedule: str = "own",
                 backend: Literal["numpy", "torch"] = "numpy", device: str | TorchDevice | None = None,
                 record_first: bool | Collection[str] = False,
                 refusal_observers: Iterable[Behavior] = (), strict_inputs: bool = False) -> StepProgram:
    """Compile a Stream graph into a pure per-step program (see the module text).

    ``outputs`` is a Behavior (or a ``rising()`` EventStream), a sequence or a mapping of them;
    ``step`` returns the outputs in the same structure. ``inputs`` maps names to the Behaviors the
    caller fills at each step (``None``: sampled and held data sources and named dynamic
    Binding leaves). Unavailable Binding leaves raise when ``read_inputs()`` samples them.
    ``schedule="own"`` updates each memory node at the times of its own sampling schedule;
    ``schedule="tick"`` updates every memory node at every step.
    ``strict_inputs=True`` checks each tick's sample shapes and exact representation
    of known values for leaves with a known boolean, integer, or floating dtype.
    Leaves with unknown dtype use default admission, for example an empty list or
    event stream with no ``dtype=``, or an empty array series with an incompatible
    initial value. Their shape is not checked either, even with ``shape=``.
    Pass a supported ``dtype=`` to enable checking.

    Strict input checks use the dtype and shape of the discovered source leaf
    or the stream passed in ``inputs=``.
    With automatic discovery, let ``h`` be a source leaf.

    behavior(h, dtype=bool)         # Checks the leaf against bool
    behavior(h.on([]), dtype=bool)  # Input checks ignore the view declaration

    In a single step, a false scalar mask in ``Masked`` marks a sample as missing,
    including on string leaves. On numeric and boolean leaves, lists and tuples can nest
    only up to the leaf rank, and plain array payloads can have any shape.
    Known floating values must be finite. Invalid columns raise
    :class:`StepInputTypeError` together after required input names have been checked.
    ``refusal_observers`` requires ``schedule="tick"`` and declares Behavior subgraphs used
    by the outputs. Each must contain a memory node with an input leaf.
    See :meth:`StepProgram.refuse` for how refused rows update memory.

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

    Torch evaluation and NumPy ``step_batch()`` mark elements with zero divisors
    unknown. NumPy ``step()`` raises ``ZeroDivisionError`` for zero divisors in
    scalar pairs. A weak Python int
    constant outside the range of an integer array operand raises ``OverflowError``.
    Integer overflow in runtime tensor arithmetic wraps. Complex arithmetic on CPU
    and CUDA, and integer scalar division on CUDA, can differ from NumPy by a few
    units in the last place. For finite, well-scaled results, use a relative
    tolerance of four machine epsilons at the result precision.

    ``record_first=True`` records every row-scalar node in a NumPy or Torch tick
    program. A collection of output names or node keys selects their
    subtrees. Reduce an explicitly selected boolean array with ``.all()``
    or ``.any()``. NumPy checks the sample shape of explicitly selected nodes with
    unknown shapes at runtime and raises ``ValueError`` for a non-scalar sample.
    Use :meth:`StepProgram.node_keys` to find aliases and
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
    return StepProgram(outputs, inputs, schedule=schedule, backend=backend, device=device,
                       record_first=record_first, refusal_observers=refusal_observers, strict_inputs=strict_inputs)
