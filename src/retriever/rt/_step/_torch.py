"""Device kernels for the tensor subset of step programs."""

from __future__ import annotations

import operator
from functools import lru_cache
from math import prod
from numbers import Integral
from typing import TYPE_CHECKING, Any, Mapping

from retriever._internal.optional import np_module
from retriever.flow import _behavior_values as _bv
from retriever.rt._step._inputs import is_missing_mask
from retriever.rt._step._types import Masked, StepCompileError, _row_id_tuple

if TYPE_CHECKING:
    import torch


_COMPARE = {"lt": operator.lt, "le": operator.le, "eq": operator.eq,
            "ne": operator.ne, "ge": operator.ge, "gt": operator.gt}
_BINARY_ARITH = {"add": operator.add, "sub": operator.sub, "mul": operator.mul,
                 "truediv": operator.truediv}
_UNARY_ARITH = {"neg": operator.neg, "abs": operator.abs}
_NUMPY_UFUNCS = {"add": "add", "sub": "subtract", "mul": "multiply", "truediv": "true_divide"}
_WEAK_SCALARS = {"i": int, "u": int, "f": float, "c": complex}
_SCALAR_PROBES = {"b": False, "i": 0, "u": 0, "f": 0.0, "c": 0j}
_FOLD_SCALARS = (bool, int, float, complex)
BINARY_ARITH = frozenset(_BINARY_ARITH)
POINTWISE = frozenset(_COMPARE | _BINARY_ARITH | _UNARY_ARITH) | {
    "on", "and", "or", "not", "is_set", "is_missing", "all", "any", "between", "norm", "getitem", "default", "select",
}
FOLDS = frozenset({"held_time", "held_for", "latch", "captured_at", "accumulated_when", "rising", "fold", "prev"})
TEMPORAL = FOLDS | {"frozen_after"}


class TorchKernels:
    """Numeric tensors and boolean known masks on one device per tick."""

    def __init__(self, device: str | torch.device | None = None):
        try:
            import torch
        except ModuleNotFoundError as exc:
            if exc.name != "torch":
                raise
            raise ImportError('step_program: backend="torch" requires PyTorch') from exc
        self.torch = torch
        self.device = torch.device(device) if device is not None else None
        self._constants: dict[torch.device, dict[int, Masked]] = {}
        self._integer_dtypes = {getattr(torch, name) for name in
                                ("int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64")
                                if hasattr(torch, name)}

    def _import(self, value: Any) -> Any:
        # Import a foreign producer once, then use the Tensor's own device.
        if (not isinstance(value, (self.torch.Tensor, np_module().ndarray))
                and hasattr(value, "__dlpack__")):
            return self.torch.from_dlpack(value)
        return value

    def input_kind(self, value: torch.Tensor) -> str:
        if value.dtype == self.torch.bool:
            return "b"
        if value.dtype in self._integer_dtypes:
            return "i"
        return "f" if value.is_floating_point() else "?"

    def prepare(self, columns: dict[str, Any], previous: torch.device | None, *,
                checked: Mapping[str, Any] | None = None,
                missing_placeholders: bool = False) -> tuple[dict[str, Any], torch.device]:
        def convert(v: Any) -> Any:
            if isinstance(v, Masked):
                if missing_placeholders:
                    known = self._import(v.known)
                    if is_missing_mask(known, self.torch):
                        return None
                    return Masked(self._import(v.data), known)
                return Masked(self._import(v.data), self._import(v.known))
            return self._import(v)

        values = {name: v if checked is not None and name in checked else convert(v) for name, v in columns.items()}
        if self.device is not None:
            device = self.device
            if device.type == "cuda" and device.index is None:
                device = self.torch.device("cuda", self.torch.cuda.current_device())
            return values, device
        # Infer the device from live inputs, before admission moves their masks.
        sources = values if checked is None else {**values, **checked}
        devices = {x.device for v in sources.values()
                   for x in (v if type(v) is Masked else (v,))
                   if issubclass(type(x), self.torch.Tensor)}
        if len(devices) > 1:
            raise ValueError('step_program: Torch inputs span several devices; pass device= explicitly')
        return values, next(iter(devices), previous or self.torch.device("cpu"))

    def as_tensor(self, value: Any, device: torch.device | None = None,
                  dtype: torch.dtype | None = None) -> torch.Tensor:
        torch = self.torch
        value = self._import(value)
        np = np_module()
        if isinstance(value, (np.ndarray, list, tuple, float, complex)):
            # Match Python/NumPy inference (not torch's process-wide default float dtype).
            value = np.asarray(value)
            if not value.flags.writeable or any(s < 0 for s in value.strides):
                value = value.copy()
        target = self.device if device is None else device
        if target is None or target.type != "cuda":
            return torch.as_tensor(value, dtype=dtype, device=target)
        if isinstance(value, torch.Tensor):
            if value.device.type == "cpu" and value.is_pinned():
                # Stage a snapshot so the caller can reuse the pinned buffer after the tick.
                value = torch.empty_like(value, device="cpu", pin_memory=False).copy_(value)
        else:
            value = torch.as_tensor(value, device="cpu")
        return value.to(device=target, dtype=dtype, non_blocking=True)

    def ingest(self, value: Any, device: torch.device | None = None) -> Masked:
        torch = self.torch
        if value is None:
            return self.missing((), device)
        np = np_module()
        if isinstance(value, np.ma.MaskedArray):
            value = Masked(np.ma.getdata(value), ~np.ma.getmaskarray(value))
        data = self.as_tensor(value.data if isinstance(value, Masked) else value, device)
        known = (torch.broadcast_to(self.as_tensor(value.known, data.device, torch.bool), data.shape)
                 if isinstance(value, Masked) else torch.ones_like(data, dtype=torch.bool))
        if data.is_floating_point() or data.is_complex():
            known = known & ~torch.isnan(data)
        return Masked(data, known)

    def constant(self, index: int, value: Masked, device: torch.device) -> Masked:
        cached = self._constants.setdefault(device, {})
        result = cached.get(index)
        if result is None:
            # The compiler already applied the missing-value rules to this snapshot.
            result = Masked(self.as_tensor(value.data, device), self.as_tensor(value.known, device))
            cached[index] = result
        if device.type == "cuda":
            stream = self.torch.cuda.current_stream(device)
            result.data.record_stream(stream)
            result.known.record_stream(stream)
        return result

    def tick(self, t: float, device: torch.device) -> Masked:
        torch = self.torch
        cpu_time = torch.tensor(t, dtype=torch.float64, device="cpu")
        time = cpu_time.to(device, non_blocking=device.type == "cuda")
        return Masked(time, torch.ones_like(time, dtype=torch.bool))

    def missing(self, shape: tuple[int, ...], device: torch.device | None, dtype: Any = None) -> Masked:
        torch = self.torch
        tensor_dtype = torch.float64
        if dtype is not None:
            try:
                tensor_dtype = torch.from_numpy(np_module().empty((), dtype=dtype)).dtype
            except TypeError:
                pass  # A missing sample has no payload to convert.
        dev = self.device if device is None else device
        return Masked(torch.zeros(shape, device=dev, dtype=tensor_dtype),
                      torch.zeros(shape, device=dev, dtype=torch.bool))

    def repeat_rows(self, value: Masked, size: int) -> Masked:
        shape = (size, *value.data.shape)
        return Masked(value.data.expand(shape), value.known.expand(shape))

    @staticmethod
    def move_sample(value: Masked, device: torch.device) -> Masked:
        return Masked(value.data.to(device, non_blocking=device.type == "cuda"),
                      value.known.to(device, non_blocking=device.type == "cuda"))

    def move_slot(self, slot: tuple, device: torch.device, *, logged_fold: bool) -> tuple:
        if logged_fold:
            _, acc, cursor, winner = slot
            acc = self.move_fold_value(acc, device)
            return acc[0].data, acc, cursor, winner
        moved = []
        for item in slot:
            if isinstance(item, Masked):
                item = self.move_sample(item, device)
            elif isinstance(item, self.torch.Tensor):
                item = item.to(device, non_blocking=device.type == "cuda")
            moved.append(item)
        return tuple(moved)

    def normalize_row_ids(self, row_ids: Any) -> tuple[int | str, ...] | torch.Tensor:
        torch, np = self.torch, np_module()
        if isinstance(row_ids, (torch.Tensor, np.ndarray)):
            if row_ids.ndim != 1:
                raise ValueError("step_batch: row IDs must be one-dimensional")
            if isinstance(row_ids, torch.Tensor):
                if row_ids.dtype in self._integer_dtypes:
                    dtype = row_ids.dtype if row_ids.dtype == getattr(torch, "uint64", None) else torch.int64
                    return row_ids.to(dtype=dtype).contiguous()
                if row_ids.numel() == 0:
                    return ()
                raise TypeError("step_batch: each row ID must be an integer or string")
            if row_ids.dtype.kind in "iu" and not np.ma.isMaskedArray(row_ids):
                dtype = np.uint64 if row_ids.dtype.kind == "u" and row_ids.dtype.itemsize == 8 else np.int64
                if dtype != np.uint64 or hasattr(torch, "uint64"):
                    array = np.ascontiguousarray(row_ids, dtype=dtype)
                    if not array.flags.writeable:
                        array = array.copy()
                    return torch.from_numpy(array)
            row_ids = row_ids.tolist()
        return _row_id_tuple(row_ids)

    def batch_rows(self, row_ids: Any, previous: tuple[int | str, ...] | torch.Tensor | None,
                   state_device: torch.device | None) -> tuple[tuple[int | str, ...] | torch.Tensor,
                                                               list[int] | torch.Tensor | None]:
        torch = self.torch
        ids = self.normalize_row_ids(row_ids)
        if isinstance(ids, tuple):
            if len(set(ids)) != len(ids):
                raise ValueError("step_batch: duplicate row ID")
            if previous is None:
                return ids, None
            if isinstance(previous, tuple):
                if ids == previous:
                    return previous, None
                lookup = {row: i for i, row in enumerate(previous)}
                return ids, [lookup.get(row, len(previous)) for row in ids]
            return ids, self._remap_mixed_rows(previous, ids, previous_is_tensor=True)

        keys = ids.view(torch.int64)
        if (isinstance(previous, torch.Tensor) and ids.device == previous.device
                and ids.dtype == previous.dtype and ids.shape == previous.shape
                and torch.equal(keys, previous.view(torch.int64))):
            return previous, None
        if torch.unique(keys).numel() != ids.numel():
            raise ValueError("step_batch: duplicate row ID")
        ids = ids.clone()  # Snapshot the ordering before the caller can change its array.
        if previous is None:
            return ids, None
        if isinstance(previous, tuple):
            return ids, self._remap_mixed_rows(ids, previous, previous_is_tensor=False)

        device = ids.device if ids.device.type == "cuda" else previous.device
        if device.type == "cpu" and state_device is not None:
            device = state_device
        old_keys = previous.view(torch.int64).to(device, non_blocking=device.type == "cuda")
        new_keys = ids.view(torch.int64).to(device, non_blocking=device.type == "cuda")
        take = self._search_rows(old_keys, new_keys, different_signedness=previous.dtype != ids.dtype)
        return ids, take

    def _search_rows(self, previous: torch.Tensor, keys: torch.Tensor, *,
                     different_signedness: bool = False) -> torch.Tensor:
        torch = self.torch
        size = previous.numel()
        if size == 0:
            return torch.zeros_like(keys)
        ordered, order = torch.sort(previous)
        where = torch.searchsorted(ordered, keys).clamp_max_(size - 1)
        present = ordered.index_select(0, where) == keys
        if different_signedness:
            # An upper-half uint64 and a negative int64 can share bits, but never a value.
            present &= keys >= 0
        return torch.where(present, order.index_select(0, where), size)

    def _remap_mixed_rows(self, tensor_ids: torch.Tensor, python_ids: tuple[int | str, ...], *,
                          previous_is_tensor: bool) -> torch.Tensor:
        torch = self.torch
        device = tensor_ids.device
        bounds = torch.iinfo(tensor_ids.dtype)
        pairs = [(row, i) for i, row in enumerate(python_ids)
                 if isinstance(row, int) and bounds.min <= row <= bounds.max]
        rows, positions = zip(*pairs) if pairs else ((), ())
        keys = torch.tensor(rows, dtype=tensor_ids.dtype, device="cpu").view(torch.int64)
        keys = keys.to(device, non_blocking=tensor_ids.is_cuda)
        indices = torch.tensor(positions, dtype=torch.int64, device="cpu").to(
            device, non_blocking=tensor_ids.is_cuda)
        storage = tensor_ids.view(torch.int64)
        if previous_is_tensor:
            take = storage.new_full((len(python_ids),), storage.numel())
            return take.index_copy_(0, indices, self._search_rows(storage, keys))
        indices = torch.cat((indices, indices.new_full((1,), len(python_ids))))
        return indices.index_select(0, self._search_rows(keys, storage))

    @staticmethod
    def _align_rows(a: Masked, b: Masked) -> tuple[Masked, Masked]:
        # Broadcast sample axes independently of the leading row axis.
        if a.data.ndim < b.data.ndim:
            shape = (a.data.shape[0], *(1,) * (b.data.ndim - a.data.ndim), *a.data.shape[1:])
            a = Masked(a.data.reshape(shape), a.known.reshape(shape))
        elif b.data.ndim < a.data.ndim:
            b, a = TorchKernels._align_rows(b, a)
        return a, b

    @staticmethod
    @lru_cache(maxsize=None)
    def _numpy_dtype(dtype: torch.dtype) -> Any:
        import torch

        # NumPy has no bfloat16. Resolve it as float32 and restore bfloat16
        # when the other operand does not require a wider representation.
        dtype = torch.float32 if dtype == torch.bfloat16 else dtype
        return torch.empty(0, dtype=dtype, device="cpu").numpy().dtype

    @classmethod
    @lru_cache(maxsize=None)
    def _scalar_dtype(cls, dtype: torch.dtype) -> torch.dtype:
        import torch

        kind = cls._numpy_dtype(dtype).kind
        return {"b": torch.int64, "i": torch.int64, "u": torch.int64,
                "f": torch.float64, "c": torch.complex128}[kind]

    @classmethod
    @lru_cache(maxsize=256)
    def _binary_dtype(cls, op: str, left: torch.dtype, right: torch.dtype,
                      sample_scalars: tuple[bool, bool]) -> torch.dtype:
        import torch

        np = np_module()
        if all(sample_scalars):
            # NumPy step() unboxes scalar samples before applying Python arithmetic.
            left, right = cls._scalar_dtype(left), cls._scalar_dtype(right)
            sample_scalars = (False, False)
        dtypes = (left, right)
        operands = tuple(_WEAK_SCALARS.get(dt.kind, dt) if scalar else dt
                         for dt, scalar in zip(map(cls._numpy_dtype, dtypes), sample_scalars))
        ufunc = getattr(np, _NUMPY_UFUNCS[op])
        _, _, result = ufunc.resolve_dtypes((*operands, None))
        if result == np.dtype("float32") and any(
            dt == torch.bfloat16 and not scalar for dt, scalar in zip(dtypes, sample_scalars)
        ) and all(
            scalar or dt in (torch.bfloat16, torch.bool, torch.int8, torch.uint8)
            for dt, scalar in zip(dtypes, sample_scalars)
        ):
            return torch.bfloat16
        return torch.from_numpy(np.empty(0, dtype=result)).dtype

    @staticmethod
    @lru_cache(maxsize=256)
    def check_weak_int(value: int, array_dtype: Any) -> None:
        if array_dtype.kind in "iu":
            bounds = np_module().iinfo(array_dtype)
            if not bounds.min <= value <= bounds.max:
                raise OverflowError(f"Python integer {value} out of bounds for {array_dtype}")

    def check_weak_int_tensor(self, value: int, data: torch.Tensor, *, batched: bool) -> None:
        if data.ndim > int(batched) and data.dtype in self._integer_dtypes:
            self.check_weak_int(value, self._numpy_dtype(data.dtype))

    def _cpu_integer_scalar_division(self, left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        # Python divides the original integers without rounding them to float64 first.
        np = np_module()
        divide = np.vectorize(lambda x, y: operator.truediv(x, y) if y else np.divide(x, y),
                              otypes=[np.float64])
        with np.errstate(all="ignore"):
            return self.torch.from_numpy(divide(left.resolve_neg().numpy(), right.resolve_neg().numpy()))

    def _unary_arithmetic(self, op: str, data: torch.Tensor, sample_scalar: bool) -> torch.Tensor:
        if sample_scalar:
            data = data.to(self._scalar_dtype(data.dtype))
        if op == "abs" and self._numpy_dtype(data.dtype).kind in "bu":
            return data
        storage = self._indexable_storage(data)
        result = _UNARY_ARITH[op](storage)
        return result if storage.dtype == data.dtype else result.view(data.dtype)

    def _division_known(self, a: Masked, b: Masked, divisor: torch.Tensor, result: torch.Tensor, *,
                        batched: bool, sample_scalars: tuple[bool, bool]) -> torch.Tensor:
        torch = self.torch
        known = a.known & b.known & (divisor != 0)
        if all(sample_scalars):
            return known
        # Masked division applies NumPy's domain check to the entire sample.
        # Reduce only sample axes so a masked row cannot affect another row.
        masked_rows, magnitudes = [], []
        for operand, scalar in zip((a, b), sample_scalars):
            data = operand.data
            if scalar:
                data = data.to(self._scalar_dtype(data.dtype))
            else:
                axes = tuple(range(int(batched), data.ndim))
                masked_rows.append((~operand.known).any(dim=axes, keepdim=True))
            magnitudes.append(self._unary_arithmetic("abs", data, False).to(torch.float64))
        masked = masked_rows[0] if len(masked_rows) == 1 else masked_rows[0] | masked_rows[1]
        left, right = magnitudes
        scaled = left * np_module().finfo(float).tiny
        bad = (scaled >= right) | ~torch.isfinite(result)
        return known & ~(masked & bad)

    def pointwise(self, op: str, args: list[Masked], axis: Any, *, batched: bool = False) -> Masked:
        torch = self.torch
        a = args[0]
        if len(args) == 2:
            b = args[1]
            sample_scalars = (a.data.ndim == int(batched), b.data.ndim == int(batched))
            if batched:
                a, b = self._align_rows(a, b)
        if op == "on":
            return a
        if op in _BINARY_ARITH:
            dtype = self._binary_dtype(op, a.data.dtype, b.data.dtype, sample_scalars)
            left, right = a.data.to(dtype), b.data.to(dtype)
            if left.device.type == "cpu" and op == "truediv" and all(sample_scalars) and all(
                self._numpy_dtype(value.dtype).kind in "biu" for value in (a.data, b.data)
            ):
                result = self._cpu_integer_scalar_division(a.data, b.data)
            else:
                result = _BINARY_ARITH[op](self._indexable_storage(left), self._indexable_storage(right))
            if result.dtype != dtype:
                result = result.view(dtype)
            known = (self._division_known(a, b, right, result, batched=batched, sample_scalars=sample_scalars)
                     if op == "truediv" else a.known & b.known)
            if result.is_floating_point() or result.is_complex():
                known = known & ~torch.isnan(result)
            return Masked(result, known)
        if op in _UNARY_ARITH:
            return Masked(self._unary_arithmetic(op, a.data, a.data.ndim == int(batched)), a.known)
        if op in _COMPARE:
            left, right = a.data, b.data
            if batched and left.dtype != right.dtype and sample_scalars[0] != sample_scalars[1]:
                # Reconstruct scalar-vs-array promotion without reading a device value.
                scalar, array = (left, right) if sample_scalars[0] else (right, left)
                dtype = torch.result_type(torch.empty((), dtype=scalar.dtype, device="meta"), array)
                left, right = left.to(dtype), right.to(dtype)
            return Masked(_COMPARE[op](left, right), a.known & b.known)
        if op in ("is_set", "is_missing"):
            return Masked(a.known if op == "is_set" else ~a.known, torch.ones_like(a.known))
        true = a.data.bool() & a.known
        false = ~a.data.bool() & a.known
        if op == "not":
            return Masked(false, a.known)
        if op in ("and", "or"):
            b_val = b.data.bool()
            if op == "and":
                true, false = true & (b_val & b.known), false | (~b_val & b.known)
            else:
                true, false = true | (b_val & b.known), false & (~b_val & b.known)
            return Masked(true, true | false)
        if isinstance(axis, list):
            axis = tuple(axis)
        ndim = a.data.ndim - int(batched)
        if batched and (ndim == 0 or axis == ()):
            return Masked(true, a.known)
        if batched and axis is None:
            dim = tuple(range(1, a.data.ndim))
        elif batched:
            dims = axis if isinstance(axis, tuple) else (axis,)
            if any(not -ndim <= d < ndim for d in dims):
                raise IndexError(f"step_program: reduction axis {axis!r} is out of range for a {ndim}-D sample")
            dim = tuple(d % ndim + 1 for d in dims)
        else:
            dim = None if ndim == 0 else axis
        missing = torch.any(~a.known, dim=dim)
        if op == "all":
            false = torch.any(false, dim=dim)
            return Masked(~false, false | ~missing)
        true = torch.any(true, dim=dim)
        return Masked(true, true | ~missing)

    @staticmethod
    def check_select_dtype(dtype: Any, path: str) -> None:
        if dtype.kind not in "biufc":
            raise StepCompileError(
                f"step_program: select at {path} requires numeric or bool branches on Torch, got {dtype}")

    def check_select_sample(self, value: Any, path: str) -> None:
        if isinstance(value, Masked):
            value = value.data
        np = np_module()
        if not isinstance(value, np.ndarray):
            if isinstance(value, self.torch.Tensor) or hasattr(value, "__dlpack__"):
                return
            value = _bv.norm(value)
        if value is not None:
            self.check_select_dtype(np.asarray(value).dtype, path)

    def select(self, control: Masked, a: Masked, b: Masked, *,
               missing_a: bool, missing_b: bool, batched: bool, path: str) -> Masked:
        if control.data.ndim == int(batched) and (
            a.data.shape != b.data.shape or a.data.dtype != b.data.dtype
        ):
            if not batched:
                selected = a if control.data.item() else b
                return Masked(selected.data, control.known & selected.known)
            if not (missing_a or missing_b):
                if a.data.shape != b.data.shape:
                    raise ValueError(f"step_batch: select at {path} needs matching branch shapes")
                np = np_module()
                dtypes = [self._numpy_dtype(v.data.dtype) for v in (a, b)]
                common = np.result_type(*dtypes)
                if common.kind in "fc":
                    precision = np.finfo(common).nmant + 1
                    if any(d.kind in "iu" and d.itemsize * 8 - (d.kind == "i") > precision
                           for d in dtypes):
                        raise ValueError(f"step_batch: select at {path} needs a lossless common branch dtype")
        if batched:
            ndim = max(control.data.ndim, a.data.ndim, b.data.ndim)
            control, a, b = (
                Masked(self._pad_sample_axes(v.data, ndim), self._pad_sample_axes(v.known, ndim))
                for v in (control, a, b)
            )

        # A wholly missing operand has no value to contribute to promotion.
        if missing_a:
            dtype = b.data.dtype
        elif missing_b or a.data.dtype == b.data.dtype:
            dtype = a.data.dtype
        else:
            np = np_module()
            promoted = np.promote_types(self._numpy_dtype(a.data.dtype), self._numpy_dtype(b.data.dtype))
            dtype = self.torch.from_numpy(np.empty(0, dtype=promoted)).dtype
        choose_a = control.data.bool()
        data = self._fold_where(choose_a, a.data.to(dtype), b.data.to(dtype))
        known = control.known & self.torch.where(choose_a, a.known, b.known)
        return Masked(data, known)

    def between(self, args: list[Masked], tolerance: Masked, *, has_lo: bool, batched: bool) -> Masked:
        x = args[0]
        result = Masked(x.known, x.known)
        for i, bound in enumerate(args[1:]):
            lower = has_lo and i == 0
            adjusted = self.pointwise("sub" if lower else "add", [bound, tolerance], None, batched=batched)
            op = "ge" if lower else "le"
            # NumPy uses weak scalars beside arrays and Python comparisons
            # for two scalar samples.
            x_scalar = x.data.ndim == int(batched)
            bound_scalar = adjusted.data.ndim == int(batched)
            left, right = x, adjusted
            if x_scalar != bound_scalar:
                scalar, array = (x, adjusted) if x_scalar else (adjusted, x)
                np = np_module()
                scalar_dtype = self._numpy_dtype(scalar.data.dtype)
                array_dtype = self._numpy_dtype(array.data.dtype)
                dtype = np.result_type(array_dtype, _SCALAR_PROBES[scalar_dtype.kind])
                target = self.torch.from_numpy(np.empty(0, dtype=dtype)).dtype
                left, right = Masked(x.data.to(target), x.known), Masked(adjusted.data.to(target), adjusted.known)
            comparison = (self._scalar_between_compare(left, right, lower=lower)
                          if x_scalar and bound_scalar
                          else self.pointwise(op, [left, right], None, batched=batched))
            result = self.pointwise("and", [result, comparison], None, batched=batched)
        return result

    def _scalar_between_compare(self, left: Masked, right: Masked, *, lower: bool) -> Masked:
        left_data, right_data = left.data, right.data
        if left_data.is_floating_point() and self._numpy_dtype(right_data.dtype).kind in "biu":
            data = self._compare_integer_to_float(right_data, left_data, lower=not lower)
        elif right_data.is_floating_point() and self._numpy_dtype(left_data.dtype).kind in "biu":
            data = self._compare_integer_to_float(left_data, right_data, lower=lower)
        else:
            cmp = operator.ge if lower else operator.le
            data = cmp(left_data, right_data)
        return Masked(data, left.known & right.known)

    def _compare_integer_to_float(self, integer: torch.Tensor, floating: torch.Tensor, *,
                                  lower: bool) -> torch.Tensor:
        # Comparing as float64 rounds large integers. Round the boundary
        # instead, then compare in integer space, as a Python scalar does.
        torch = self.torch
        floating = floating.to(torch.float64)
        boundary = floating.ceil() if lower else floating.floor()
        if integer.dtype == torch.uint64:
            limit_lo, limit_hi = 0.0, float(2**64)
            midpoint = float(2**63)
            # Signed order of the rotated representations is unsigned order.
            signed = torch.where(boundary >= midpoint, boundary - limit_hi, boundary)
            lhs = integer.view(torch.int64) ^ -(2**63)
            rhs = signed.to(torch.int64) ^ -(2**63)
        else:
            limit_lo, limit_hi = -float(2**63), float(2**63)
            lhs, rhs = integer.to(torch.int64), boundary.to(torch.int64)
        if lower:
            return (boundary < limit_hi) & ((boundary < limit_lo) | (lhs >= rhs))
        return (boundary >= limit_lo) & ((boundary >= limit_hi) | (lhs <= rhs))

    def norm(self, value: Masked, axis: int | None, *, batched: bool) -> Masked:
        torch = self.torch
        data, known = value
        ndim = data.ndim - int(batched)
        if not (data.is_floating_point() or data.is_complex()):
            data = data.to(torch.float64)
        if ndim == 0:
            result = (data.real.square() + data.imag.square()).sqrt() if data.is_complex() else data.square().sqrt()
        else:
            if axis is None:
                shape = (data.shape[0], prod(data.shape[1:])) if batched else (-1,)
                data, known = data.reshape(shape), known.reshape(shape)
                dim = int(batched)
            else:
                if not -ndim <= axis < ndim:
                    raise IndexError(f"step_program: norm axis {axis!r} is out of range for a {ndim}-D sample")
                dim = axis % ndim + int(batched)
            if data.is_complex():
                squares = data.real.square() + data.imag.square()
            elif axis is None and data.dtype == torch.float16:
                # NumPy's flattened norm takes a dot product before sqrt.
                squares = data.float().square()
            else:
                squares = data.square()
            result = squares.sum(dim).to(data.real.dtype).sqrt()
            known = known.all(dim)
        return Masked(result, known & ~torch.isnan(result))

    @staticmethod
    def compile_getitem(key: Any, shape: tuple[int, ...] | None, path: str) -> tuple[tuple[int, ...], Any]:
        np = np_module()
        parts = key if isinstance(key, tuple) else (key,)
        normalized = []
        error = (f'step_program: getitem at {path} requires fixed-shape integer indexing on backend="torch"; '
                 'the NumPy backend supports data-dependent indexing')
        for part in parts:
            if part is None or part is Ellipsis or isinstance(part, slice) or (
                isinstance(part, Integral) and not isinstance(part, (bool, np.bool_))
            ):
                normalized.append(part)
                continue
            if not isinstance(part, (list, tuple, np.ndarray)) or np.ma.is_masked(part):
                raise StepCompileError(error)
            sequence = isinstance(part, (list, tuple))
            try:
                part = np.asarray(part)
            except (TypeError, ValueError) as exc:
                raise StepCompileError(error) from exc
            if part.dtype.kind not in "iu":
                if part.size or not sequence:
                    raise StepCompileError(error)
                part = part.astype(np.intp)
            normalized.append(part)
        if shape is None:
            raise StepCompileError(error)
        key = tuple(normalized)
        try:
            # Use strided coordinate views so compiling a small slice does not
            # allocate an array the size of the input sample.
            view = np.broadcast_to(np.zeros((), dtype=np.intp), shape)
            indices = np.array(view[key], copy=True)
            for axis, size in enumerate(shape):
                stride = prod(shape[axis + 1:])
                coords = np.arange(size, dtype=np.intp).reshape(
                    (1,) * axis + (size,) + (1,) * (len(shape) - axis - 1))
                indices += np.broadcast_to(coords, shape)[key] * stride
        except (IndexError, TypeError, ValueError) as exc:
            raise StepCompileError(f"{error}: {exc}") from exc
        return shape, indices

    def getitem(self, value: Masked, indices: torch.Tensor, shape: tuple[int, ...], *,
                missing: bool, batched: bool, path: str) -> Masked:
        prefix = value.data.shape[:int(batched)]
        if missing:
            return Masked(value.data.new_zeros((*prefix, *indices.shape)),
                          value.known.new_zeros((*prefix, *indices.shape)))
        if value.data.shape[int(batched):] != shape:
            raise ValueError(f"step_program: getitem at {path} expected sample shape {shape}")
        flat_shape = (*prefix, prod(shape))
        out_shape = (*prefix, *indices.shape)
        take = indices.reshape(-1)
        data = self._indexable_storage(value.data).reshape(flat_shape).index_select(-1, take)
        known = value.known.reshape(flat_shape).index_select(-1, take)
        return Masked(data.reshape(out_shape).view(value.data.dtype), known.reshape(out_shape))

    @staticmethod
    def default_dtype(sample: _bv.Meta, fill: _bv.Meta, path: str) -> Any:
        if sample.dtype is None or fill.dtype is None or fill.shape is None:
            return None
        np = np_module()
        source = sample.dtype
        dtype, _ = _bv.default_meta(sample._replace(shape=sample.shape or ()), fill)
        if dtype is None:
            fill_type = _SCALAR_PROBES[fill.dtype.kind] if sample.shape and fill.shape == () else fill.dtype
            dtype = np.result_type(source, fill_type)
        exact = np.can_cast(source, dtype, casting="safe")
        if source.kind in "iu" and dtype.kind in "fc":
            # NumPy's safe-cast table can accept integers wider than the mantissa.
            integer_bits = np.iinfo(source).bits - (source.kind == "i")
            exact = np.finfo(dtype).nmant + 1 >= integer_bits
        if not exact:
            raise StepCompileError(
                f"step_program: default at {path} promotes {source} to {dtype}, which cannot represent "
                "every sample value exactly. Use a fill of the sample's dtype or the NumPy backend.")
        return dtype

    def default(self, value: Masked, fill: Masked, dtype: Any, fill_meta: _bv.Meta, *,
                missing: bool, batched: bool, fill_is_none: bool, path: str) -> Masked:
        if fill_is_none:
            return value
        if dtype is None and not missing:
            sample_axes = slice(int(batched), None)
            sample_meta = _bv.Meta(self._numpy_dtype(value.data.dtype), value.data.shape[sample_axes])
            fill_meta = fill_meta._replace(dtype=self._numpy_dtype(fill.data.dtype), shape=fill.data.shape[sample_axes])
            dtype = self.default_dtype(sample_meta, fill_meta, path)
        target = fill.data.dtype if dtype is None else self.torch.from_numpy(np_module().empty(0, dtype=dtype)).dtype
        if batched:
            value, fill = self._align_rows(value, fill)
        data = self._fold_where(value.known, value.data.to(target), fill.data.to(target))
        return Masked(data, value.known | fill.known)

    def _take_rows(self, data: torch.Tensor, take: torch.Tensor, fill: float = 0) -> torch.Tensor:
        # Append an initial row for new IDs, including after an empty batch.
        storage = self._indexable_storage(data)
        initial = storage.new_full((1, *storage.shape[1:]), fill)
        rows = self.torch.cat((storage, initial)).index_select(0, take)
        return rows if rows.dtype == data.dtype else rows.view(data.dtype)

    def _indexable_storage(self, data: torch.Tensor) -> torch.Tensor:
        # Torch releases may lack gather/where for the wider unsigned dtypes.
        torch = self.torch
        dtype = data.dtype
        for bits in (16, 32, 64):
            if dtype == getattr(torch, f"uint{bits}", None):
                return data.view(getattr(torch, f"int{bits}"))
        return data

    def reorder_slot(self, op: str, slot: tuple, indices: list[int] | torch.Tensor) -> tuple:
        data, output = slot[:2]
        if isinstance(indices, list):
            indices = self.torch.tensor(indices, dtype=self.torch.long, device="cpu")
        take = indices.to(data.device, non_blocking=data.is_cuda)
        if op == "first_ticks":
            first_false = slot[2]
            return (self._take_rows(data, take, float("nan")),
                    self._take_rows(output, take),
                    None if first_false is None else self._take_rows(first_false, take, float("nan")))
        if op == "prev":
            start, missing = slot[3:]
            value = Masked(self._take_fold_rows(data, start.data, take),
                           self._take_fold_rows(slot[1].known, start.known, take))
            return value.data, value, output, start, missing
        if op == "fold":
            initial = slot[2]
            value = Masked(self._take_fold_rows(output.data, initial.data, take),
                           self._take_fold_rows(output.known, initial.known, take))
            return value.data, value, initial
        fill = float("nan") if op in ("held_time", "held_for") else 0
        data = self._take_rows(data, take, fill)
        if op == "captured_at":
            known = self._take_rows(output.known, take)
            captured = take < output.data.shape[0] if slot[2] is None else self._take_rows(slot[2], take)
            return data, Masked(data, known), captured
        if op == "frozen_after":
            return data, Masked(data, self._take_rows(output.known, take))
        if op == "accumulated_when":
            return data, output, self._take_rows(slot[2], take, float("nan"))
        # Tick-mode folds replace their cached output before consumers read it.
        return data, output

    def record_first(self, value: Masked, t: float, slot: tuple | None) -> tuple:
        torch = self.torch
        data, known = value
        if slot is None:
            unseen = torch.full(known.shape, float("nan"), device=known.device, dtype=torch.float64)
            first_unknown, first_false = unseen, None
        else:
            first_unknown = slot[0].to(known.device, non_blocking=True)
            first_false = slot[2]
        first_unknown = torch.where(~known & torch.isnan(first_unknown), t, first_unknown)
        if data is not None and data.dtype == torch.bool:
            if first_false is None:
                first_false = torch.full_like(first_unknown, float("nan"))
            else:
                first_false = first_false.to(known.device, non_blocking=True)
            first_false = torch.where(known & ~data & torch.isnan(first_false), t, first_false)
        else:
            first_false = None
        return first_unknown, known.clone(), first_false

    def _take_fold_rows(self, data: torch.Tensor, initial: torch.Tensor, take: torch.Tensor) -> torch.Tensor:
        storage = self._indexable_storage(data)
        fill = self._indexable_storage(initial).unsqueeze(0)
        return self.torch.cat((storage, fill)).index_select(0, take).view(data.dtype)

    def check_prev_initial(self, initial: Masked, sample: Masked, path: str, *, batched: bool) -> None:
        if (sample.data.shape[int(batched):] != initial.data.shape or not np_module().can_cast(
            self._numpy_dtype(initial.data.dtype), self._numpy_dtype(sample.data.dtype), casting="safe"
        )):
            raise StepCompileError(
                f'step_program: prev at {path} requires an initial value with the sample shape '
                'and a dtype that casts safely to the sample dtype on backend="torch"')

    def prev(self, sample: Masked, slot: tuple | None, initial: Masked | None, *,
             fire: bool, batched: bool, missing: bool) -> tuple[tuple | None, Masked]:
        split = int(batched)
        if missing and slot is not None:
            # A wholly absent column has no runtime dtype or shape of its own.
            old = slot[1]
            shape = (*sample.data.shape[:split], *old.data.shape[split:])
            sample = Masked(old.data.new_zeros(shape, device=sample.data.device),
                            old.known.new_zeros(shape, device=sample.data.device))
        if initial is None:
            shape = sample.data.shape[split:]
            initial = Masked(sample.data.new_zeros(shape), sample.known.new_zeros(shape))
        else:
            initial = Masked(initial.data.to(sample.data.dtype), initial.known)
        start = self.repeat_rows(initial, len(sample.data)) if batched else initial
        if slot is None:
            output = start
        elif fire:
            old = slot[1]
            if slot[4] and not missing and (old.data.shape != sample.data.shape or old.data.dtype != sample.data.dtype):
                output = Masked(self.torch.zeros_like(sample.data), self.torch.zeros_like(sample.known))
            else:
                output = Masked(old.data.to(sample.data.device, non_blocking=True),
                                old.known.to(sample.data.device, non_blocking=True))
        else:
            output = slot[2]
        if not fire:
            return slot, output
        saved = Masked(sample.data.clone(), sample.known.clone())
        return (saved.data, saved, output, initial, missing), output

    def rising(self, sample: Masked, slot: tuple | None, *, fire: bool, batched: bool) -> tuple[tuple, Masked]:
        if sample.data.ndim != int(batched):
            raise TypeError("Behavior.rising needs a scalar boolean value (got an array value)")
        old = self.torch.zeros_like(sample.known) if slot is None else slot[0].to(sample.data.device)
        current = (sample.data.bool() & sample.known) if fire else old
        edge = current & ~old
        return (current, None), Masked(edge, self.torch.ones_like(edge))

    @staticmethod
    def check_rising_reducer(op: str, initial: Any, path: str) -> None:
        # A live batch needs one dtype and shape even when only some rows fire.
        if initial is None or (op == "add" and type(initial) is bool):
            raise StepCompileError(
                f"step_program: fold at {path} requires a dtype-stable numeric initial value for rising()")
        if op in ("max", "min"):
            choose = max if op == "max" else min
            try:
                meta = np_module().asarray(initial)
                stable = choose(initial, True) is initial or (meta.dtype.kind == "b" and meta.ndim == 0)
            except (TypeError, ValueError):
                stable = False
            if not stable:
                raise StepCompileError(
                    f"step_program: fold at {path} with {op} can change the dtype or shape on a rising edge. "
                    "Use numpy.maximum or numpy.minimum for elementwise extrema.")

    def fold_value(self, raw: Any, device: torch.device) -> tuple[Masked, type | None]:
        """Import a logged value without replacing raw NaN with a masked operand."""
        np = np_module()
        if raw is None:
            return self.missing((), device), type(None)
        dtype = type(raw) if type(raw) in _FOLD_SCALARS else None
        if isinstance(raw, np.ma.MaskedArray):
            value = Masked(self.as_tensor(np.ma.getdata(raw), device),
                           self.as_tensor(~np.ma.getmaskarray(raw), device))
        else:
            data = self.as_tensor(raw, device)
            value = Masked(data, self.torch.ones_like(data, dtype=self.torch.bool))
        return value, dtype

    @staticmethod
    def move_fold_value(acc: tuple[Masked, type | None], device: torch.device) -> tuple[Masked, type | None]:
        value, weak = acc
        return Masked(value.data.to(device), value.known.to(device)), weak

    @staticmethod
    def fold_output(acc: tuple[Masked, type | None]) -> Masked:
        value = acc[0]
        if value.data.is_floating_point() or value.data.is_complex():
            return Masked(value.data, value.known & ~value.data.isnan())
        return value

    @classmethod
    @lru_cache(maxsize=256)
    def _event_dtype(cls, op: str, left: torch.dtype, right: torch.dtype,
                     left_weak: type | None, right_weak: type | None) -> tuple[torch.dtype, type | None]:
        import torch

        if op == "add" and left_weak and right_weak:
            dtype = max((left_weak, right_weak, int), key=_FOLD_SCALARS.index)
            return torch.from_numpy(np_module().empty((), dtype=dtype)).dtype, dtype
        np = np_module()
        ufunc = getattr(np, op.removeprefix("numpy_"))
        operands = tuple(weak if weak in (int, float, complex) else cls._numpy_dtype(dtype)
                         for dtype, weak in ((left, left_weak), (right, right_weak)))
        result = ufunc.resolve_dtypes((*operands, None))[2]
        return torch.from_numpy(np.empty((), dtype=result)).dtype, None

    def _fold_where(self, take: torch.Tensor, new: torch.Tensor, old: torch.Tensor) -> torch.Tensor:
        return self.torch.where(take, self._indexable_storage(new), self._indexable_storage(old)).view(old.dtype)

    def _ordered_fold_operand(self, data: torch.Tensor) -> torch.Tensor:
        storage = self._indexable_storage(data)
        if storage.dtype != data.dtype:
            return storage ^ self.torch.iinfo(storage.dtype).min
        return storage

    def reduce_event(self, op: str, acc: tuple[Masked, type | None],
                     event: tuple[Masked, type | None], *, live: bool = False) -> tuple[Masked, type | None]:
        a, aw = acc
        b, bw = event
        if aw is type(None) or bw is type(None):
            raise TypeError("fold: numeric reducers cannot combine None with an event value")
        python_extreme = op in ("max", "min")
        if python_extreme:
            if not live and (a.data.numel() != 1 or b.data.numel() != 1):
                raise ValueError("fold: max and min need scalar values. Use numpy.maximum or numpy.minimum for arrays.")
            if a.data.is_complex() or b.data.is_complex():
                raise TypeError("fold: max and min cannot order complex values")
            dtype = a.data.dtype
            left, right = a.data, b.data.to(dtype)
            weak = aw
        else:
            dtype, weak = self._event_dtype(op, a.data.dtype, b.data.dtype, aw, bw)
            left, right = a.data.to(dtype), b.data.to(dtype)
        if op in ("add", "numpy_add"):
            data = (self._indexable_storage(left) + self._indexable_storage(right)).view(dtype)
            return Masked(data, a.known & b.known), weak

        compare = operator.gt if op in ("max", "numpy_maximum") else operator.lt
        x, y = self._ordered_fold_operand(left), self._ordered_fold_operand(right)
        if left.is_complex():
            take = compare(y.real, x.real) | ((y.real == x.real) & compare(y.imag, x.imag))
        else:
            take = compare(y, x)
        if python_extreme:
            # Python keeps the first argument on ties and unordered comparisons.
            take = take & a.known & b.known
            known = self.torch.where(take, b.known, a.known)
        else:
            if dtype != self.torch.float16 and not left.is_complex():
                take = take | (y == x)
            if left.is_floating_point() or left.is_complex():
                take = ~left.isnan() & (take | right.isnan())
            known = a.known & b.known
        return Masked(self._fold_where(take, right, left), known), weak

    def fold_rising(self, op: str, edge: torch.Tensor, initial: Any, slot: tuple | None, *,
                    batched: bool) -> tuple[tuple, Masked]:
        if slot is None:
            start, weak = self.fold_value(initial, edge.device)
            previous = self.repeat_rows(start, len(edge)) if batched else start
        else:
            _, previous, start = slot
            weak = type(initial) if type(initial) in _FOLD_SCALARS else None
            start, _ = self.move_fold_value((start, weak), edge.device)
            previous, _ = self.move_fold_value((previous, None), edge.device)
        # The payload of a rising edge is always True. Select with the edge
        # mask, so False ticks leave the accumulator untouched.
        if batched:
            edge = self._pad_sample_axes(edge, previous.data.ndim)
        event = Masked(self.torch.ones_like(edge), self.torch.ones_like(edge))
        result, _ = self.reduce_event(op, (previous, weak), (event, bool), live=True)
        current = Masked(self._fold_where(edge, result.data, previous.data.to(result.data.dtype)),
                         self.torch.where(edge, result.known, previous.known))
        start = Masked(start.data.to(result.data.dtype), start.known)
        return (current.data, current, start), self.fold_output((current, None))

    def latch_step(self, args: list[Masked], state: torch.Tensor | None, *,
                   shape: tuple[int, ...] | None, batched: bool) -> tuple[torch.Tensor, Masked]:
        active, clear, state = self._gate_inputs(args, state, batched)
        previous = False if state is None else state
        data = active | (previous & ~clear)
        return data, self.gate_output(data, shape)

    def _gate_inputs(self, args: list[Masked], state: torch.Tensor | None,
                     batched: bool) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        active = args[0].data.bool() & args[0].known
        clear = args[1].data.bool() & args[1].known if len(args) == 2 else self.torch.zeros_like(active)
        if state is not None:
            state = state.to(active.device)
        if batched:
            ndim = max(active.ndim, clear.ndim, state.ndim if state is not None else 0)
            active, clear = self._pad_sample_axes(active, ndim), self._pad_sample_axes(clear, ndim)
            if state is not None:
                state = self._pad_sample_axes(state, ndim)
        return active, clear, state

    @staticmethod
    def _pad_sample_axes(data: torch.Tensor, ndim: int) -> torch.Tensor:
        return data.reshape(data.shape[0], *(1,) * (ndim - data.ndim), *data.shape[1:])

    def captured_at(self, value: Masked, slot: tuple | None, *, eligible: bool,
                    skip_missing: bool, batched: bool, missing: bool) -> tuple[tuple | None, Masked]:
        torch = self.torch
        data, known = value
        if batched and data.shape[0] == 0:
            return None, Masked(data, known)
        if not eligible or (skip_missing and missing):
            if slot is None:
                return None, Masked(data, torch.zeros_like(known))
            return slot, self.ingest(slot[1], data.device)
        if slot is not None and slot[2] is None:
            return slot, self.ingest(slot[1], data.device)

        # A no-skip slot captures every row at an eligible tick. After a remap,
        # the device mask identifies the fresh rows until the next eligible tick.
        if slot is None and not skip_missing:
            out = Masked(data.clone(), known.clone())
            return (out.data, out, None), out
        sample_shape = data.shape[1:] if batched else data.shape
        row_shape = data.shape[:1] if batched else ()
        if not skip_missing or 0 in sample_shape:
            present = torch.ones(row_shape, dtype=torch.bool, device=data.device)
        elif batched and sample_shape:
            present = known.flatten(1).any(dim=1)
        else:
            present = known.any() if sample_shape else known
        if slot is None:
            out = Masked(data.clone(), known.clone())
            return (out.data, out, present if skip_missing else None), out

        old_data, old_value, captured = slot
        captured = captured.to(data.device)
        take = present & ~captured
        old_data = old_data.to(data.device)
        if batched and data.ndim < old_data.ndim:
            data = self._pad_sample_axes(data, old_data.ndim)
            known = self._pad_sample_axes(known, old_data.ndim)
        data = data.to(old_data.dtype).expand(old_data.shape)
        known = known.expand(old_data.shape)
        if batched:
            take = self._pad_sample_axes(take, data.ndim)
        selected = torch.where(take, self._indexable_storage(data), self._indexable_storage(old_data))
        if selected.dtype != old_data.dtype:
            selected = selected.view(old_data.dtype)
        out = Masked(selected, torch.where(take, known, old_value.known.to(data.device)))
        return (out.data, out, captured | present if skip_missing else None), out

    def frozen_after(self, value: Masked, slot: tuple | None, *, update: bool) -> tuple[tuple, Masked]:
        data, known = value
        if update:
            out = Masked(data.clone(), known.clone())
        elif slot is None:
            out = Masked(self.torch.zeros_like(data), self.torch.zeros_like(known))
        else:
            previous = slot[1]
            out = Masked(previous.data.to(data.device), previous.known.to(data.device))
        return (out.data, out), out

    def accumulated_when(self, args: list[Masked], now: torch.Tensor, slot: tuple | None, *,
                         shape: tuple[int, ...] | None, batched: bool) -> tuple[tuple, Masked]:
        torch = self.torch
        active, clear, total = self._gate_inputs(args, None if slot is None else slot[0], batched)
        if slot is None:
            total = torch.zeros_like(now)
            dt = total
        else:
            last = slot[2].to(now.device)
            dt = torch.where(torch.isnan(last), 0.0, now - last)
            if batched:
                dt = self._pad_sample_axes(dt, active.ndim)
        total = torch.where(clear, 0.0, total) + torch.where(active, dt, 0.0)
        out = self.gate_output(total, shape)
        last = now.expand(active.shape[:1]) if batched else now
        return (total, out, last), out

    def hold(self, value: Masked, t: float | torch.Tensor, since: torch.Tensor | None,
             duration: float | None, eps: float = 0.0) -> tuple[torch.Tensor, torch.Tensor]:
        torch = self.torch
        now = self.as_tensor(t, value.data.device, torch.float64)
        active = value.data.bool() & value.known
        if since is not None and active.ndim > 0 and active.shape != since.shape:
            since = None  # A different shape has no positional state identity.
        if since is not None:
            since = since.to(device=now.device)
        start = now if since is None else torch.where(torch.isnan(since), now, since)
        since = torch.where(active, start, float("nan"))
        elapsed = torch.where(active, now - since, 0.0)
        result = elapsed if duration is None else active & (elapsed >= duration - eps)
        return result, since

    def hold_step(self, value: Masked, t: float | torch.Tensor, since: torch.Tensor | None, *,
                  duration: float | None, eps: float, shape: tuple[int, ...] | None) -> tuple[torch.Tensor, Masked]:
        data, since = self.hold(value, t, since, duration, eps)
        return since, self.gate_output(data, shape)

    def gate_output(self, data: torch.Tensor, shape: tuple[int, ...] | None) -> Masked:
        if shape and data.shape != shape:
            try:
                data = data.expand(shape)
            except RuntimeError:
                pass  # Keep the live shape when it cannot broadcast, as on NumPy.
        return Masked(data, self.torch.ones_like(data, dtype=self.torch.bool))
