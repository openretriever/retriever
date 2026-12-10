"""Device kernels for the tensor subset of step programs."""

from __future__ import annotations

import operator
from numbers import Integral
from typing import TYPE_CHECKING, Any

from retriever._internal.optional import np_module
from retriever.rt._step.program import Masked

if TYPE_CHECKING:
    import torch


_COMPARE = {"lt": operator.lt, "le": operator.le, "eq": operator.eq,
            "ne": operator.ne, "ge": operator.ge, "gt": operator.gt}
POINTWISE = frozenset(_COMPARE) | {"on", "and", "or", "not", "is_set", "is_missing", "all", "any"}
FOLDS = frozenset({"held_time", "held_for", "latch", "captured_at", "accumulated_when"})
TEMPORAL = FOLDS | {"frozen_after"}

class TorchBackend:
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

    def _import(self, value: Any) -> Any:
        # Import a foreign producer once, then use the Tensor's own device.
        if (not isinstance(value, (self.torch.Tensor, np_module().ndarray))
                and hasattr(value, "__dlpack__")):
            return self.torch.from_dlpack(value)
        return value

    def prepare(self, columns: dict[str, Any], previous: torch.device | None) -> tuple[dict[str, Any], torch.device]:
        def convert(v: Any) -> Any:
            if isinstance(v, Masked):
                return Masked(self._import(v.data), self._import(v.known))
            return self._import(v)

        values = {name: convert(v) for name, v in columns.items()}
        if self.device is not None:
            device = self.device
            if device.type == "cuda" and device.index is None:
                device = self.torch.device("cuda", self.torch.cuda.current_device())
            return values, device
        devices = {x.device for v in values.values()
                   for x in (v if isinstance(v, Masked) else (v,)) if isinstance(x, self.torch.Tensor)}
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

    def normalize_row_ids(self, row_ids: Any) -> tuple[int | str, ...]:
        if isinstance(row_ids, (self.torch.Tensor, np_module().ndarray)):
            if row_ids.ndim != 1:
                raise ValueError("step_batch: row IDs must be one-dimensional")
            row_ids = row_ids.tolist()
        if isinstance(row_ids, (str, bytes)):
            raise TypeError("step_batch: row IDs must be a sequence of integer or string values")
        ids: list[int | str] = []
        for row in row_ids:
            if isinstance(row, str):
                ids.append(str(row))
            elif isinstance(row, Integral) and not isinstance(row, bool):
                ids.append(int(row))
            else:
                raise TypeError("step_batch: each row ID must be an integer or string")
        return tuple(ids)

    @staticmethod
    def _align_rows(a: Masked, b: Masked) -> tuple[Masked, Masked]:
        # Broadcast sample axes independently of the leading row axis.
        if a.data.ndim < b.data.ndim:
            shape = (a.data.shape[0], *(1,) * (b.data.ndim - a.data.ndim), *a.data.shape[1:])
            a = Masked(a.data.reshape(shape), a.known.reshape(shape))
        elif b.data.ndim < a.data.ndim:
            b, a = TorchBackend._align_rows(b, a)
        return a, b

    def pointwise(self, op: str, args: list[Masked], axis: Any, *, batched: bool = False) -> Masked:
        torch = self.torch
        a = args[0]
        if len(args) == 2:
            b = args[1]
            sample_scalars = (a.data.ndim == 1, b.data.ndim == 1)
            if batched:
                a, b = self._align_rows(a, b)
        if op == "on":
            return a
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

    def reorder_slot(self, op: str, slot: tuple, indices: list[int]) -> tuple:
        data, output = slot[:2]
        take = self.torch.tensor(indices, dtype=self.torch.long, device="cpu").to(
            data.device, non_blocking=data.is_cuda)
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
