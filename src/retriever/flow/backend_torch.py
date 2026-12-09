"""Device kernels for the tensor subset of step programs."""

from __future__ import annotations

import operator
from numbers import Integral
from typing import TYPE_CHECKING, Any

from retriever._internal.optional import np_module
from retriever.flow.step_program import Masked

if TYPE_CHECKING:
    import torch


_COMPARE = {"lt": operator.lt, "le": operator.le, "eq": operator.eq,
            "ne": operator.ne, "ge": operator.ge, "gt": operator.gt}
POINTWISE = frozenset(_COMPARE) | {"on", "and", "or", "not", "is_set", "is_missing", "all", "any"}
FOLDS = frozenset({"held_time", "held_for"})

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
            return values, self.device
        devices = {x.device for v in values.values()
                   for x in (v if isinstance(v, Masked) else (v,)) if isinstance(x, self.torch.Tensor)}
        if len(devices) > 1:
            raise ValueError('step_program: Torch inputs span several devices; pass device= explicitly')
        return values, next(iter(devices), previous or self.torch.device("cpu"))

    def as_tensor(self, value: Any, device: torch.device | None = None,
                  dtype: torch.dtype | None = None) -> torch.Tensor:
        value = self._import(value)
        np = np_module()
        if isinstance(value, (np.ndarray, list, tuple, float, complex)):
            # Match Python/NumPy inference (not torch's process-wide default float dtype).
            value = np.asarray(value)
            if not value.flags.writeable or any(s < 0 for s in value.strides):
                value = value.copy()
        return self.torch.as_tensor(value, dtype=dtype, device=device if device is not None else self.device)

    def ingest(self, value: Any, device: torch.device | None = None) -> Masked:
        torch = self.torch
        if value is None:
            dev = device if device is not None else self.device
            return Masked(torch.zeros((), device=dev, dtype=torch.float64),
                          torch.zeros((), device=dev, dtype=torch.bool))
        np = np_module()
        if isinstance(value, np.ma.MaskedArray):
            value = Masked(np.ma.getdata(value), ~np.ma.getmaskarray(value))
        data = self.as_tensor(value.data if isinstance(value, Masked) else value, device)
        known = (torch.broadcast_to(self.as_tensor(value.known, data.device, torch.bool), data.shape)
                 if isinstance(value, Masked) else torch.ones_like(data, dtype=torch.bool))
        if data.is_floating_point() or data.is_complex():
            known = known & ~torch.isnan(data)
        return Masked(data, known)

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

    def reorder_hold(self, since: torch.Tensor, indices: list[int]) -> torch.Tensor:
        # The last row is the initial state. Route new IDs there, including after an empty batch.
        torch = self.torch
        initial = since.new_full((1, *since.shape[1:]), float("nan"))
        take = torch.tensor(indices, dtype=torch.long, device=since.device)
        return torch.cat((since, initial)).index_select(0, take)

    def all(self, k: torch.Tensor) -> torch.Tensor:
        return k.all()

    def any(self, k: torch.Tensor) -> torch.Tensor:
        return k.any()

    def sum(self, d: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        torch = self.torch
        masked = torch.where(k, d, torch.zeros_like(d))
        return masked.sum()

    def norm(self, d: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        torch = self.torch
        masked = torch.where(k, d, torch.zeros_like(d))
        return torch.linalg.norm(masked, dim=-1)

    def between(self, x: torch.Tensor, low: float, high: float) -> torch.Tensor:
        return (x >= low) & (x <= high)

    def latch(self, condition: torch.Tensor, reset: torch.Tensor,
              state: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        new_state = (condition if state is None else condition | state) & ~reset
        return new_state, new_state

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

    def hold_step(self, value: Masked, t: float, since: torch.Tensor | None, *,
                  duration: float | None, eps: float, shape: tuple[int, ...] | None) -> tuple[torch.Tensor, Masked]:
        data, since = self.hold(value, t, since, duration, eps)
        if shape and data.shape != shape:
            try:
                data = data.expand(shape)
            except RuntimeError:
                pass  # Keep the live shape when it cannot broadcast, as on NumPy.
        return since, Masked(data, self.torch.ones_like(data, dtype=self.torch.bool))

    def held_for(self, condition: Any, t: float | torch.Tensor, duration_s: float, eps: float = 0.0,
                 state: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        previous = state.device if state is not None else t.device if isinstance(t, self.torch.Tensor) else None
        values, device = self.prepare({"condition": condition}, previous)
        return self.hold(self.ingest(values["condition"], device), t, state, duration_s, eps)
