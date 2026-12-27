# SPDX-License-Identifier: Apache-2.0
"""Device-bound operations for temporal and stage scans."""

from __future__ import annotations

import sys
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from ._gate import gate


def is_tensor(x):
    return hasattr(x, "device") and hasattr(x, "detach")


def is_jax(x):
    # Both concrete arrays and JIT tracers implement jax.Array. Merely
    # importing this module must never initialize either optional runtime.
    jax = sys.modules.get("jax")
    return jax is not None and isinstance(x, getattr(jax, "Array", ()))


def array_kind(x):
    from .backends import identify

    return identify(x)


def to_host(x):
    from .backends import provider

    return provider(array_kind(x)).to_host(x)


def is_zero(a, x):
    """Find each exact zero. JAX also counts a number below the normal ones as zero."""
    if not a.jax or "float" not in str(x.dtype):
        return x == 0
    # Look at the bits without the sign. The compiler turns a plain test for zero bits
    # into x == 0 again, but it cannot do that after a multiplication.
    size = 8 * x.dtype.itemsize
    return (x.view(f"uint{size}") & (2 ** (size - 1) - 1)) * 3 < 2


def _name(xp):
    name = getattr(xp, "__name__", xp)
    if name is not None and not isinstance(name, str):
        raise TypeError("expected a registered backend name or module")
    return "jax" if name == "jax.numpy" else name


@dataclass(frozen=True)
class Arrays:
    """Shared ArrayOps implementation. Override primitives for another namespace."""

    xp: Any = np
    device: Any = None
    _registered: str | None = None

    @property
    def name(self):
        return self._registered or _name(self.xp)

    @classmethod
    def target(cls, device=None, backend=None):
        """Select a provider without changing global device or precision defaults."""
        from .backends import resolve

        name, ops = resolve(device, _name(backend))
        return ops if ops.name == name else replace(ops, _registered=name)

    @classmethod
    def infer(cls, inputs, xp=None, *, backend=None, device=None):
        name = _name(xp)
        if backend is not None:
            if name and _name(backend) != name:
                raise TypeError("xp and backend disagree")
            name = _name(backend)
        devices = set()
        for x in inputs:
            kind = array_kind(x)
            if kind == "numpy":
                continue
            if name and name != kind:
                raise TypeError("xp must match the input backend")
            name = kind
            # A tracer gets its device at execution, never from a host read.
            location = getattr(x, "device", None)
            if location is not None:
                devices.add(location)
        if len(devices) > 1:
            raise ValueError("all arrays must be on the same device")
        return cls._device_for_inputs(name, next(iter(devices), None), device)

    @classmethod
    def _device_for_inputs(cls, name, source, device):
        """Never silently relocate arrays that already have a device."""
        if device is not None:
            target = cls.target(device, name)
            if source is None:
                return target
            if target.device is not None and target.device != source:
                if not (
                    target.torch
                    and target.device.index is None
                    and target.device.type == source.type
                ):
                    raise ValueError("input arrays do not match the requested device")
        return cls.target(source, name)

    @property
    def torch(self):
        return self.name == "torch"

    @property
    def jax(self):
        return self.name == "jax"

    @property
    def accelerator(self):
        if self.jax:
            return self.device is not None and self.device.platform != "cpu"
        return self.torch and self.device.type != "cpu"

    @property
    def boolean(self):
        return self.xp.bool if self.torch else self.xp.bool_

    @property
    def index(self):
        return self.xp.int64

    @property
    def real(self):
        # In 32 bits, time stamps 30 seconds apart can be equal, so a rule could pass.
        if self.jax and not sys.modules["jax"].config.x64_enabled:
            raise ValueError(
                "a batch needs 64-bit floats, turn them on with "
                'jax.config.update("jax_enable_x64", True)'
            )
        if self.torch and self.device.type == "mps":
            raise ValueError(
                "a batch needs 64-bit floats, and an mps device has none, use the CPU"
            )
        return self.xp.float64

    def cast(self, x, dtype):
        if self.torch:
            return x.to(dtype=dtype)
        return x.astype(dtype, copy=False)

    def stage(self, x, dtype=None):
        """The explicit host-to-device boundary for inputs and static tables."""
        if np.ma.is_masked(x):
            raise TypeError("an array with masked values cannot move to a device")
        if not hasattr(x, "dtype"):
            x = gate(x, "an array").values
        if self.torch:
            if isinstance(x, np.ndarray):
                # PyTorch needs an array that is contiguous and can be written.
                x = np.require(x, requirements="CW")
            return self.xp.as_tensor(x, dtype=dtype, device=self.device)
        if self.jax:
            # JAX runs later, so it needs a copy that the caller cannot change.
            return self.xp.array(x, dtype=dtype, device=self.device)
        return self.xp.asarray(x, dtype=dtype)

    def array(self, x, dtype=None):
        if self.accelerator and array_kind(x) == "numpy":
            raise TypeError(
                "prepare clock metadata and supply resident tensors before evaluation"
            )
        if self.jax and is_jax(x):
            return self.cast(x, dtype) if dtype is not None else x
        return self.stage(x, dtype)

    def full(self, shape, value, dtype=None):
        if dtype is None:
            dtype = self.real
        if not (self.torch or self.jax):
            return self.xp.full(shape, value, dtype=dtype)
        return self.xp.full(shape, value, device=self.device, dtype=dtype)

    def ticks(self, n):
        if not (self.torch or self.jax):
            return self.xp.arange(n, dtype=self.index)
        return self.xp.arange(n, device=self.device, dtype=self.index)

    def cat(self, parts, axis=-1):
        if self.torch:
            return self.xp.cat(parts, dim=axis)
        return self.xp.concatenate(parts, axis=axis)

    def stack(self, parts, axis=-1):
        if self.torch:
            return self.xp.stack(parts, dim=axis)
        return self.xp.stack(list(parts), axis=axis)

    def flip(self, x):
        return self.xp.flip(x, (-1,)) if self.torch else x[..., ::-1]

    def extreme(self, a, b, minimum):
        return self.xp.minimum(a, b) if minimum else self.xp.maximum(a, b)

    def vmap(self, fn):
        from jax import vmap

        return vmap(fn)

    def prefix(self, x, minimum):
        if self.torch:
            op = self.xp.cummin if minimum else self.xp.cummax
            if x.dtype == self.xp.bool:
                return op(x.to(self.xp.int32), dim=-1).values.bool()
            return op(x, dim=-1).values
        if self.jax:
            from jax import lax

            return lax.associative_scan(
                self.xp.minimum if minimum else self.xp.maximum, x, axis=-1
            )
        return (self.xp.minimum if minimum else self.xp.maximum).accumulate(x, axis=-1)

    def arg(self, x, minimum=False):
        if self.torch:
            if x.dtype == self.xp.bool:
                x = x.to(self.xp.int32)
            return (self.xp.argmin if minimum else self.xp.argmax)(x, dim=-1)
        return (self.xp.argmin if minimum else self.xp.argmax)(x, axis=-1)

    def fold_time(self, step, state, samples):
        """Reduce a fixed-width record stream without saving state history."""
        n = samples.shape[-2]
        if self.jax:
            from jax import lax

            return lax.scan(
                lambda s, item: (step(s, item), None), state, (self.ticks(n), samples)
            )[0]
        for t in range(n):
            state = step(state, (t, samples[:, t]))
        return state

    def pick(self, rows, index):
        if self.torch:
            return rows.gather(-1, index[..., None])[..., 0]
        return self.xp.take_along_axis(rows, index[..., None], axis=-1)[..., 0]

    def sum(self, mask, axis=-1):
        return self.xp.sum(mask, axis=axis, dtype=self.index)

    def where(self, cond, yes, no):
        return self.xp.where(cond, yes, no)

    def codes(self, yes, no):
        return self.cast(self.where(yes, 1, self.where(no, 0, -1)), self.xp.int8)

    def clip(self, x, lo, hi):
        return self.xp.clip(x, lo, hi)

    def search(self, times, values, right=False):
        if self.torch:
            return self.xp.searchsorted(times, values, right=right)
        return self.xp.searchsorted(times, values, side="right" if right else "left")
