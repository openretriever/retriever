# SPDX-License-Identifier: Apache-2.0
"""Bind a resident array type to the same temporal and stage programs."""

from __future__ import annotations

import re
from dataclasses import dataclass
from threading import Lock
from typing import Any, Callable, Protocol, runtime_checkable

import numpy as np

from ._array import Arrays as ArrayOps
from ._array import is_jax, is_tensor

__all__ = ["ArrayBackend", "ArrayOps", "register_backend", "unregister_backend"]


@runtime_checkable
class ArrayBackend(Protocol):
    """Process-local adapter. Registration never imports optional runtimes."""

    def matches(self, value: object) -> bool:
        """Recognize a resident array by type, without reading its data."""
        ...

    def bind(self, device: object | None) -> ArrayOps:
        """Return operations for this device, or reject unsupported devices."""
        ...

    def to_host(self, value: Any) -> np.ndarray:
        """Export one result at an explicit reporting boundary."""
        ...


@dataclass(frozen=True)
class _Builtin:
    matches: Callable
    bind: Callable
    to_host: Callable


def _numpy(device):
    if device not in (None, "cpu"):
        raise ValueError("NumPy needs a CPU")
    return ArrayOps()


def _torch(device):
    import torch

    return ArrayOps(torch, torch.device(device or "cpu"))


def _jax(device):
    from . import _jax as runtime

    return ArrayOps(runtime.jnp, runtime.device(device))


def _jax_host(x):
    import jax

    return np.asarray(jax.device_get(x))


_BUILTINS = {
    "jax": _Builtin(is_jax, _jax, _jax_host),
    "torch": _Builtin(is_tensor, _torch, lambda x: x.detach().cpu().numpy()),
    "numpy": _Builtin(lambda x: isinstance(x, np.ndarray), _numpy, lambda x: x),
}
_custom: dict[str, ArrayBackend] = {}
_lock = Lock()


def register_backend(name: str, backend: ArrayBackend) -> None:
    """Register a new provider at application startup. Names cannot be replaced."""
    if not isinstance(name, str) or not re.fullmatch("[a-z][a-z0-9_]*", name):
        raise ValueError("backend names use lowercase letters, digits and underscores")
    if name in _BUILTINS or name in {"cpu", "gpu", "cuda", "mps", "tpu"}:
        raise ValueError("reserved backend or device name")
    if isinstance(backend, type) or not all(
        callable(getattr(backend, key, None)) for key in ("matches", "bind", "to_host")
    ):
        raise TypeError(
            "provide an ArrayBackend instance with matches, bind and to_host"
        )
    with _lock:
        if name in _custom:
            raise ValueError(f"backend already registered: {name}")
        _custom[name] = backend


def unregister_backend(name: str) -> None:
    """Release a custom registration after its arrays and results are retired."""
    with _lock:
        if name not in _custom:
            raise ValueError(f"no custom backend named {name!r}")
        del _custom[name]


def provider(name: str) -> ArrayBackend:
    if name in _BUILTINS:
        return _BUILTINS[name]
    try:
        return _custom[name]
    except KeyError:
        raise TypeError(f"unknown array backend {name!r}") from None


def resolve(device, name):
    """Disambiguate backend:device from native torch device strings."""
    if isinstance(device, str):
        prefix, _, suffix = device.partition(":")
        if prefix in _BUILTINS or prefix in _custom:
            if name and name != prefix:
                raise ValueError("backend and device disagree")
            name, device = prefix, suffix or None
    if name is None:
        if device is None:
            name = "numpy"
        else:
            name = "jax" if hasattr(device, "platform") else "torch"
    ops = provider(name).bind(device)
    if not isinstance(ops, ArrayOps):
        raise TypeError("backend.bind must return ArrayOps")
    return name, ops


def identify(x):
    # An extension can recognize a subtype of ndarray. A concrete torch
    # tensor or JAX tracer must never be reinterpreted by an extension.
    for name in ("jax", "torch"):
        if _BUILTINS[name].matches(x):
            return name
    if _custom:
        with _lock:
            providers = tuple(_custom.items())
        matches = [name for name, b in providers if b.matches(x)]
        if len(matches) > 1:
            raise TypeError("more than one backend claims this array type")
        if matches:
            return matches[0]
    # Host scalars, sequences and metadata may be staged by any CPU provider.
    return "numpy"
