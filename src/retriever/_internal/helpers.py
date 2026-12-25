"""
Retriever utility functions.
"""

from __future__ import annotations

import logging
from dataclasses import asdict, is_dataclass
from importlib import metadata
from typing import Any, Dict, Iterable, TypeVar

logger = logging.getLogger(__name__)

T = TypeVar('T')

# ============================================================
# Plugin Loading
# ============================================================

_PLUGINS_LOADED = False
_DISCOVERY_FAILURE_WARNED = False


def _iter_entry_points(group: str) -> Iterable[Any]:
    """Iterate entry points for a given group across Python versions."""
    eps = metadata.entry_points()
    # Python 3.10+: EntryPoints has `.select`
    if hasattr(eps, "select"):
        return eps.select(group=group)  # type: ignore[attr-defined]
    # Older: dict-like
    return eps.get(group, [])  # type: ignore[return-value]


def load_plugins(*, force: bool = False, group: str = "retriever.plugins") -> int:
    """
    Load plugins registered under the given entry point group.

    Convention:
      - Plugins are exposed via Python entry points under the group `retriever.plugins`
      - Each entry point must resolve to a callable with signature `() -> None`
        that performs registration (e.g., calls `register_pipeline(...)`).

    Loading is best-effort: a plugin that fails to load or register, or a
    failure to list the entry points, logs a warning and is skipped. A failed
    listing warns once until a listing succeeds or ``force=True`` is passed,
    and the next call tries again.

    Returns:
        Number of successfully invoked plugin callables.
    """
    global _PLUGINS_LOADED, _DISCOVERY_FAILURE_WARNED
    if _PLUGINS_LOADED and not force:
        return 0

    try:
        entry_points = list(_iter_entry_points(group))
    except Exception:
        # A failed listing, even a forced refresh after an earlier success,
        # leaves the registries unrefreshed, so the next call lists again.
        _PLUGINS_LOADED = False
        if force or not _DISCOVERY_FAILURE_WARNED:
            logger.warning(
                "Failed to list retriever plugins; continuing with the local registries only.",
                exc_info=True,
            )
            _DISCOVERY_FAILURE_WARNED = True
        return 0
    _DISCOVERY_FAILURE_WARNED = False

    invoked = 0
    for ep in entry_points:
        try:
            plugin = ep.load()
        except Exception as e:
            logger.warning("Failed to load plugin entry point '%s': %s", getattr(ep, "name", ep), e)
            continue

        if not callable(plugin):
            logger.warning(
                "Plugin entry point '%s' resolved to non-callable: %r",
                getattr(ep, "name", ep),
                plugin,
            )
            continue

        try:
            plugin()
            invoked += 1
        except Exception as e:
            logger.warning("Plugin '%s' raised during registration: %s", getattr(ep, "name", ep), e)

    _PLUGINS_LOADED = True
    return invoked


# ============================================================
# Type Utilities
# ============================================================


def type_to_str(typ: type) -> str:
    """
    Convert Python type to string representation.

    Args:
        typ: Python type object

    Returns:
        String representation of type
    """
    if hasattr(typ, '__module__') and hasattr(typ, '__name__'):
        if typ.__module__ == 'builtins':
            return typ.__name__
        return f"{typ.__module__}.{typ.__name__}"
    return str(typ)


def as_tagged(obj: T) -> Dict[str, Any]:
    """
    Convert dataclass to tagged dict format: {ClassName: {fields}}.

    Used for polymorphic serialization with type discrimination.

    Args:
        obj: Dataclass instance

    Returns:
        Dict in format {ClassName: fields_dict}
    """
    if not is_dataclass(obj):
        return obj
    class_name = obj.__class__.__name__
    fields = asdict(obj)
    return {class_name: fields}
