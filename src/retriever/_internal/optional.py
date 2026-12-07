"""On-demand imports for optional array backends."""

from typing import Any


def np_module() -> Any:
    """Import numpy on first use with a clear error when it is absent."""
    try:
        import numpy
    except ImportError as exc:  # pragma: no cover - numpy is present in CI
        raise ImportError(
            "Stream operators, reductions and memory methods need numpy. "
            "Install it with `pip install numpy`."
        ) from exc
    return numpy


ARROW_INSTALL_HINT = (
    "pyarrow is needed for Arrow storage (the retriever-core[arrow] extra). "
    "Install it with `pip install 'retriever-core[arrow]'`."
)


def arrow_module() -> Any:
    """Import pyarrow and ``pyarrow.ipc`` on first use with a clear error when absent.

    Like :func:`np_module`, this keeps ``import retriever`` free of pyarrow:
    the import happens only when Arrow storage is used.
    """
    try:
        import pyarrow
        import pyarrow.ipc  # noqa: F401  (registers the ipc submodule)
    except ImportError as exc:
        raise ImportError(ARROW_INSTALL_HINT) from exc
    return pyarrow


def np_or_none() -> Any:
    try:
        import numpy
    except ImportError:  # pragma: no cover - numpy is present in CI
        return None
    return numpy
