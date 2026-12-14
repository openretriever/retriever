"""Import cost and missing-dependency behaviour of retriever.storage.

These tests run in fresh subprocesses, so modules already imported by the
test session do not hide an import.
"""

from __future__ import annotations

import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

SRC = str(Path(__file__).resolve().parents[2] / "src")

# A meta-path finder that makes the named top-level modules unimportable.
BLOCK = textwrap.dedent(
    """
    import sys
    sys.path.insert(0, {src!r})
    BLOCKED = {blocked!r}

    class _Block:
        def find_spec(self, name, path=None, target=None):
            if name.split(".")[0] in BLOCKED:
                raise ImportError(f"No module named {{name!r}} (blocked for this test)")
            return None

    sys.meta_path.insert(0, _Block())
    """
)


def _run(code: str, blocked: tuple = ()) -> subprocess.CompletedProcess:
    script = BLOCK.format(src=SRC, blocked=blocked) + textwrap.dedent(code)
    return subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)


def test_import_retriever_and_storage_imports_neither_numpy_nor_pyarrow():
    out = _run(
        """
        import retriever, retriever.storage
        from retriever.storage import Storage
        print(retriever.__file__)
        print(sorted(m for m in ("numpy", "pyarrow") if m in sys.modules))
        """
    )
    assert out.returncode == 0, out.stderr
    path, loaded = out.stdout.strip().splitlines()
    assert path.startswith(SRC)
    assert loaded == "[]"


def test_without_pyarrow_arrow_files_raise_a_clear_import_error(tmp_path):
    target = tmp_path / "rows.arrow"
    target.write_bytes(b"not read")
    out = _run(
        f"""
        from retriever.storage import Storage
        try:
            Storage.open({str(target)!r})
        except ImportError as exc:
            print("ImportError:", exc)
        """,
        blocked=("pyarrow",),
    )
    assert out.returncode == 0, out.stderr
    assert "ImportError:" in out.stdout
    assert "retriever-core[arrow]" in out.stdout
    assert "pip install" in out.stdout


def test_without_pyarrow_numpy_storage_still_works():
    pytest.importorskip("numpy")
    out = _run(
        """
        import numpy as np
        from retriever.storage import Storage
        s = Storage.from_numpy(np.arange(3.0), {"x": np.array([1.0, 2.0, 3.0])})
        print(s.backend, s.between(1.0, 3.0).column("x").numpy().tolist(), s.behavior("x").at(1.5))
        try:
            s.save("out.arrow")
        except ImportError as exc:
            print("save:", "retriever-core[arrow]" in str(exc))
        """,
        blocked=("pyarrow",),
    )
    assert out.returncode == 0, out.stderr
    lines = out.stdout.strip().splitlines()
    assert lines[0] == "numpy [2.0, 3.0] 2.0"
    assert lines[1] == "save: True"


def test_python_backend_needs_neither_numpy_nor_pyarrow():
    out = _run(
        """
        from retriever.storage import Storage
        s = Storage.from_pylists([0.0, 1.0, 2.0], {"x": [1, None, 3], "name": ["a", "b", "c"]})
        w = s.between(0.5, 2.5)
        print(s.backend, w.times, w.column("x").tolist(), w.select("name").names)
        print(sorted(m for m in ("numpy", "pyarrow") if m in sys.modules))
        """,
        blocked=("numpy", "pyarrow"),
    )
    assert out.returncode == 0, out.stderr
    first, loaded = out.stdout.strip().splitlines()
    assert first == "python (1.0, 2.0) [None, 3] ('time_s', 'name')"
    assert loaded == "[]"


def test_arrow_primitive_types_do_not_require_pandas():
    pytest.importorskip("numpy")
    pytest.importorskip("pyarrow")
    out = _run(
        """
        import numpy as np
        import pyarrow as pa
        from retriever.storage import Storage

        for name in ("int8", "int16", "int32", "int64",
                     "uint8", "uint16", "uint32", "uint64",
                     "float16", "float32", "float64"):
            dtype = np.dtype(name)
            if dtype.kind in "iu":
                limits = np.iinfo(dtype)
                values = [int(limits.min), None, int(limits.max)]
            else:
                values = [dtype.type(-0.5), None, dtype.type(1.5)]
            table = pa.table({
                "time_s": pa.array([0., 1., 2.]),
                "value": pa.array(values, type=getattr(pa, name)()),
            })
            store = Storage.from_arrow(table, backend="arrow")
            assert store.times.tolist() == [0., 1., 2.]
            assert store.schema["value"].dtype == dtype
            assert store.column("value").numpy().dtype == dtype
            assert store.column("value").tolist() == values
        assert "pandas" not in sys.modules
        """,
        blocked=("pandas",),
    )
    assert out.returncode == 0, out.stderr
