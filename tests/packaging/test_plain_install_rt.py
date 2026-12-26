# SPDX-License-Identifier: Apache-2.0
"""A plain install has no third-party package except ``packaging``.

These tests run in fresh subprocesses. An import hook there blocks every other
third-party package, so the packages of the test environment do not hide a
missing dependency.
"""

from __future__ import annotations

import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from retriever.cli import STARTER_MAIN

SRC = str(Path(__file__).resolve().parents[2] / "src")

PLAIN_INSTALL = """
import sys

ALLOWED = {*sys.stdlib_module_names, "retriever", "packaging"}

class _Block:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] not in ALLOWED:
            raise ModuleNotFoundError(f"No module named {name!r}", name=name)
        return None

sys.meta_path.insert(0, _Block())
"""

PIPELINE = """
from dataclasses import dataclass
from retriever import Flow, Latest, Pipeline, Rate, io

@io
@dataclass
class Number:
    value: int

class Source(Flow[None, Number]):
    def reset(self):
        self.count = 0
    def step(self, _=None):
        self.count = getattr(self, "count", 0) + 1
        return Number(self.count)

class Double(Flow[Number, Number]):
    def step(self, inp):
        return Number(inp.value * 2)

def pipeline(sync=Latest()):
    pipe = Pipeline("plain")
    with pipe:
        source, double = Source() @ Rate(hz=10), Double() @ Rate(hz=10)
        source.then(double, sync=sync)
    return pipe, source, double

def outputs(result):
    return sorted(value.value for value in result.outputs.values())
"""


@pytest.fixture(autouse=True)
def _work_in_tmp_path(tmp_path, monkeypatch):
    # A run writes its logs folder into the current directory.
    monkeypatch.chdir(tmp_path)


def _run(code: str, *args: object, setup: str = PLAIN_INSTALL) -> list[str]:
    script = f"import sys\nsys.path.insert(0, {SRC!r})\n{setup}\n{textwrap.dedent(code)}"
    out = subprocess.run(
        [sys.executable, "-c", script, *map(str, args)], capture_output=True, text=True, timeout=60
    )
    assert out.returncode == 0, out.stderr
    return out.stdout.splitlines()


@pytest.mark.parametrize("module", ["numpy", "torch", "jax", "pyarrow", "yaml", "mcap", "rerun"])
def test_the_hook_blocks_optional_packages(module):
    code = f"""
    try:
        import {module}
    except ModuleNotFoundError as exc:
        print(exc.name)
    """
    assert _run(code) == [module]


def test_starter_app_runs(tmp_path):
    main = tmp_path / "main.py"
    main.write_text(STARTER_MAIN, encoding="utf-8")
    lines = _run("import runpy; runpy.run_path(sys.argv[1], run_name='__main__')", main)
    assert lines[:3] == ["doubled=2", "doubled=4", "doubled=6"]


@pytest.mark.parametrize(
    "call, expected",
    [
        ("[outputs(pipe.step(dt=0.1)) for _ in range(2)]", "[[1, 2], [2, 4]]"),
        ("[outputs(r) for r in pipe.run_logical(0.2)]", "[[1, 2], [2, 4]]"),
    ],
    ids=["step", "run_logical"],
)
def test_pipeline_steps(call, expected):
    assert _run(PIPELINE + f"pipe, source, double = pipeline()\nprint({call})")[-1] == expected


@pytest.mark.parametrize("backend", ["in-process", "multiprocessing"])
def test_pipeline_runs_on_a_backend(backend, tmp_path):
    code = """
    class Double(Flow[Number, Number]):
        def step(self, inp):
            if inp.value is None:  # The source can start later in its own process.
                return None
            with open("seen.txt", "a") as seen:
                print(inp.value, file=seen)
            return Number(inp.value * 2)
    pipeline()[0].run(backend=sys.argv[1], duration=0.5)
    """
    _run(PIPELINE + textwrap.dedent(code), backend)
    seen = [int(line) for line in (tmp_path / "seen.txt").read_text().split()]
    assert seen and seen == sorted(seen)


@pytest.mark.parametrize(
    "sync", ["Latest()", "Hold()", "Prev()", "Window(duration=5.0, buffer_size=2)", "Events(buffer_size=2)"]
)
def test_sync_policies_read_the_same_values_without_numpy(sync):
    code = f"""
    from retriever import Events, Hold, Prev, Window
    class Double(Flow[Number, Number]):
        def step(self, inp):
            print(inp.value)
            return Number(0)
    pipe, source, double = pipeline({sync})
    for i in range(3):
        pipe.step(now=1.0 + i)
    """
    code = PIPELINE + textwrap.dedent(code)
    lines = _run(code)
    assert lines and lines == _run(code, setup="")


def test_plain_python_recording_replays(tmp_path):
    code = """
    path = sys.argv[1]
    pipe, source, double = pipeline()
    pipe.step(now=0.0)
    print([(round(t, 3), v.value) for t, v in pipe.record(source, path, steps=3, dt=0.1)])
    pipe, source, double = pipeline()
    pipe.replay(source, path=path)
    print([outputs(pipe.step(dt=0.1)) for _ in range(3)])
    """
    assert _run(PIPELINE + textwrap.dedent(code), tmp_path / "source.pkl.gz") == [
        "[(0.1, 2), (0.2, 3), (0.3, 4)]",
        "[[2, 4], [3, 6], [4, 8]]",
    ]


def test_recording_module_handles_plain_values():
    code = """
    from dataclasses import dataclass
    from retriever import recording as r
    for name in r.__all__:
        getattr(r, name)
    @dataclass
    class Row:
        values: list[int]
        name: str | None
    value = {"a": [1, 2.5, None], "b": (True, b"x"), "c": Row([1], "n")}
    saved = r._encode_recorded_value(value, lossless=True)
    print(r._restore_recorded_value(saved, lossless=True))
    print(r._hydrate_recorded_value({"values": [1, 2], "name": None}, Row))
    print(r._recorded_run_value(3))
    try:
        r._restore_recorded_value({"__numpy__": True, "data": [1]})
    except ModuleNotFoundError as exc:
        print(exc.name)
    """
    assert _run(code) == [
        "{'a': [1, 2.5, None], 'b': (True, b'x'), 'c': {'values': [1], 'name': 'n'}}",
        "Row(values=[1, 2], name=None)",
        "3",
        "numpy",
    ]


def test_stepping_does_not_load_numpy_when_it_is_installed():
    pytest.importorskip("numpy")
    code = PIPELINE + "pipeline()[0].step(dt=0.1)\nprint('numpy' in sys.modules)"
    assert _run(code, setup="") == ["False"]


def test_numpy_values_still_step_record_and_replay(tmp_path):
    pytest.importorskip("numpy")
    # The recording module loads before NumPy, so its type checks must still find NumPy arrays.
    code = """
    from retriever import recording as r
    assert "numpy" not in sys.modules
    from dataclasses import dataclass
    from retriever import Flow, Latest, Pipeline, Rate, io
    from retriever.rt.step import Masked
    import numpy as np

    @io
    @dataclass
    class Array:
        value: np.ndarray

    class Source(Flow[None, Array]):
        def step(self, _=None):
            return Array(np.arange(3, dtype=np.int16))

    class Half(Flow[Array, Array]):
        def step(self, inp):
            return Array(inp.value / np.float32(2))

    def pipeline():
        pipe = Pipeline("arrays")
        with pipe:
            source, half = Source() @ Rate(hz=10), Half() @ Rate(hz=10)
            source.then(half, sync=Latest())
        return pipe, source, half

    def show(array):
        print(type(array).__name__, array.dtype, array.tolist())

    pipe, source, half = pipeline()
    pipe.record(source, sys.argv[1], steps=1, dt=0.1)
    pipe, source, half = pipeline()
    node = pipe.get_node_id(half)
    pipe.replay(source, path=sys.argv[1])
    show(pipe.step(dt=0.1).outputs[node].value)
    saved = r._encode_recorded_value([np.zeros((0, 2), dtype=">f4")])
    show(r._restore_recorded_value(saved)[0])
    show(r._hydrate_recorded_value([1, 2], np.ndarray))
    show(r._recorded_run_value(Masked([1, 2], [True, False])))
    """
    assert _run(code, tmp_path / "source.pkl.gz", setup="") == [
        "ndarray float32 [0.0, 0.5, 1.0]",
        "ndarray >f4 []",
        "ndarray int64 [1, 2]",
        "MaskedArray int64 [1, None]",
    ]
