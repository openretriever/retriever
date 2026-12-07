from typing import Any, Optional, Union

import numpy as np
import pytest

from retriever.config import RecordConfig
from retriever.lib.mcap import MCAPWriter
from retriever.recording import build_recording_sink, open_recording_reader
from retriever.rt.stepper import StepResult


@pytest.fixture
def mcap_with_none(tmp_path):
    path = tmp_path / "session.mcap"
    with MCAPWriter(path) as writer:
        writer.write_step(
            StepResult(now=0.1, executed=["Source"], inputs={}, outputs={"Source": None}), 0
        )

    return open_recording_reader(path)


@pytest.mark.parametrize(
    "output_type",
    [
        Optional[list[int]], tuple[int, ...] | None, dict[str, int] | None,
        np.ndarray | None, Union[int, str, None], Any,
    ],
    ids=["list", "tuple", "dict", "ndarray", "union", "any"],
)
def test_mcap_replay_keeps_recorded_none(mcap_with_none, output_type):
    [(stamp, value)] = mcap_with_none.read_node_stream("Source", output_type=output_type)
    assert stamp == 0.1
    assert value is None


@pytest.mark.parametrize(
    "output_type, expected",
    [(list[int], []), (tuple[int, ...], ()), (dict[str, int], {}), (np.ndarray, np.array(None))],
    ids=["list", "tuple", "dict", "ndarray"],
)
def test_mcap_replay_preserves_nonoptional_hydration(mcap_with_none, output_type, expected):
    [(stamp, value)] = mcap_with_none.read_node_stream("Source", output_type=output_type)
    assert stamp == 0.1
    assert type(value) is type(expected)
    if isinstance(expected, np.ndarray):
        np.testing.assert_array_equal(value, expected, strict=True)
    else:
        assert value == expected


def test_rrd_replay_keeps_recorded_none(tmp_path):
    pytest.importorskip("rerun")
    path = tmp_path / "session.rrd"
    sink = build_recording_sink(RecordConfig(path=path), app_id="optional-none")
    sink.open()
    try:
        sink.write_step(StepResult(now=0.1, executed=["Source"], inputs={}, outputs={"Source": None}), 0)
    finally:
        sink.close()

    reader = open_recording_reader(path)
    [(stamp, value)] = reader.read_node_stream("Source", output_type=list[int] | None)
    assert stamp == 0.0
    assert value is None
