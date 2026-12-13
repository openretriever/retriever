import os
import runpy
from pathlib import Path


def test_recording_module_collects_without_geteuid(monkeypatch):
    path = Path(__file__).with_name("test_recording_mcap_replay_rt.py")
    # Simulate the Windows os API while keeping native filesystem behavior.
    with monkeypatch.context() as platform:
        platform.delattr(os, "geteuid", raising=False)
        runpy.run_path(str(path))
