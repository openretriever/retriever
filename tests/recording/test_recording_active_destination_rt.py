import pytest

from retriever.flow import Pipeline


def test_active_mcap_destination_cannot_be_reopened(tmp_path):
    path = tmp_path / "active.mcap"
    pipe = Pipeline()
    try:
        pipe.step(now=0.0, record=path)
        with pytest.raises((ValueError, FileExistsError)):
            pipe.record(path, steps=1, dt=0.1)
    finally:
        pipe.close_stepper()


def test_other_pipeline_rejects_active_destination_and_allows_reuse(tmp_path):
    path, other = tmp_path / "active.mcap", tmp_path / "other.mcap"
    first, second = Pipeline(), Pipeline()
    try:
        first.step(now=0.0, record=path)
        with pytest.raises(ValueError, match="overlaps active destination"):
            second.record(path, steps=1, dt=0.1)
        second.record(other, steps=1, dt=0.1)
        assert other.stat().st_size
    finally:
        first.close_stepper()
        second.close_stepper()

    second.record(path, steps=1, dt=0.1)
    assert path.stat().st_size


def test_destination_is_reusable_after_failed_open(tmp_path, monkeypatch):
    from retriever.recording import McapRecordingSink

    def fail_open(self):
        raise OSError("injected open failure")

    path = tmp_path / "failed.mcap"
    first, second = Pipeline(), Pipeline()
    with monkeypatch.context() as patch:
        patch.setattr(McapRecordingSink, "open", fail_open)
        with pytest.raises(OSError, match="open failure"):
            first.step(now=0.0, record=path)
    try:
        second.record(path, steps=1, dt=0.1)
        assert path.stat().st_size
    finally:
        first.close_stepper()
        second.close_stepper()
