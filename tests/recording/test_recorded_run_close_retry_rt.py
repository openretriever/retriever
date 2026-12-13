import pytest

from retriever.flow import Pipeline


def test_pipeline_close_retries_recorded_run_after_filesystem_error(tmp_path):
    pytest.importorskip("pyarrow")
    from retriever.storage import Storage

    parent = tmp_path / "parent"
    parked = tmp_path / "parked"
    path = parent / "retry.recorded-run"
    pipe = Pipeline()
    pipe.step(now=0.0, record=path)

    # Cause a real staging failure even when pytest runs as root.
    parent.rename(parked)
    parent.touch()
    try:
        for _ in range(2):
            with pytest.raises(FileExistsError):
                pipe.close_stepper()
    finally:
        parent.unlink()
        parked.rename(parent)

    pipe.close_stepper()
    payload = (path / "rows.arrow").read_bytes()
    assert Storage.open(path).times.tolist() == [0.0]
    pipe.close_stepper()
    assert (path / "rows.arrow").read_bytes() == payload


def test_failed_mcap_finalizer_cannot_report_success_on_retry(tmp_path, monkeypatch):
    pytest.importorskip("pyarrow")
    from retriever.config import RecordConfig
    from retriever.lib.mcap import MCAPWriter
    from retriever.storage import Storage

    path = tmp_path / "failed.mcap"
    mirror = tmp_path / "saved.recorded-run"
    pipe = Pipeline()
    pipe.step(now=0.0, record=RecordConfig(path=path, mirrors=(mirror,)))
    def fail_finish(writer, *args):
        writer._file.close()
        raise OSError("injected finalizer failure")

    with monkeypatch.context() as patch:
        patch.setattr(MCAPWriter, "__exit__", fail_finish)
        with pytest.raises(OSError, match="finalizer failure"):
            pipe.close_stepper()
    assert Storage.open(mirror).times.tolist() == [0.0]
    with pytest.raises(OSError, match="finalizer failure"):
        pipe.close_stepper()

    replacement = Pipeline()
    replacement.step(now=0.0, record=path)
    try:
        with pytest.raises(OSError, match="finalizer failure"):
            pipe.close_stepper()
        with pytest.raises(ValueError, match="overlaps active destination"):
            Pipeline().record(path, steps=1, dt=0.1)
    finally:
        replacement.close_stepper()


def test_cr06_rrd_cleanup_failure_does_not_report_success(tmp_path, monkeypatch):
    rerun = pytest.importorskip("rerun")

    path = tmp_path / "retry.rrd"
    pipe = Pipeline()
    pipe.step(now=0.0, record=path)
    original = rerun.disconnect
    attempts = 0

    def disconnect():
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise OSError("flush failed")
        original()

    try:
        with monkeypatch.context() as patch:
            patch.setattr(rerun, "disconnect", disconnect)
            for _ in range(2):
                with pytest.raises(OSError, match="flush failed"):
                    pipe.close_stepper()
            pipe.close_stepper()
            pipe.close_stepper()
        assert attempts == 3
    finally:
        pipe.close_stepper()
