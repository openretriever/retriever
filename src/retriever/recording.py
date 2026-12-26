"""Format-agnostic recording helpers for Retriever.

This module defines a small recording abstraction above `Pipeline.step()`
results and below concrete containers like MCAP and Rerun `.rrd`.

The intent is:
- keep `retriever.types.data` as the canonical typed/event model
- keep runtime `StepResult` / tuple-buffer semantics unchanged
- make persisted recording targets pluggable

`.mcap` remains the mirror/interchange format. `.rrd` is the native Rerun
artifact, and Retriever session recordings in either format can be replayed.
"""

from __future__ import annotations

import base64
import errno
import gzip
import io
import json
import math
import os
import pickle
import stat
import zlib
from collections.abc import Callable, Mapping
from contextlib import ExitStack
from dataclasses import dataclass, field, fields, is_dataclass
from importlib import import_module
from pathlib import Path
from threading import Lock as _Lock
from types import ModuleType
try:
    from types import UnionType
except ImportError:  # pragma: no cover - Python < 3.10
    UnionType = None
from typing import Any, Iterator, Literal, Optional, Protocol, Sequence, Type, Union, get_args, get_origin

from retriever._internal.optional import np_or_none
from retriever.types.schema import ClockDomain, SchemaRef, StreamId
from retriever.registry.types import resolve_schema_ref
from retriever.config import (
    RecordConfig,
    _detect_session_recording_format,
    _reject_recorded_run_suffix,
    _validate_recorded_run_target,
)

RecordingFormat = Literal["mcap", "rrd", "recorded-run"]
_RRD_REPLAY_CODEC = "retriever.json-zlib-v1"
_RRD_REPLAY_ROOT = "retriever_recording"


def detect_recording_format(path: str | Path) -> Optional[RecordingFormat]:
    """Infer the format for a recording target from its path."""
    return _detect_session_recording_format(Path(path))


@dataclass(frozen=True)
class RecordingArtifactSpec:
    """Concrete recording artifact target."""

    path: Path
    format: RecordingFormat


@dataclass(frozen=True)
class RecordingStreamSpec:
    """Narrow schema hook for recorded runtime streams.

    This is intentionally lightweight for the first slice. We keep stable stream
    ids and schema refs here so a future `RecordingSession` can use the same
    primitives without reinterpreting container-specific metadata.
    """

    stream_id: StreamId
    node_id: str
    io_kind: Literal["input", "output"] = "output"
    clock_domain: ClockDomain = ClockDomain("retriever_time")
    schema: SchemaRef = SchemaRef(name="Unknown", version="v1", encoding="python")


def schema_ref_for_value(value: Any) -> SchemaRef:
    """Infer a stable schema identity hook for a runtime value."""
    registered = resolve_schema_ref(value)
    if registered is not None:
        return registered
    type_name = getattr(type(value), "__name__", "Unknown") or "Unknown"
    return SchemaRef(name=type_name, version="v1", encoding="python")


def infer_output_stream_specs(step_result: Any) -> tuple[RecordingStreamSpec, ...]:
    """Derive stable output stream descriptors from a step result."""
    outputs = getattr(step_result, "outputs", None) or {}
    specs: list[RecordingStreamSpec] = []
    for node_id, value in outputs.items():
        if value is None:
            continue
        specs.append(
            RecordingStreamSpec(
                stream_id=StreamId(f"{node_id}/output"),
                node_id=node_id,
                io_kind="output",
                clock_domain=ClockDomain("retriever_time"),
                schema=schema_ref_for_value(value),
            )
        )
    return tuple(specs)


class RecordingSink(Protocol):
    """Protocol for persisted recording targets."""

    def open(self) -> None:
        ...

    def write_step(self, result: Any, step_idx: int) -> None:
        ...

    def close(self) -> None:
        ...


class RecordingReader(Protocol):
    """Protocol for persisted recording readers."""

    def list_node_ids(self) -> list[str]:
        ...

    def read_node_stream(
        self,
        node_id: str,
        *,
        output_type: Optional[Type[Any]] = None,
    ) -> list[tuple[float, Any]]:
        ...

    def get_stream_spec(self, node_id: str) -> Optional["RecordingStreamSpec"]:
        ...


@dataclass
class _RecordedRunRows:
    """Prepare and validate one row for all recorded-run destinations."""

    held: dict[str, Any] = field(default_factory=dict)
    epoch: int | None = None
    time_offset: float = 0.
    row_time: float | None = None
    sample_time: float | None = None
    sample_sim_flows: set[str] = field(default_factory=set)
    _dot_cache: dict[str, str] = field(default_factory=dict)
    _fired_cache: dict[str, str] = field(default_factory=dict)

    def _dot_key(self, name: str) -> str:
        key = self._dot_cache.get(name)
        if key is None:
            key = name.replace("/", ".")
            self._dot_cache[name] = key
        return key

    def _input_key(self, name: str) -> str:
        dot = self._dot_key(name)
        return dot if "." in dot else f"input.{dot}"

    def prepare_step(self, result: Any, step_idx: int) -> tuple[dict[str, Any], _RecordedRunRows]:
        from retriever.flow.step_flow import StepInput, StepOutput
        from retriever.rt.step import IOView

        executed = set(result.executed)
        flows = getattr(result, "_flow_ids", ()) or tuple(result.executed)
        fired_cache = self._fired_cache
        row: dict[str, Any] = {"run.tick": step_idx}
        for name in flows:
            fkey = fired_cache.get(name)
            if fkey is None:
                fkey = f"{name}.fired"
                fired_cache[name] = fkey
            row[fkey] = name in executed

        def put(path: str, value: Any) -> None:
            if path in row:
                raise ValueError(f"recorded-run: duplicate column {path!r} at tick {step_idx}")
            row[path] = value

        sample_time = None
        epoch = self.epoch
        sim_flows: set[str] = set()
        samples = {name: output for name, output in result.outputs.items()
                   if name in executed and isinstance(output, StepInput)}
        # A controller may sample an injected row even when a simulator runs.
        injected = ((node, result.inputs[node]) for node in getattr(result, "_injected_nodes", ()))
        inputs = ((node, getattr(value, "StepInput", None) if isinstance(value, IOView) else value)
                  for node, value in injected)
        sampled_columns = {(sample.t, id(sample.columns)) for sample in samples.values()}
        additional = []
        for node, sample in inputs:
            if isinstance(sample, StepInput) and sample.columns is not None:
                key = (sample.t, id(sample.columns))
                if key not in sampled_columns:
                    sampled_columns.add(key)
                    additional.append((node, sample))
        for flow, sample in (*samples.items(), *additional):
            if sample_time is not None and sample_time != sample.t:
                raise ValueError(f"recorded-run: sample clocks disagree at tick {step_idx}")
            sample_time = sample.t
            sample_epoch = getattr(sample, "_sim_epoch", None)
            if sample_epoch is not None:
                if epoch is not None and sample_epoch != epoch:
                    raise ValueError(f"recorded-run: simulator epoch changed at tick {step_idx}")
                epoch = sample_epoch
                sim_flows.add(flow)
            for name, value in (sample.columns or {}).items():
                put(self._input_key(name), _recorded_run_value(value))
            sim_writes = getattr(sample, "_sim_writes", ())
            if sim_writes:
                for name, value in dict(sim_writes).items():
                    put(f"effect.{self._dot_key(name)}", _recorded_run_value(value))

        held = self.held.copy()
        for flow, output in result.outputs.items():
            if isinstance(output, StepOutput):
                values = output.values
                if isinstance(values, Mapping):
                    named = values.items()
                elif isinstance(values, list):
                    named = enumerate(values)
                else:
                    named = (("value", values),)
                for name, value in named:
                    held[f"{flow}.{self._dot_key(str(name))}"] = _recorded_run_value(value)

        try:
            row_time = float(result.now + self.time_offset if sample_time is None else sample_time)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("RowRecorder: expected a finite row time") from exc
        if not math.isfinite(row_time):
            raise ValueError("RowRecorder: expected finite, nondecreasing row times")
        offset = self.time_offset if sample_time is None else row_time - result.now
        if self.row_time is not None and row_time <= self.row_time:
            flows = ", ".join(samples)
            if sample_time is not None and row_time < self.row_time:
                self._raise_sample_clock_error(row_time, self.row_time, flows, sim_flows, epoch, step_idx)
            sample_note = f" (sample from {flows})" if samples else ""
            raise ValueError(
                f"recorded-run: row at tick {step_idx} has t={row_time} which does not advance past "
                f"t={self.row_time}; replay by time needs strictly increasing rows{sample_note}"
            )
        put("time_s", row_time)
        if epoch is not None:
            put("run.epoch", epoch)
        for path, value in held.items():
            put(path, value)
        return row, _RecordedRunRows(
            held=held,
            epoch=epoch,
            time_offset=offset,
            row_time=row_time,
            sample_time=self.sample_time if sample_time is None else row_time,
            sample_sim_flows=self.sample_sim_flows if sample_time is None else sim_flows,
            _dot_cache=self._dot_cache,
            _fired_cache=self._fired_cache,
        )

    def _raise_sample_clock_error(
        self, time: float, previous_row_time: float, flows: str, sim_flows: set[str], epoch: int | None, tick: int
    ) -> None:
        if self.sample_time is not None and time < self.sample_time:
            if sim_flows & self.sample_sim_flows:
                raise ValueError(
                    f"recorded-run: simulator time went backward within epoch {epoch} at tick {tick} "
                    f"(t={time} after t={self.sample_time}); a reset must start a new epoch"
                )
        elif self.sample_time is not None:
            raise ValueError(
                f"recorded-run: {flows} sample clock fell behind the scheduler clock at tick {tick} "
                f"(t={time} after t={previous_row_time})"
            )
        raise ValueError(
            f"recorded-run: input samples from {flows} (t={time}) are behind the recording's time axis "
            f"(t={previous_row_time}); one recorded run holds one sample clock"
        )


class _RecordedRunSink:
    """Persist prepared step rows with the Arrow recorder."""

    def __init__(self, path: Path):
        self.path = path
        self._writer = None

    def open(self) -> None:
        from retriever.storage import RowRecorder, arrow_module

        if self._writer is None:
            writer = RowRecorder(self.path)
            arrow_module()
            self._writer = writer

    def write_step(self, result: Any, step_idx: int) -> None:
        if self._writer is None:
            raise RuntimeError("recorded-run sink must be open")
        self._writer.append(result)

    def close(self) -> None:
        if self._writer is not None:
            self._writer.close()
            self._writer = None

    def _discard(self) -> None:
        # The row writer buffers in memory and publishes its rows on close.
        self._writer = None


def _recorded_run_value(value: Any) -> Any:
    from retriever.rt.step import Masked

    if isinstance(value, Masked):
        data, known = value
        if hasattr(data, "detach"):
            data = data.detach().cpu().tolist()
        if hasattr(known, "detach"):
            known = known.detach().cpu().tolist()
        import numpy as np

        data = np.asarray(data)
        mask = ~np.broadcast_to(np.asarray(known, dtype=bool), data.shape)
        return np.ma.array(data, mask=mask)
    return value


def _resolve_recording_target(path: Path, *, recorded_run: bool = False) -> Path:
    if recorded_run:
        _validate_recorded_run_target(path)
    path = path.resolve()
    if not recorded_run:
        _reject_recorded_run_suffix(path, writer="recording")
    return path


def _prepare_recording_target(path: Path, *, claims: ExitStack | None = None) -> None:
    if claims is None:
        if path.is_dir():
            raise IsADirectoryError(errno.EISDIR, os.strerror(errno.EISDIR), path)
        path.parent.mkdir(parents=True, exist_ok=True)
    else:
        for parent in reversed(path.parents):
            if parent.is_dir():
                continue
            created = _create_recording_directory(parent)
            if created is not None:
                claims.callback(_remove_claimed_recording, parent, created)
            elif not parent.is_dir():
                raise FileExistsError(errno.EEXIST, os.strerror(errno.EEXIST), parent)
    for target in (path.parent, path):
        if target.exists() and not os.access(target, os.W_OK):
            raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), target)


def _create_recording_file(path: Path) -> os.stat_result | None:
    """Claim a new destination and remember the file owned by this open."""
    try:
        with path.open("xb") as file:
            return os.fstat(file.fileno())
    except FileExistsError:
        return None


def _create_recording_directory(path: Path) -> os.stat_result | None:
    try:
        path.mkdir()
    except FileExistsError:
        return None
    return path.lstat()


def _remove_claimed_recording(path: Path, created: os.stat_result | None) -> None:
    if created is not None:
        try:
            if os.path.samestat(created, path.lstat()):
                if stat.S_ISDIR(created.st_mode):
                    path.rmdir()
                else:
                    path.unlink()
        except (FileNotFoundError, NotADirectoryError):
            pass
        except OSError as exc:
            if exc.errno not in (errno.ENOTEMPTY, errno.EEXIST):
                raise


_active_recording_destinations: set[Path] = set()
_recording_destinations_lock = _Lock()


def _release_recording_destinations(paths: set[Path]) -> None:
    with _recording_destinations_lock:
        _active_recording_destinations.difference_update(paths)


class CompositeRecordingSink:
    """Fan out one step stream into multiple persisted recording targets."""

    def __init__(self, sinks: Sequence[RecordingSink]):
        self._sinks = list(sinks)
        self._active_sinks: list[RecordingSink] | None = None
        self._claims: ExitStack | None = None
        self._recorded_run_rows: _RecordedRunRows | None = None
        self._destinations: set[Path] = set()
        self._closing = False

    def _check_step_clock(
        self, supports_wall_time: Callable[[], bool], *, now: float | None = None, dt: float | None = None
    ) -> None:
        from retriever.rt.stepper import _step_uses_logical_time

        if self._closing:
            raise RuntimeError("recording: retry close before writing more steps")
        if _step_uses_logical_time(now, dt) or not any(isinstance(s, _RecordedRunSink) for s in self._sinks):
            return
        if not supports_wall_time():
            raise ValueError(
                "recorded-run: flows at different rates need logical time; use run_logical() or step(dt=...)"
            )

    def open(self) -> None:
        if self._active_sinks is not None:
            return
        candidates: list[RecordingSink] = []
        seen: dict[Path, type] = {}
        for sink in self._sinks:
            if not isinstance(sink, (_RecordedRunSink, McapRecordingSink, RrdRecordingSink)):
                candidates.append(sink)
                continue
            recorded_run = isinstance(sink, _RecordedRunSink)
            sink.path = _resolve_recording_target(sink.path, recorded_run=recorded_run)
            if sink.path in seen:
                if seen[sink.path] is not type(sink):
                    raise ValueError(f"recording: conflicting formats for destination {sink.path}")
                continue
            seen[sink.path] = type(sink)
            candidates.append(sink)
        for path in seen:
            for parent in path.parents:
                if parent in seen:
                    raise ValueError(f"RecordConfig: destination {path} is inside destination {parent}")

        destinations = set(seen)
        with ExitStack() as reservation, ExitStack() as claims, ExitStack() as opened:
            with _recording_destinations_lock:
                for path in destinations:
                    for active in _active_recording_destinations:
                        overlap = path == active or path in active.parents or active in path.parents
                        if not overlap:
                            try:
                                overlap = path.samefile(active)
                            except (FileNotFoundError, NotADirectoryError):
                                pass
                        if overlap:
                            raise ValueError(f"recording: destination {path} overlaps active destination {active}")
                _active_recording_destinations.update(destinations)
            reservation.callback(_release_recording_destinations, destinations)
            for path in seen:
                _prepare_recording_target(path, claims=claims)
            created_paths = set()
            for path, sink_type in seen.items():
                claim = _create_recording_directory if issubclass(sink_type, _RecordedRunSink) else _create_recording_file
                created = claim(path)
                if created is not None:
                    claims.callback(_remove_claimed_recording, path, created)
                    created_paths.add(path)
            sinks = self._distinct_sinks(candidates, seen, created_paths)
            if sum(isinstance(sink, RrdRecordingSink) for sink in sinks) > 1:
                raise ValueError("RecordConfig: at most one .rrd destination per recording")
            for sink in sinks:
                sink.open()
                opened.callback(getattr(sink, "_discard", sink.close))
            opened.pop_all()
            self._claims = claims.pop_all()
            reservation.pop_all()
        self._active_sinks = sinks
        self._destinations = destinations
        self._closing = False
        if any(isinstance(sink, _RecordedRunSink) for sink in sinks):
            self._recorded_run_rows = _RecordedRunRows()

    @staticmethod
    def _distinct_sinks(
        candidates: Sequence[RecordingSink], destinations: Mapping[Path, type], created_paths: set[Path]
    ) -> list[RecordingSink]:
        targets = {path: path.stat() for path in destinations}
        directories = {(info.st_dev, info.st_ino): path for path, info in targets.items()
                       if stat.S_ISDIR(info.st_mode)}
        if directories:
            for path in targets:
                for parent in path.parents:
                    info = parent.stat()
                    outer = directories.get((info.st_dev, info.st_ino))
                    if outer is not None:
                        raise ValueError(f"RecordConfig: destination {path} is inside destination {outer}")

        new_sinks: list[RecordingSink] = []
        existing_sinks: list[RecordingSink] = []
        seen: dict[tuple[int, int], type] = {}
        for sink in candidates:
            if not isinstance(sink, (_RecordedRunSink, McapRecordingSink, RrdRecordingSink)):
                new_sinks.append(sink)
                continue
            path = sink.path
            info = targets[path]
            identity = info.st_dev, info.st_ino
            if identity in seen:
                if seen[identity] is not type(sink):
                    raise ValueError(f"recording: conflicting formats for destination {path}")
                continue
            seen[identity] = type(sink)
            if isinstance(sink, _RecordedRunSink):
                _validate_recorded_run_target(path)
            elif stat.S_ISDIR(info.st_mode):
                raise IsADirectoryError(errno.EISDIR, os.strerror(errno.EISDIR), path)
            if path in created_paths or isinstance(sink, _RecordedRunSink):
                new_sinks.append(sink)
            else:
                existing_sinks.append(sink)
        return new_sinks + existing_sinks

    def write_step(self, result: Any, step_idx: int) -> None:
        if self._active_sinks is None or self._closing:
            raise RuntimeError("recording sinks must be open for writing")
        prepared = None
        if self._recorded_run_rows is not None:
            prepared = self._recorded_run_rows.prepare_step(result, step_idx)
        for sink in self._active_sinks:
            if prepared is not None and isinstance(sink, _RecordedRunSink):
                row, next_rows = prepared
                sink.write_step(row, step_idx)
                self._recorded_run_rows = next_rows
            else:
                sink.write_step(result, step_idx)

    def close(self) -> None:
        self._close(discard=False)

    def _discard(self) -> None:
        self._close(discard=True)

    def _close(self, *, discard: bool) -> None:
        self._closing = True
        failed = []
        first_error: Optional[BaseException] = None
        with ExitStack() as cleanup_stack:
            if discard:
                cleanup_stack.callback(_release_recording_destinations, self._destinations)
                self._destinations = set()
                if self._claims is not None:
                    cleanup_stack.enter_context(self._claims)
            for sink in reversed(self._active_sinks or ()):
                try:
                    cleanup = getattr(sink, "_discard", sink.close) if discard else sink.close
                    cleanup()
                except BaseException as exc:  # noqa: BLE001 - close every sink first
                    failed.append(sink)
                    if first_error is None:
                        first_error = exc
        if failed and not discard:
            self._active_sinks = list(reversed(failed))
        else:
            self._active_sinks = None
        # Retain terminal errors but release destinations once no sink can retry.
        if discard or all(
            isinstance(sink, (McapRecordingSink, RrdRecordingSink))
            and sink._close_error is not None
            for sink in failed
        ):
            if not discard:
                _release_recording_destinations(self._destinations)
            self._claims = None
            self._recorded_run_rows = None
            self._destinations = set()
        if first_error is not None:
            raise first_error


class _FileRecordingSink:
    """Shared file-target lifecycle and stream-spec emission for persisted sinks."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._close_error: BaseException | None = None
        self._created_file: os.stat_result | None = None
        self._written_specs: set[str] = set()

    def _begin_file_open(self) -> None:
        if self._close_error is not None:
            raise self._close_error
        self.path = _resolve_recording_target(self.path)
        _prepare_recording_target(self.path)
        self._created_file = _create_recording_file(self.path)

    def _emit_new_stream_specs(
        self, result: Any, emit: Callable[[RecordingStreamSpec], None]
    ) -> None:
        for spec in infer_output_stream_specs(result):
            if spec.node_id in self._written_specs:
                continue
            emit(spec)
            self._written_specs.add(spec.node_id)

    def _discard(self) -> None:
        created = self._created_file
        try:
            self._close_discard()
        finally:
            _remove_claimed_recording(self.path, created)

    def _close_discard(self) -> None:
        self.close()


class McapRecordingSink(_FileRecordingSink):
    """Persist step results to MCAP."""

    def __init__(self, path: str | Path, *, lossless: bool = False):
        super().__init__(path)
        self.lossless = lossless
        self._writer = None

    def open(self) -> None:
        from retriever.lib.mcap import MCAPWriter

        if self._close_error is not None:
            raise self._close_error
        if self._writer is not None:
            return
        self._begin_file_open()
        writer = MCAPWriter(self.path, lossless=self.lossless)
        try:
            writer.__enter__()
        except BaseException:
            self._discard()
            raise
        self._writer = writer

    def write_step(self, result: Any, step_idx: int) -> None:
        if self._writer is None:
            raise RuntimeError("MCAP recording sink is not open")
        timestamp_ns = int(float(getattr(result, "now", 0.0) or 0.0) * 1e9)
        self._emit_new_stream_specs(
            result,
            lambda spec: self._writer.write_stream_spec(spec, timestamp_ns=timestamp_ns),
        )
        self._writer.write_step(result, step_idx)

    def close(self) -> None:
        self._created_file = None
        if self._close_error is not None:
            raise self._close_error
        if self._writer is None:
            return
        try:
            self._writer.__exit__(None, None, None)
        except BaseException as exc:
            self._close_error = exc
            raise
        finally:
            self._writer = None
            self._written_specs.clear()


class RrdRecordingSink(_FileRecordingSink):
    """Persist step results to a Rerun `.rrd` recording."""

    def __init__(
        self,
        path: str | Path,
        *,
        app_id: str,
        auto_open: bool = False,
    ):
        super().__init__(path)
        self.app_id = app_id
        self.auto_open = auto_open
        self._manager = None

    def open(self) -> None:
        from retriever.lib.rerun import RerunConfig, RerunManager

        if self._close_error is not None:
            raise self._close_error
        if self._manager is not None:
            return
        self._begin_file_open()
        cfg = RerunConfig(
            mode="record",
            recording_path=str(self.path),
            app_id=self.app_id,
            auto_open_on_exit=self.auto_open,
        )
        manager = RerunManager(cfg, app_id=self.app_id)
        try:
            manager.init()
        except BaseException:
            try:
                manager.cleanup(open_recording=False)
            finally:
                self._discard()
            raise
        self._manager = manager

    def write_step(self, result: Any, step_idx: int) -> None:
        if self._manager is None:
            raise RuntimeError("RRD recording sink is not open")
        import numpy as np

        self._manager.log_step_result(result, step_idx)
        self._manager.set_time(float(getattr(result, "now", 0.0) or 0.0), step_idx)
        self._emit_new_stream_specs(
            result,
            lambda spec: self._manager.log(
                _rrd_replay_spec_path(str(spec.node_id)),
                np.frombuffer(_serialize_rrd_stream_spec(spec), dtype=np.uint8).copy(),
            ),
        )
        for node_id, output in (getattr(result, "outputs", None) or {}).items():
            payload = np.frombuffer(_serialize_rrd_replay_value(output), dtype=np.uint8).copy()
            self._manager.log(_rrd_replay_payload_path(str(node_id)), payload)

    def close(self) -> None:
        self._close(open_recording=True)

    def _close_discard(self) -> None:
        self._close(open_recording=False)

    def _close(self, *, open_recording: bool) -> None:
        self._created_file = None
        if self._close_error is not None:
            raise self._close_error
        if self._manager is None:
            return
        try:
            self._manager.cleanup(open_recording=open_recording)
        except BaseException as exc:
            # A failed disconnect leaves the manager initialized and can retry.
            # Viewer launch happens after disconnect and cannot retry via cleanup.
            if not self._manager._initialized:
                self._close_error = exc
            raise
        finally:
            if not self._manager._initialized:
                self._manager = None
                self._written_specs.clear()


def save_timed_buffer(path: str | Path, buffer: Sequence[tuple[float, Any]]) -> None:
    """Save a timestamped ``TimedBuffer[T]`` to disk (gzip+pickle debug artifact)."""
    target = Path(path)
    _reject_recorded_run_suffix(target, writer="save_timed_buffer")
    target.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(target, "wb") as f:
        pickle.dump(buffer, f, protocol=pickle.HIGHEST_PROTOCOL)


def load_timed_buffer(path: str | Path) -> list[tuple[float, Any]]:
    """Load a ``TimedBuffer`` previously written by :func:`save_timed_buffer`."""
    with gzip.open(Path(path), "rb") as f:
        return pickle.load(f)


class TimedBufferRecordingSink:
    """In-memory single-node stream sink backed by ``save_timed_buffer`` (`.pkl.gz`)."""

    def __init__(
        self,
        node_id: str,
        output_type: Optional[Type[Any]] = None,
        *,
        path: str | Path | None = None,
        name: str = "stream",
    ):
        self.node_id = node_id
        self._output_type = output_type
        self.path = Path(path) if path is not None else None
        self.name = name
        self.buffer: list[tuple[float, Any]] = []

    @property
    def output_type(self) -> Type[Any]:
        if self._output_type is None:
            raise TypeError("Handle output type is not available; add Flow type parameters [I, O].")
        return self._output_type

    def open(self) -> None:
        return None

    def write_step(self, result: Any, step_idx: int = 0) -> None:  # noqa: ARG002
        out = result.outputs.get(self.node_id)
        if out is None:
            out = self.output_type()
        self.buffer.append((result.now, out))

    def save(self, path: str | Path) -> None:
        save_timed_buffer(path, self.buffer)

    def close(self) -> None:
        if self.path is not None:
            self.save(self.path)


class McapRecordingReader:
    """Read node streams from MCAP recordings."""

    def __init__(self, path: str | Path):
        self.path = Path(path)

    def list_node_ids(self) -> list[str]:
        from retriever.lib.mcap import MCAPReader, _parse_flow_topic

        node_ids: set[str] = set()
        with MCAPReader(self.path) as reader:
            for _schema, channel, _message in reader._reader.iter_messages():
                flow_topic = _parse_flow_topic(channel.topic)
                if flow_topic is not None and flow_topic[1] == "output":
                    node_ids.add(flow_topic[0])
        return sorted(node_ids)

    def read_node_stream(
        self,
        node_id: str,
        *,
        output_type: Optional[Type[Any]] = None,
        preserve_step_time: bool = False,
    ) -> list[tuple[float, Any]]:
        from retriever.lib.mcap import MCAPReader
        recorded_node_id = _resolve_recorded_node_id(node_id, self.list_node_ids())

        with MCAPReader(self.path) as reader:
            rows = list(
                reader._iter_node_stream_rows(recorded_node_id, preserve_step_time=preserve_step_time)
            )
        if output_type is None:
            return [(ts, value) for ts, value, _ in rows]
        return [
            (ts, _hydrate_recorded_value(value, output_type, already_decoded=lossless))
            for ts, value, lossless in rows
        ]

    def get_stream_spec(self, node_id: str) -> Optional[RecordingStreamSpec]:
        from retriever.lib.mcap import MCAPReader

        recorded_node_id = _resolve_recorded_node_id(node_id, self.list_node_ids())
        topic = f"/retriever/streams/{recorded_node_id}/spec"
        with MCAPReader(self.path) as reader:
            for _schema, _channel, message in reader._reader.iter_messages(topics=[topic]):
                return _stream_spec_from_json(json.loads(message.data.decode("utf-8")))
        return None


def _rrd_sdk_import_error(rerun: ModuleType | None) -> ImportError:
    if rerun is None:
        installed = "rerun-sdk is not installed."
    else:
        installed = f"Installed rerun-sdk version: {getattr(rerun, '__version__', 'unknown')}."
    return ImportError(
        f"RRD replay requires a stable rerun-sdk release in >=0.38,<0.46. {installed} "
        'Run `pip install "retriever-core[recording]"` or use the matching Pixi environment.'
    )


class RrdRecordingReader:
    """Read node streams from Rerun `.rrd` recordings."""

    def __init__(self, path: str | Path):
        rerun = None
        try:
            rerun = import_module("rerun")
            chunk = import_module("rerun.chunk")
        except ModuleNotFoundError as exc:
            expected = "rerun" if rerun is None else "rerun.chunk"
            if exc.name != expected:
                raise
            raise _rrd_sdk_import_error(rerun) from exc
        try:
            self._chunk_reader = chunk.RrdReader
        except AttributeError as exc:
            raise _rrd_sdk_import_error(rerun) from exc

        self.path = Path(path)

    def _chunk_tensors(self, entity: str | None = None) -> Iterator[tuple[str, Any, Any]]:
        # Legacy RRD files have no manifest, so use stream() for both layouts.
        prefix = f"/{_RRD_REPLAY_ROOT}/flows/"
        for chunk in self._chunk_reader(self.path).stream():
            path = chunk.entity_path
            if not path.startswith(prefix) or (entity is not None and path != entity):
                continue
            batch = chunk.to_record_batch()
            for field in batch.schema:
                if (field.metadata or {}).get(b"rerun:component_type") == b"rerun.components.TensorData":
                    yield path, batch, batch.column(field.name)
                    break

    def list_node_ids(self) -> list[str]:
        prefix = f"/{_RRD_REPLAY_ROOT}/flows/"
        node_ids = set()
        for entity, _, _ in self._chunk_tensors():
            for suffix in ("/output/payload", "/spec"):
                if entity.endswith(suffix):
                    node_ids.add(entity[len(prefix) : -len(suffix)])
                    break
        return sorted(node_ids)

    def _tensor_rows(self, entity: str) -> Iterator[tuple[Any, Any, Any]]:
        """Yield (step, time, tensor cell) from the entity's chunks."""
        for _, batch, data in self._chunk_tensors(entity):
            steps = batch.column("step").to_pylist() if "step" in batch.schema.names else [None] * len(data)
            times = _rrd_chunk_times(batch)
            yield from zip(steps, times, data.to_pylist(), strict=True)

    def read_node_stream(
        self,
        node_id: str,
        *,
        output_type: Optional[Type[Any]] = None,
    ) -> list[tuple[float, Any]]:
        recorded_node_id = _resolve_recorded_node_id(node_id, self.list_node_ids())
        entity = f"/{_rrd_replay_payload_path(recorded_node_id)}"
        rows: dict[int, tuple[float, bytes]] = {}
        indexed = None
        for step, stamp, cell in self._tensor_rows(entity):
            payload = _unwrap_rrd_cell(cell)
            if payload in (None, []):
                continue
            if not isinstance(payload, dict) or "buffer" not in payload:
                raise RuntimeError(
                    f"Malformed replay payload for node `{recorded_node_id}` in `{self.path}`."
                )

            has_step = step is not None
            if indexed is not None and indexed != has_step:
                raise RuntimeError(
                    f"Mixed indexed and unindexed RRD replay rows for node "
                    f"`{recorded_node_id}` in `{self.path}`."
                )
            indexed = has_step
            index = step if has_step else len(rows)
            row = (_coerce_recording_time(stamp, float(index)), bytes(payload["buffer"]))
            if rows.setdefault(index, row) != row:
                raise RuntimeError(
                    f"Conflicting RRD replay rows for node `{recorded_node_id}` "
                    f"at step {index} in `{self.path}`. Payloads or timestamps differ."
                )

        if not rows:
            raise RuntimeError(
                f"No replay payload found for node `{recorded_node_id}` in `{self.path}`. "
                "Re-record with the current build to enable generic `.rrd` replay."
            )

        buffer = []
        for _, (stamp, data) in sorted(rows.items()):
            value = _deserialize_rrd_replay_value(data)
            buffer.append((stamp, _hydrate_recorded_value(value, output_type)))
        return buffer

    def get_stream_spec(self, node_id: str) -> Optional[RecordingStreamSpec]:
        recorded_node_id = _resolve_recorded_node_id(node_id, self.list_node_ids())
        entity = f"/{_rrd_replay_spec_path(recorded_node_id)}"
        for _, _, cell in self._tensor_rows(entity):
            payload = _unwrap_rrd_cell(cell)
            if isinstance(payload, dict) and "buffer" in payload:
                return _deserialize_rrd_stream_spec(bytes(payload["buffer"]))
        return None


def _rrd_chunk_times(batch: Any) -> list[Any]:
    from pyarrow.types import is_duration, is_timestamp

    for name in ("retriever_time", "log_time"):
        if name not in batch.schema.names:
            continue
        times = batch.column(name)
        if is_duration(times.type):
            # Use the step index for relative durations.
            break
        if is_timestamp(times.type):
            nanos = times.cast("timestamp[ns]").cast("int64").to_pylist()
            return [ns / 1e9 if ns is not None else None for ns in nanos]
        return times.to_pylist()
    return [None] * batch.num_rows


def coerce_record_config(record_config: str | Path | Any) -> Any:
    """Normalize a path or RecordConfig-like object into a RecordConfig."""
    if isinstance(record_config, (str, Path)):
        return RecordConfig(path=record_config)
    return record_config


def build_recording_artifacts(record_config: Any) -> tuple[RecordingArtifactSpec, ...]:
    """Resolve persisted artifacts from a RecordConfig-like object or path."""
    cfg = coerce_record_config(record_config)
    seen: set[RecordingArtifactSpec] = set()
    artifacts: list[RecordingArtifactSpec] = []
    for i, path in enumerate(cfg.artifact_paths()):
        resolved = Path(path)
        fmt = getattr(cfg, "format", None) if i == 0 else None
        fmt = fmt or detect_recording_format(resolved)
        if fmt is None:
            raise ValueError(
                f"Unsupported recording artifact path: {resolved}. "
                "Supported persisted formats are .mcap, .rrd, and .recorded-run."
            )
        artifact = RecordingArtifactSpec(path=resolved, format=fmt)
        if artifact not in seen:
            artifacts.append(artifact)
            seen.add(artifact)
    return tuple(artifacts)


def build_recording_sink(record_config: Any, *, app_id: str) -> CompositeRecordingSink:
    """Create persisted recording sinks from a RecordConfig-like object or path."""
    cfg = coerce_record_config(record_config)
    sinks: list[RecordingSink] = []
    for artifact in build_recording_artifacts(cfg):
        if detect_recording_format(artifact.path) == "recorded-run" and artifact.format != "recorded-run":
            raise ValueError("RecordConfig: a .recorded-run path requires the recorded-run format")
        if artifact.format == "mcap":
            sinks.append(McapRecordingSink(
                artifact.path, lossless=bool(getattr(cfg, "mcap_lossless", False))
            ))
        elif artifact.format == "rrd":
            sinks.append(
                RrdRecordingSink(
                    artifact.path,
                    app_id=app_id,
                    auto_open=bool(getattr(cfg, "auto_open", False)),
                )
            )
        elif artifact.format == "recorded-run":
            sinks.append(_RecordedRunSink(artifact.path))
    return CompositeRecordingSink(sinks)


def open_recording_reader(path: str | Path) -> RecordingReader:
    """Open a recording reader for `.mcap` or `.rrd`."""
    path = Path(path)
    fmt = detect_recording_format(path)
    if fmt == "mcap":
        return McapRecordingReader(path)
    if fmt == "rrd":
        return RrdRecordingReader(path)
    raise ValueError(
        f"Unsupported recording path: {path}. Supported replay/view formats are .mcap and .rrd."
    )


def read_node_stream_from_recording(
    path: str | Path,
    node_id: str,
    *,
    output_type: Optional[Type[Any]] = None,
    preserve_step_time: bool = False,
) -> list[tuple[float, Any]]:
    """Read one node's stream; exact step times require MCAP metadata."""
    if preserve_step_time:
        if detect_recording_format(path) != "mcap":
            raise ValueError("Timestamped recording replay requires MCAP step metadata.")
        return McapRecordingReader(path).read_node_stream(
            node_id, output_type=output_type, preserve_step_time=True
        )
    return open_recording_reader(path).read_node_stream(node_id, output_type=output_type)


def view_recording(path: str | Path) -> None:
    """Open a persisted recording artifact."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Recording not found: {path}")
    fmt = detect_recording_format(path)
    if fmt == "mcap":
        from retriever.lib.mcap import view_in_rerun

        view_in_rerun(path)
        return
    if fmt == "rrd":
        import shutil
        import subprocess

        if shutil.which("rerun") is None:
            print(f"[Rerun] Recording saved to: {path}")
            print("[Rerun] Install rerun CLI to open `.rrd`: pip install rerun-sdk[cli]")
            return
        # Detach the viewer so it outlives us and never becomes our zombie child.
        subprocess.Popen(["rerun", str(path)], start_new_session=True)
        return
    raise ValueError(
        f"Unsupported recording path: {path}. Supported view formats are .mcap and .rrd."
    )


def _rrd_replay_payload_path(node_id: str) -> str:
    return f"{_RRD_REPLAY_ROOT}/flows/{node_id}/output/payload"


def _rrd_replay_spec_path(node_id: str) -> str:
    return f"{_RRD_REPLAY_ROOT}/flows/{node_id}/spec"


def _serialize_rrd_replay_value(value: Any) -> bytes:
    envelope = {
        "codec": _RRD_REPLAY_CODEC,
        "value": _encode_recorded_value(value),
    }
    raw = json.dumps(envelope, separators=(",", ":")).encode("utf-8")
    return zlib.compress(raw, level=3)


def _serialize_rrd_stream_spec(spec: RecordingStreamSpec) -> bytes:
    raw = json.dumps(_stream_spec_to_json(spec), separators=(",", ":")).encode("utf-8")
    return zlib.compress(raw, level=3)


def _deserialize_rrd_stream_spec(payload: bytes) -> RecordingStreamSpec:
    try:
        data = json.loads(zlib.decompress(payload).decode("utf-8"))
    except Exception as exc:
        raise RuntimeError("Could not decode Retriever stream spec from `.rrd`.") from exc
    return _stream_spec_from_json(data)


def _stream_spec_to_json(spec: RecordingStreamSpec) -> dict[str, Any]:
    return {
        "stream_id": str(spec.stream_id),
        "node_id": spec.node_id,
        "io_kind": spec.io_kind,
        "clock_domain": spec.clock_domain.name,
        "schema": {
            "name": spec.schema.name,
            "version": spec.schema.version,
            "encoding": spec.schema.encoding,
        },
    }


def _stream_spec_from_json(data: dict[str, Any]) -> RecordingStreamSpec:
    schema_data = data.get("schema") or {}
    return RecordingStreamSpec(
        stream_id=StreamId(str(data["stream_id"])),
        node_id=str(data["node_id"]),
        io_kind=str(data.get("io_kind", "output")),
        clock_domain=ClockDomain(str(data.get("clock_domain", "retriever_time"))),
        schema=SchemaRef(
            name=str(schema_data.get("name", "Unknown")),
            version=str(schema_data.get("version", "v1")),
            encoding=str(schema_data.get("encoding", "python")),
        ),
    )


def _deserialize_rrd_replay_value(payload: bytes) -> Any:
    try:
        envelope = json.loads(zlib.decompress(payload).decode("utf-8"))
    except Exception as exc:
        raise RuntimeError(
            "Could not decode Retriever replay payload from `.rrd`. "
            "Re-record with the current build to enable generic `.rrd` replay."
        ) from exc

    if envelope.get("codec") != _RRD_REPLAY_CODEC:
        raise RuntimeError(
            f"Unsupported `.rrd` replay payload codec: {envelope.get('codec')!r}. "
            f"Expected `{_RRD_REPLAY_CODEC}`."
        )
    return _restore_recorded_value(envelope.get("value"))


def _encode_recorded_value(value: Any, *, lossless: bool = False) -> Any:
    np = np_or_none()
    if np is not None and isinstance(value, np.ndarray):
        buf = io.BytesIO()
        np.save(buf, value, allow_pickle=False)
        return {
            "__numpy__": True,
            "npy_b64": base64.b64encode(buf.getvalue()).decode("ascii"),
        }
    if is_dataclass(value) and not isinstance(value, type):
        return _encode_recorded_value(
            {field.name: getattr(value, field.name) for field in fields(value)},
            lossless=lossless,
        )
    if isinstance(value, (list, tuple)):
        items = [_encode_recorded_value(item, lossless=lossless) for item in value]
        if lossless and isinstance(value, tuple):
            return {"__tuple__": items}
        return items
    if isinstance(value, dict):
        if lossless and any(not isinstance(key, str) for key in value):
            raise TypeError("Lossless MCAP mapping keys must be strings.")
        if lossless and {
            "__numpy__", "__bytes__", "__tuple__", "__mapping__"
        }.intersection(value):
            return {"__mapping__": [
                [key, _encode_recorded_value(item, lossless=True)]
                for key, item in value.items()
            ]}
        return {
            key: _encode_recorded_value(item, lossless=lossless)
            for key, item in value.items()
        }
    if isinstance(value, bytes):
        return {"__bytes__": base64.b64encode(value).decode("ascii")}
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    raise TypeError(
        f"Unsupported value for session recording: {type(value)!r}. "
        "Use `@io` dataclasses, numpy arrays, or JSON-like values."
    )


def _unwrap_optional_type(expected_type: Any) -> Any:
    origin = get_origin(expected_type)
    if origin is None:
        return expected_type
    if origin is Union or (UnionType is not None and origin is UnionType):
        args = [arg for arg in get_args(expected_type) if arg is not type(None)]
        if len(args) == 1:
            return args[0]
    return expected_type


def _restore_recorded_value(value: Any, *, lossless: bool = False) -> Any:
    if isinstance(value, dict):
        if value.get("__numpy__"):
            import numpy as np

            if "npy_b64" in value:
                buf = io.BytesIO(base64.b64decode(value["npy_b64"]))
                return np.load(buf, allow_pickle=False)
            return np.array(value["data"], dtype=value.get("dtype"))
        if "__bytes__" in value:
            return base64.b64decode(value["__bytes__"])
        if lossless and "__tuple__" in value:
            return tuple(_restore_recorded_value(item, lossless=True) for item in value["__tuple__"])
        if lossless and "__mapping__" in value:
            return {
                key: _restore_recorded_value(item, lossless=True)
                for key, item in value["__mapping__"]
            }
        return {k: _restore_recorded_value(v, lossless=lossless) for k, v in value.items()}
    if isinstance(value, list):
        return [_restore_recorded_value(v, lossless=lossless) for v in value]
    return value


def _hydrate_recorded_value(
    value: Any, output_type: Optional[Type[Any]], *, already_decoded: bool = False
) -> Any:
    def restore(item: Any) -> Any:
        return item if already_decoded else _restore_recorded_value(item)

    if output_type is None:
        return restore(value)

    expected = _unwrap_optional_type(output_type)
    if expected in (Any, object, None):
        return restore(value)

    try:
        if isinstance(value, expected):
            return value
    except TypeError:
        pass

    if value is None and (
        get_origin(output_type) in (Union, UnionType) and type(None) in get_args(output_type)
    ):
        return None

    origin = get_origin(expected)
    if origin in (list, Sequence):
        elem_type = get_args(expected)[0] if get_args(expected) else None
        return [
            _hydrate_recorded_value(item, elem_type, already_decoded=already_decoded)
            for item in (value or [])
        ]
    if origin is tuple:
        elem_types = get_args(expected)
        return tuple(
            _hydrate_recorded_value(
                item, elem_types[idx] if idx < len(elem_types) else None,
                already_decoded=already_decoded,
            )
            for idx, item in enumerate(value or [])
        )
    if origin is dict:
        args = get_args(expected)
        value_type = args[1] if len(args) > 1 else None
        return {
            k: _hydrate_recorded_value(v, value_type, already_decoded=already_decoded)
            for k, v in (value or {}).items()
        }

    np = np_or_none()
    if np is not None and expected is np.ndarray:
        restored = restore(value)
        if isinstance(restored, np.ndarray):
            return restored
        return np.array(restored)

    if is_dataclass(expected) and isinstance(value, dict):
        kwargs = {}
        for field in fields(expected):
            if field.name in value:
                kwargs[field.name] = _hydrate_recorded_value(
                    value[field.name], field.type, already_decoded=already_decoded
                )
        return expected(**kwargs)

    restored = restore(value)
    try:
        if expected in (int, float, str, bool, bytes):
            return expected(restored)
    except Exception:
        pass
    return restored


def _unwrap_rrd_cell(value: Any) -> Any:
    current = value
    while isinstance(current, list) and len(current) == 1:
        current = current[0]
    return current


def _coerce_recording_time(value: Any, default: float) -> float:
    if value is None:
        return default
    if hasattr(value, "timestamp"):
        try:
            return float(value.timestamp())
        except Exception:
            pass
    try:
        return float(value)
    except Exception:
        return default


def _resolve_recorded_node_id(requested_node_id: str, available_node_ids: Sequence[str]) -> str:
    if requested_node_id in available_node_ids:
        return requested_node_id

    requested_prefix = requested_node_id.split("_", 1)[0]
    prefix_matches = [node_id for node_id in available_node_ids if node_id.split("_", 1)[0] == requested_prefix]
    if len(prefix_matches) == 1:
        return prefix_matches[0]
    if not prefix_matches:
        raise RuntimeError(
            f"Recording does not contain node `{requested_node_id}`. "
            f"Available recorded nodes: {list(available_node_ids)}"
        )
    raise RuntimeError(
        f"Recording node resolution for `{requested_node_id}` is ambiguous. "
        f"Matching recorded nodes: {prefix_matches}"
    )


__all__ = [
    "CompositeRecordingSink",
    "McapRecordingReader",
    "RecordingArtifactSpec",
    "RecordingFormat",
    "RecordingReader",
    "RecordingSink",
    "RecordingStreamSpec",
    "RrdRecordingReader",
    "TimedBufferRecordingSink",
    "build_recording_artifacts",
    "build_recording_sink",
    "coerce_record_config",
    "detect_recording_format",
    "infer_output_stream_specs",
    "load_timed_buffer",
    "open_recording_reader",
    "read_node_stream_from_recording",
    "save_timed_buffer",
    "schema_ref_for_value",
    "view_recording",
]
