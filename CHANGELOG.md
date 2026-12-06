# Changelog

Minor releases (0.x.0) may include breaking changes; each release lists them
under "Changed" or "Breaking changes".

## [0.1.0] — 2026-12-06

### Changed

- **Rerun dependency:** `rerun-sdk>=0.38,<0.46` (was `>=0.21,<0.24`). `.rrd`
  recordings replay on these stable releases through the public chunk reader,
  including recordings made with older SDKs (#10). Environments pinned to
  Rerun 0.21–0.23 need to upgrade Rerun.
- Nested `Pipeline` wrappers in `Pipeline.step()` forward only new input
  events, publish only outputs produced on the current step, and let inner
  clocks drive execution (#12).

### Added

- Opt-in timestamp-aware replay: `Pipeline.replay(..., timestamped=True)` and
  `Pipeline.replay_from(..., timestamped=True)`; the default is unchanged (#9).
- Path-like flow names (for example `cam/left`) in MCAP sessions (#23).

### Fixed

- Full flow names in MCAP `Pipeline.replay`; a nested name no longer resolves
  to a shorter flow that shares its first segment (#25).
- Recorded `None` is kept for optional output types (`T | None`) on replay (#26).
- MCAP step boundaries are preserved when reading sessions (#3).
- `Synchronized` positional field construction (#8).
- The multiprocessing backend clears queued and buffered input on reset (#14).

## [0.0.1] — 2026-07-09

Initial public release of `retriever-core`: the Retriever programming model and
runtime — `Flow`, `Pipeline`, `@io` typed messages, clocks (`Rate` / `Trigger` /
`Hybrid`), sync policies (`Latest` / `Window` / …), IR + topology, the in-process
stepper plus multiprocessing and dora backends, record/replay, and the
`retriever` CLI. Imports as `retriever`.

[0.1.0]: https://pypi.org/project/retriever-core/0.1.0/
[0.0.1]: https://pypi.org/project/retriever-core/0.0.1/
