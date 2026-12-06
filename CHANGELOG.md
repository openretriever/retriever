# Changelog

Pre-1.0: `retriever-core` is changing rapidly, so detailed per-release notes
are deferred for now — see the commit history for what changed between
releases.

## Unreleased

- Replay Retriever RRD recordings on stable Rerun SDK releases in `>=0.38,<0.46`.

## [0.0.1] — 2026-07-09

Initial public release of `retriever-core`: the Retriever programming model and
runtime — `Flow`, `Pipeline`, `@io` typed messages, clocks (`Rate` / `Trigger` /
`Hybrid`), sync policies (`Latest` / `Window` / …), IR + topology, the in-process
stepper plus multiprocessing and dora backends, record/replay, and the
`retriever` CLI. Imports as `retriever`.

[0.0.1]: https://pypi.org/project/retriever-core/0.0.1/
