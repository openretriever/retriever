"""
RT Layer - Runtime execution system for dataflow pipelines.

Provides backend-agnostic execution of validated IR (Intermediate Representation)
with pluggable backend support:

- multiprocessing: Local execution with Python multiprocessing
- dora: Distributed execution with dora-rs runtime

Main entry point:
- execute_ir(ir, backend='multiprocessing', duration=None, blocking=True)
  Execute IR or load from file path, returns ExecutionEngine instance

Components:
- runtime: High-level execution API (execute_ir)
- backend: Pluggable execution backends (multiprocessing, dora)
- stepper: In-process stepping and debugging (PipelineStepper)
- step: Per-step I/O helper (IOStep: sample → transform → publish)
- buffer_engine: Timestamped channel buffer engine
- fused: Fused subgraph flow wrapper
- lifecycle: Runtime initialization helpers
"""

from retriever.rt.runtime import execute_ir
from retriever.flow.types import Behavior, EventStream, Stream

__all__ = [
    "execute_ir",
    "Stream",
    "Behavior",
    "EventStream",
]
