"""
Flow module - Declarative dataflow computation framework.

Provides base classes and utilities for building dataflow pipelines.
"""

from retriever.flow.base import Flow, gui_flow
from retriever.flow.clock import Clock, Rate, Trigger, Hybrid, Tick, DefaultRate, AdaptiveRate
from retriever.flow.adapter import Adapter, Latest, Prev, Hold, Window, Events, Linear, Chunking
from retriever.flow.config import FlowConfig, FlowRateConfig, EdgeConfig
from retriever.flow.temporal import TemporalFlow
from retriever.flow.builder import PipelineBuilder
from retriever.flow.pipeline import Pipeline, connect, default_pipeline, reset_default_pipeline, clear_default_pipeline
from retriever.flow.graph import PipelineGraph, PipelineNode, PipelineEdge
from retriever.flow.io import is_flow_io, io, compose, select
from retriever.flow.types import always, sequence
from retriever.flow.service import handle_service, call_service
from retriever.flow.step_flow import StepFlow, StepInput, StepOutput


__all__ = [
    # Base
    'Flow',

    # Clocks
    'Clock',
    'Rate',
    'Tick',
    'Trigger',
    'Hybrid',
    'DefaultRate',
    'AdaptiveRate',

    # Adapters
    'Adapter',
    'Latest',
    'Prev',
    'Hold',
    'Window',
    'Events',
    'Linear',
    'Chunking',

    # Configuration
    'FlowConfig',
    'FlowRateConfig',
    'EdgeConfig',
    'TemporalFlow',
    'PipelineBuilder',
    'Pipeline',
    'connect',
    'default_pipeline',
    'reset_default_pipeline',
    'clear_default_pipeline',

    # Graph
    'PipelineGraph',
    'PipelineNode',
    'PipelineEdge',

    # I/O
    'io',
    'compose',
    'select',
    'is_flow_io',

    # Temporal predicates
    "always",
    "sequence",

    # Step flows
    'StepFlow',
    'StepInput',
    'StepOutput',

    # Services
    'handle_service',
    'call_service',

    # GUI
    'gui_flow',
]
