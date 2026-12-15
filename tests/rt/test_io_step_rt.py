import builtins
import sys
from contextlib import contextmanager
from types import ModuleType

from retriever.rt import step


def test_transform_caches_missing_tracer(monkeypatch):
    monkeypatch.setattr(step, "_tracer", None, raising=False)
    monkeypatch.setattr(step, "_trace_api", None, raising=False)
    monkeypatch.setitem(sys.modules, "opentelemetry", None)
    attempts = []
    import_module = builtins.__import__

    def counted_import(name, *args, **kwargs):
        if name == "opentelemetry":
            attempts.append(name)
        return import_module(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", counted_import)
    io = step.IOStep(instance=5)
    assert io.transform(lambda x: x + 1).transform(lambda x: x * 2).instance == 12
    assert len(attempts) == 1


def test_transform_uses_one_span_each_time_with_a_cached_tracer(monkeypatch):
    monkeypatch.setattr(step, "_tracer", None, raising=False)
    monkeypatch.setattr(step, "_trace_api", None, raising=False)
    module = ModuleType("opentelemetry")
    tracer_names, spans = [], []

    class Trace:
        def get_tracer(self, name):
            tracer_names.append(name)
            return self

        @contextmanager
        def start_as_current_span(self, name):
            spans.append(("start", name))
            yield
            spans.append(("end", name))

    module.trace = Trace()
    monkeypatch.setitem(sys.modules, "opentelemetry", module)
    io = step.IOStep(instance=0)
    for _ in range(2):
        io.transform(lambda x: x + 1 if spans[-1] == ("start", "transform") else x)
    assert io.instance == 2
    assert tracer_names == ["retriever.runtime"]
    assert spans == [("start", "transform"), ("end", "transform")] * 2


def test_transform_traces_once_a_provider_is_set_after_the_first_step(monkeypatch):
    monkeypatch.setattr(step, "_tracer", None, raising=False)
    monkeypatch.setattr(step, "_trace_api", None, raising=False)
    module = ModuleType("opentelemetry")
    spans = []

    class Proxy:
        pass

    class Tracer:
        @contextmanager
        def start_as_current_span(self, name):
            spans.append(name)
            yield

    class Trace:
        ProxyTracerProvider = Proxy
        provider = Proxy()

        def get_tracer_provider(self):
            return self.provider

        def get_tracer(self, name):
            return Tracer()

    module.trace = Trace()
    monkeypatch.setitem(sys.modules, "opentelemetry", module)
    io = step.IOStep(instance=0)
    io.transform(lambda x: x + 1)
    assert spans == []
    module.trace.provider = object()
    io.transform(lambda x: x + 1)
    io.transform(lambda x: x + 1)
    assert spans == ["transform", "transform"]
