from dataclasses import replace

import pytest

from retriever import Behavior
from retriever.flow.step_program import step_program


@pytest.mark.parametrize("name", ["sampled0", "sampled1"])
@pytest.mark.parametrize("named_first", [True, False])
def test_inferred_input_preserves_named_source(name, named_first):
    named = Behavior.sampled([0.0], [9.0])
    named = replace(named, expr=named.expr._replace(params={**named.expr.params, "source": name}))
    anon = Behavior.sampled([0.0], [2.0])
    expr = named - anon if named_first else anon - named
    compiled = step_program(expr)
    assert len(compiled.inputs) == 2
    assert compiled.inputs[name] is named
    assert compiled.replay([0.0])[1] == [expr.at(0.0)]
    other, = set(compiled.inputs) - {name}
    assert compiled.step(compiled.init(), 0.0, {name: 12, other: 1})[1] == (11 if named_first else -11)
