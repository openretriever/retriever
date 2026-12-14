from retriever import Behavior
from retriever.flow import StepFlow, StepInput
from retriever.rt.step import step_program


def test_live_tick_needed_by_second_memory_schedule_is_admitted():
    short = Behavior.sampled([0.0], [3.0])
    long = Behavior.sampled([0.0, 1.0], [7.0, 8.0])
    program = step_program({"short": short.prev(0.0), "long": long.prev(0.0)},
                           inputs={"short": short, "long": long})
    flow = StepFlow(program)
    assert flow.step(StepInput(t=0.0, columns={"short": 3.0, "long": 7.0})).values == {
        "short": 0.0, "long": 0.0,
    }
    assert flow.step(StepInput(t=1.0, columns={"short": 3.0, "long": 8.0})).values == {
        "short": 0.0, "long": 7.0,
    }
