import tracemalloc

from retriever import Behavior
from retriever.rt.step import step_program


def test_selecting_one_record_key_does_not_materialize_all_aliases():
    leaf = Behavior.sampled([0.0], [1])
    output = leaf
    for _ in range(14):
        output = output + output

    tracemalloc.start()
    try:
        step_program({"output": output}, inputs={"x": leaf}, schedule="tick",
                     record_first=["output/" + "/".join(["add.0"] * 14)])
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    # Generous for a 15-node DAG, but below even the path text of the full walk.
    assert peak < 1024**2, f"one explicit key allocated {peak:,} bytes at peak"
