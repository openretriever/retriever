from retriever import Behavior


def test_scalar_select_does_not_sample_unselected_branch():
    bad = 1 / Behavior.sampled([0.0], [0.0])
    selected = Behavior.select(Behavior.constant(True), Behavior.constant(7), bad)
    assert selected.at(0.0) == 7
