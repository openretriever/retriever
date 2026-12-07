from dataclasses import FrozenInstanceError

import pytest

pytest.importorskip("numpy")

from retriever.sim.source import ResetPatch, SimEffects, SimSample, SimSource


class FakeSource:
    def __init__(self, sample: SimSample[bool]) -> None:
        self.committed = sample

    def sample(self) -> SimSample[bool]:
        return self.committed


def test_live_source_reads_committed_samples_without_advancing():
    values = {"enabled": False}
    fake = FakeSource(SimSample(2, 12, 0.125, values))
    source: SimSource[bool] = fake
    sample = source.sample()
    values["enabled"] = True
    assert source.sample() is sample
    assert sample.values == {"enabled": False}
    with pytest.raises(TypeError):
        sample.values["enabled"] = True
    with pytest.raises(FrozenInstanceError):
        sample.tick = 13

    fake.committed = SimSample(3, 0, 0.0, values)
    assert source.sample().epoch == 3
    assert (sample.epoch, sample.tick, sample.time) == (2, 12, 0.125)


def test_reset_patch_and_effect_batch_keep_their_inputs():
    values = {"level": 1}
    patch = ResetPatch(values)
    values.clear()
    assert patch.values == {"level": 1}
    with pytest.raises(TypeError):
        patch.values["level"] = 2

    writes = [["notice", False], ["notice", None]]
    effects = SimEffects(2, 12, 0.125, 14, writes)
    writes[0][1] = True
    writes.reverse()
    assert effects.writes == (("notice", False), ("notice", None))
    assert (effects.observed_time, effects.apply_tick) == (0.125, 14)
