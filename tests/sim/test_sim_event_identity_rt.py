from datetime import date, datetime
from fractions import Fraction

import pytest

pytest.importorskip("numpy")

from retriever.sim import Binding  # noqa: E402
from retriever.sim.events import Rule, pair_events, payload_diff  # noqa: E402


@pytest.mark.parametrize("optional", [True, False])
def test_only_device_group_can_read_device_events(optional):
    sim = Binding.from_series([0.0], {"body/shared/x": [2], "events/shared/k": [(0.0, 3)]})
    assert len(sim.device("shared").events("k")) == 1
    with pytest.raises(ValueError, match="device"):
        sim.body("shared").events("k", optional=optional)


@pytest.mark.parametrize("left_first", [True, False])
@pytest.mark.parametrize("right_first", [True, False])
@pytest.mark.parametrize("left,right,tol,agree", [
    ((1., 2.), (1., 2.), 0., True),
    ((1., 0.), (0., 2.), 1., True),
    ((1., 0.), (2., 3.), 1., False),
])
def test_mapping_keys_match_one_to_one(left_first, right_first, left, right, tol, agree):
    keys = (date(2000, 1, 1), datetime(2000, 1, 1))
    def make(values, forward):
        pairs = list(zip(keys, values))
        return {"x": dict(pairs if forward else reversed(pairs))}
    a, b = make(left, left_first), make(right, right_first)
    for ref, derived in ((a, b), (b, a)):
        assert (payload_diff(ref, derived, ["x"], tol) == {}) == agree


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("left_accepts,right_accepts", [(True, False), (False, True), (True, True)])
def test_mapping_custom_key_requires_mutual_equality(nested, left_accepts, right_accepts):
    class Key:
        def __init__(self, accepts):
            self.accepts = accepts

        def __hash__(self):
            return 1

        def __eq__(self, other):
            return self is other or (isinstance(other, Key) and self.accepts)

    def payload(accepts):
        key = Key(accepts)
        return {"x": {(key,) if nested else key: 1}}

    left, right = payload(left_accepts), payload(right_accepts)
    for ref, derived in ((left, right), (right, left)):
        expected = left_accepts and right_accepts
        assert (payload_diff(ref, derived, ["x"]) == {}) == expected


def test_empty_array_keys_keep_shape_in_both_directions():
    import numpy as np

    class Key(np.ndarray):
        __hash__ = object.__hash__

    def event(shape):
        return {"x": {np.empty(shape).view(Key): 1}}

    a, b = event((0, 2)), event((0, 3))
    assert payload_diff(a, b, ["x"])
    assert payload_diff(b, a, ["x"])
    assert not payload_diff(a, event((0, 2)), ["x"])


def test_fraction_timestamps_keep_epoch_delta_and_order():
    origin = Fraction(1_700_000_000)
    ns = Fraction(1, 10**9)
    later = origin + ns
    for a, b in ((float(origin), later), (later, float(origin))):
        pair, = pair_events([a], [b], Rule(eps=0))
        assert pair.status == "DIFFER"
        assert pair.dt == (ns if b == later else -ns)
        assert pair.reference_t == a and pair.derived_t == b
        inclusive, = pair_events([a], [b], Rule(tol=ns, eps=0))
        assert inclusive.status == "AGREE"
    pairs = pair_events([(later, 2), (origin, 1)], [origin, later], Rule(eps=0))
    assert [(p.reference, p.status) for p in pairs] == [(1, "AGREE"), (2, "AGREE")]


def test_fraction_timestamps_survive_binding_event_logs():
    t = Fraction(1_700_000_000)
    ns = Fraction(1, 10**9)
    sim = Binding.from_series([0.0], {"events/d/a": [(t + ns, 1)], "events/d/b": [(t, 2)]})
    pair, = pair_events(sim.device("d").events("a"), sim.device("d").events("b"), Rule(eps=0))
    assert pair.dt == -ns and pair.status == "DIFFER"
    assert [stamp for stamp, _ in sim.events()] == [t, t + ns]


def test_extended_timestamps_keep_order_and_signed_delta():
    np = pytest.importorskip("numpy")
    if np.finfo(np.longdouble).nmant <= np.finfo(np.float64).nmant:
        pytest.skip("no extended precision on this platform")
    early = np.longdouble(1_700_000_000)
    late = early + np.longdouble(1) / 10**9
    first, last = (Fraction(*t.as_integer_ratio()) for t in (early, late))
    assert first < last
    pairs = pair_events([(late, "later"), (early, "earlier")], [early, late], Rule(eps=0))
    assert [p.reference for p in pairs] == ["earlier", "later"]
    assert all(p.status == "AGREE" and p.dt == 0 for p in pairs)
    sim = Binding.from_series([0.0], {"events/d/a": [(late, 1)], "events/d/b": [(early, 2)]})
    assert [stamp for stamp, _ in sim.events()] == [first, last]
    for a, b, expected in (("a", "b", first - last), ("b", "a", last - first)):
        pair, = pair_events(sim.device("d").events(a), sim.device("d").events(b), Rule(eps=0))
        assert pair.status == "DIFFER" and pair.dt == expected


def test_extended_timestamp_outside_float_range_is_rejected():
    np = pytest.importorskip("numpy")
    if np.finfo(np.longdouble).maxexp <= np.finfo(np.float64).maxexp:
        pytest.skip("no wider exponent range on this platform")
    stamp = np.longdouble("1e400")
    with pytest.raises(ValueError, match="finite real"):
        pair_events([stamp], [stamp], Rule(eps=0))
    with pytest.raises(ValueError, match="finite real"):
        Binding.from_series([0.0], {"events/d/a": [(stamp, 1)]}).device("d").events("a")
