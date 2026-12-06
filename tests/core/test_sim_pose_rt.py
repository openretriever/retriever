"""retriever.sim.pose: rotation matrices, frame changes and angles on one sample."""

import math

import numpy as np
import pytest

from retriever import Behavior
from retriever.sim import Binding, from_frame, pos, quat, quat_to_matrix, rotation_angle, tilt, to_frame


def _quat_about(axis, angle):
    axis = np.asarray(axis, dtype=np.float64) / np.linalg.norm(axis)
    return np.r_[axis * math.sin(angle / 2), math.cos(angle / 2)]


def _random_quats(n, seed=0):
    return np.random.default_rng(seed).normal(size=(n, 4))


def test_matrix_is_a_rotation_and_ignores_scale():
    for q in _random_quats(50):
        r = quat_to_matrix(q)
        assert np.allclose(r @ r.T, np.eye(3), atol=1e-12)
        assert np.isclose(np.linalg.det(r), 1.0)
        assert np.allclose(quat_to_matrix(3.0 * q), r, atol=1e-15)


def test_matrix_of_a_quarter_turn_about_z():
    r = quat_to_matrix(_quat_about([0, 0, 1], math.pi / 2))
    assert np.allclose(r @ [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], atol=1e-15)


def test_matrix_matches_scipy():
    rotation = pytest.importorskip("scipy.spatial.transform").Rotation
    for q in _random_quats(200, seed=1):
        assert np.allclose(quat_to_matrix(q), rotation.from_quat(q).as_matrix(), atol=1e-14)


def test_frame_round_trip():
    rng = np.random.default_rng(2)
    for q in _random_quats(20, seed=3):
        pose = np.r_[rng.normal(size=3), q]
        points = rng.normal(size=(7, 3))
        assert np.allclose(to_frame(from_frame(points, pose), pose), points, atol=1e-12)
        assert to_frame(points[0], pose).shape == (3,)


def test_to_frame_of_a_known_pose():
    pose = np.r_[[1.0, 2.0, 3.0], _quat_about([0, 0, 1], math.pi / 2)]
    assert np.allclose(to_frame([1.0, 3.0, 3.0], pose), [1.0, 0.0, 0.0], atol=1e-15)


def test_rotation_angle():
    a = _quat_about([1, 2, 3], 0.4)
    b = _quat_about([0, 1, 0], 0.0)
    assert rotation_angle(a, a) == 0.0
    assert math.isclose(rotation_angle(b, a), 0.4, rel_tol=1e-12)
    assert math.isclose(rotation_angle(a, -a), 0.0, abs_tol=1e-15)            # q and -q are one rotation
    assert math.isclose(rotation_angle(b, _quat_about([1, 0, 0], math.pi)), math.pi, rel_tol=1e-15)


def test_rotation_angle_matches_scipy():
    rotation = pytest.importorskip("scipy.spatial.transform").Rotation
    qs = _random_quats(200, seed=4)
    for a, b in zip(qs[:100], qs[100:]):
        ref = (rotation.from_quat(a).inv() * rotation.from_quat(b)).magnitude()
        assert math.isclose(rotation_angle(a, b), ref, abs_tol=1e-12)


def test_tilt():
    assert tilt([0.0, 0.0, 0.0, 1.0]) == 0.0
    assert math.isclose(tilt(_quat_about([1, 0, 0], math.pi)), math.pi, rel_tol=1e-15)
    assert math.isclose(tilt(_quat_about([0, 1, 0], 0.3)), 0.3, rel_tol=1e-12)
    assert tilt(_quat_about([0, 0, 1], 1.0)) == 0.0                         # a turn about z does not tilt


def test_zero_or_nan_quaternion_gives_nan():
    for q in ([0.0, 0.0, 0.0, 0.0], [math.nan, 0.0, 0.0, 1.0], [math.inf, 0.0, 0.0, 1.0]):
        assert np.isnan(quat_to_matrix(q)).all()
        assert math.isnan(tilt(q))
        assert not tilt(q) > 0.2 and not tilt(q) <= 0.2              # a check on NaN is False either way
        assert math.isnan(rotation_angle(q, [0.0, 0.0, 0.0, 1.0]))


@pytest.mark.parametrize("scale", [1e-300, 1e-200, 1e-160, 1e160, 1e200, 1e300])
def test_extreme_scales_keep_the_rotation(scale):
    q = np.array([1.0, 0.0, 0.0, 1.0])                                # a quarter turn about x
    assert np.allclose(quat_to_matrix(scale * q), quat_to_matrix(q), atol=1e-15)
    assert math.isclose(rotation_angle([0.0, 0.0, 0.0, 1.0], scale * q), math.pi / 2, rel_tol=1e-15)
    assert math.isclose(tilt(scale * q), math.pi / 2, rel_tol=1e-15)


def test_in_a_program():
    times = np.array([0.0, 1.0])
    poses = np.array([np.r_[0, 0, 0, 0, 0, 0, 1], np.r_[0, 0, 0, _quat_about([1, 0, 0], 0.5)]])
    sim = Binding.from_series(times, {"body/b1/pose": poses})
    tilted = sim.body("b1").pose.apply(lambda p: tilt(quat(p))) > 0.2
    assert isinstance(tilted, Behavior)
    assert [tilted.at(t) for t in times] == [False, True]
    assert np.allclose(pos(poses[1]), [0, 0, 0])


def test_rotation_angle_and_quaternion_shape_errors():
    pose7 = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
    pose7_b = [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0]
    with pytest.raises(ValueError, match=r"\(4,\)"):
        rotation_angle(pose7, pose7_b)
    with pytest.raises(ValueError, match=r"\(4,\)"):
        rotation_angle([0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 1.0])
    with pytest.raises(ValueError, match=r"\(4,\)"):
        rotation_angle(np.zeros((2, 4)), [0.0, 0.0, 0.0, 1.0])
    with pytest.raises(ValueError, match=r"\(4,\)"):
        quat_to_matrix(np.zeros((4, 2)))
    with pytest.raises(ValueError, match=r"\(4,\)"):
        tilt([0.0, 0.0, 1.0])


def test_masked_quaternion_and_nan_in_program():
    # Underlying data is a valid 180-deg x-rotation, but qw is masked out.
    q_masked = np.ma.array([1.0, 0.0, 0.0, 0.0], mask=[False, False, False, True])
    q_int_masked = np.ma.array([1, 0, 0, 0], mask=[False, False, False, True])
    for q in (q_masked, q_int_masked):
        assert np.isnan(quat_to_matrix(q)).all()
        assert math.isnan(tilt(q))
        assert math.isnan(rotation_angle(q, [0.0, 0.0, 0.0, 1.0]))
    pose_masked = np.ma.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], mask=[True, False, False, False, False, False, False])
    assert np.isnan(to_frame([1.0, 2.0, 3.0], pose_masked)[0])
    assert np.isnan(from_frame([1.0, 2.0, 3.0], pose_masked)[0])

    times = np.array([0.0, 1.0, 2.0])
    poses = np.ma.array([
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
        np.r_[0.0, 0.0, 0.0, _quat_about([1, 0, 0], 0.5)],
    ], mask=[
        [False] * 7,
        [False, False, False, False, False, False, True],
        [False] * 7,
    ])
    sim = Binding.from_series(times, {"body/b1/pose": poses})
    tilted = sim.body("b1").pose.apply(lambda p: tilt(quat(p))) > 0.2
    assert [tilted.at(t) for t in times] == [False, None, True]
    nan_poses = np.array([
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, math.nan],
        np.r_[0.0, 0.0, 0.0, _quat_about([1, 0, 0], 0.5)],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
    ])
    sim_nan = Binding.from_series(times, {"body/b1/pose": nan_poses})
    tilted_nan = sim_nan.body("b1").pose.apply(lambda p: tilt(quat(p))) > 0.2
    assert [tilted_nan.at(t) for t in times] == [None, True, False]
