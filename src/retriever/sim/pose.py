"""Pose math on one sample: rotation matrices, frame changes, angles.

Plain numpy functions on one pose or one quaternion (scalar last,
``(qx, qy, qz, qw)``), in float64. A check program applies them to streams
with :meth:`~retriever.flow.types.Behavior.apply`::

    from retriever.sim import pos, quat, tilt

    upright = sim.body("b1").pose.apply(lambda p: math.degrees(tilt(quat(p)))) < 10.0

Every function normalizes the quaternion first, as ``scipy.spatial.transform``
does; a quaternion of any finite nonzero scale gives the same rotation. A zero,
non-finite, or masked quaternion gives NaN (no warning guard), and NaN passes
through every function, so a check on it in a stream program evaluates to
``None`` (unknown, not ``False``; plain Python scalar comparisons yield
``False``). The functions are written so that the same inputs give the same
float64 bits on every call; a caller that needs a different dtype (for example
float32 differences) casts before or after.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

__all__ = ["from_frame", "quat_to_matrix", "rotation_angle", "tilt", "to_frame"]

# Outside this range the squared norm may overflow or underflow; rescale first.
_NORM_LO, _NORM_HI = 1e-150, 1e150


def _as_float64(x: Any) -> np.ndarray:
    if isinstance(x, np.ma.MaskedArray):
        return np.ma.filled(x.astype(np.float64, copy=False), np.nan)
    return np.asarray(x, dtype=np.float64)


def _unit(q: Any) -> np.ndarray:
    q = _as_float64(q)
    if q.shape != (4,):
        raise ValueError(f"quaternion must have shape (4,), got {q.shape}")
    with np.errstate(over="ignore", under="ignore"):
        n = np.linalg.norm(q)
    if not _NORM_LO < n < _NORM_HI:                  # also NaN; ordinary inputs keep the direct path
        with np.errstate(invalid="ignore", divide="ignore"):
            q = q / np.max(np.abs(q))
        n = np.linalg.norm(q)
    with np.errstate(invalid="ignore", divide="ignore"):
        return q / n


def quat_to_matrix(q: Any) -> np.ndarray:
    """3x3 rotation matrix of a scalar-last quaternion, normalized first."""
    x, y, z, w = _unit(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def to_frame(points: Any, pose: Any) -> np.ndarray:
    """Points (a 3-vector or ``[n, 3]``) in the frame of a pose 7-vector: ``R(q)^-1 (x - p)``."""
    pose = _as_float64(pose)
    return (_as_float64(points) - pose[0:3]) @ quat_to_matrix(pose[3:7])


def from_frame(points: Any, pose: Any) -> np.ndarray:
    """Points given in the frame of a pose 7-vector, placed in the world: ``R(q) x + p``."""
    pose = _as_float64(pose)
    return _as_float64(points) @ quat_to_matrix(pose[3:7]).T + pose[0:3]


def rotation_angle(a: Any, b: Any) -> float:
    """Rotation angle, radians, between two orientations: the geodesic angle of ``R(a)^-1 R(b)``.

    Computed as ``2 atan2(|v|, |w|)`` of the relative quaternion, which stays
    accurate near 0 and near pi (unlike ``2 acos(|a . b|)``).
    """
    a, b = _unit(a), _unit(b)
    w = a[3] * b[3] + a[:3] @ b[:3]
    v = a[3] * b[:3] - b[3] * a[:3] - np.cross(a[:3], b[:3])
    return 2.0 * math.atan2(float(np.linalg.norm(v)), abs(float(w)))


def tilt(q: Any) -> float:
    """Angle, radians, between the body z axis and the world z axis (upside down is pi).

    It is ``acos`` of the clipped z component of the rotated z axis, the usual
    reference form. Near 0 that form has a resolution of about 1.5e-8 rad: a
    smaller tilt reads as 0. A NaN quaternion gives NaN.
    """
    c = float(quat_to_matrix(q)[2, 2])
    if math.isnan(c):
        return math.nan
    return math.acos(min(1.0, max(-1.0, c)))
