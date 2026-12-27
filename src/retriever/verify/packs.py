# SPDX-License-Identifier: Apache-2.0
"""Reusable stream predicates and versioned groups of named checks."""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import reduce, wraps
from operator import or_
from typing import Callable

from retriever.flow.types import Behavior
from retriever.temporal import eventually, first
from retriever.temporal._gate import number

from .dsl import _flag


def _part(name):
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]*", name):
        raise ValueError(
            "use a single pack name without spaces, dots or version suffixes"
        )
    return name


@dataclass(frozen=True)
class CheckPack:
    """A definition-time builder. Its version identifies the physical contract."""

    name: str
    version: int
    build: Callable

    def __post_init__(self):
        _part(self.name)
        if type(self.version) is not int or self.version < 1:
            raise ValueError("pack versions are positive integers")
        if not callable(self.build):
            raise TypeError("a pack needs a builder")

    @property
    def identity(self):
        return f"{self.name}@{self.version}"


def check_pack(name, *, version):
    """Decorate a function that adds checks to a local Checks scope."""
    return lambda build: CheckPack(name, version, build)


def predicate(build):
    """Build a Boolean expression once, before any episode is evaluated."""

    @wraps(build)
    def compose(*args, **kwargs):
        return _flag(build(*args, **kwargs))

    return compose


def _limit(x):
    if number(x, "a limit") < 0:
        raise ValueError("limits must be finite, nonnegative real numbers")
    return float(x)


def _numeric(x):
    if not isinstance(x, Behavior) or x.dtype.kind not in "iuf":
        raise TypeError("expected a numeric stream")
    return x


@predicate
def pose_band(xy_error, z_error, yaw_error, *, xy_m, z_m, yaw_rad):
    """Use a horizontal distance and signed vertical and wrapped yaw errors."""
    z, yaw = _limit(z_m), _limit(yaw_rad)
    return (
        _numeric(xy_error).between(0, _limit(xy_m))
        & _numeric(z_error).between(-z, z)
        & _numeric(yaw_error).between(-yaw, yaw)
    )


@predicate
def force_limit(force_n, max_n):
    """Bound a measured force magnitude, including both endpoints."""
    return _numeric(force_n).between(0, _limit(max_n))


@predicate
def dwell_in_zone(inside, seconds):
    """Require the entire trailing interval, including its leading boundary."""
    return _flag(inside).sustained_for(_limit(seconds))


@predicate
def handoff_airborne(
    giver, receiver, height_m, support_n, *, min_height_m, max_support_n
):
    """Observe both grips while the object clears the support surface."""
    return (
        _flag(giver)
        & _flag(receiver)
        & (_numeric(height_m) >= _limit(min_height_m))
        & force_limit(support_n, max_support_n)
    )


@predicate
def interlock_before(ready, action):
    """Terminal goal. Both events must occur and the first ready must be earlier."""
    return first(ready) < first(action)


@predicate
def no_unwanted_events(*pulses):
    """An all-tick requirement. A missing pulse cannot certify absence."""
    if not pulses:
        raise ValueError("supply at least one event stream")
    return ~reduce(or_, map(_flag, pulses))


@check_pack("airborne_transfer", version=1)
def airborne_transfer(
    sim,
    *,
    giver,
    receiver,
    height,
    support,
    min_height_m,
    max_support_n,
    seconds,
    robot_id=None,
):
    """Require one continuous airborne overlap in the recorded interval."""
    shared = handoff_airborne(
        sim.signal(giver, dtype=bool),
        sim.signal(receiver, dtype=bool),
        sim.signal(height),
        sim.signal(support),
        min_height_m=min_height_m,
        max_support_n=max_support_n,
    )
    sim.goal(
        "overlap",
        eventually(dwell_in_zone(shared, seconds)),
        robot_id=robot_id,
        stage="handoff",
    )
