# SPDX-License-Identifier: Apache-2.0
"""Scalar truth values shared by streams and completed traces."""

from __future__ import annotations

from enum import Enum


class TriBool(str, Enum):
    """An observation can confirm a predicate, refute it, or leave it unknown.

    Values serialize as strings. Test the explicit properties when a reading
    can be missing. Boolean coercion of an unknown raises TypeError.
    """

    TRUE = "true"
    FALSE = "false"
    UNKNOWN = "unknown"

    def to_pair(self) -> tuple[bool, bool]:
        """Return confirmed true and confirmed false as separate flags."""
        return self.is_true, self.is_false

    @classmethod
    def from_pair(cls, is_true: bool, is_false: bool) -> TriBool:
        """Neither flag means unknown. The flags cannot both be set."""
        if type(is_true) is not bool or type(is_false) is not bool:
            raise TypeError("expected two Boolean flags")
        if is_true and is_false:
            raise ValueError("truth cannot be both true and false")
        if is_true:
            return cls.TRUE
        return cls.FALSE if is_false else cls.UNKNOWN

    @classmethod
    def from_optional(cls, value: bool | None) -> TriBool:
        """Convert exactly True, False or None. Numeric margins need a comparison."""
        if value is None:
            return cls.UNKNOWN
        if type(value) is not bool:
            raise TypeError("expected True, False or None")
        return cls.TRUE if value else cls.FALSE

    def to_optional(self) -> bool | None:
        return None if self.is_unknown else self.is_true

    @property
    def is_true(self) -> bool:
        return self is TriBool.TRUE

    @property
    def is_false(self) -> bool:
        return self is TriBool.FALSE

    @property
    def is_known(self) -> bool:
        return self is not TriBool.UNKNOWN

    @property
    def is_unknown(self) -> bool:
        return self is TriBool.UNKNOWN

    def __bool__(self) -> bool:
        if self.is_unknown:
            raise TypeError(
                "UNKNOWN has no Boolean value. Test .is_unknown explicitly."
            )
        return self.is_true

    def __invert__(self) -> TriBool:
        if self.is_unknown:
            return self
        return TriBool.FALSE if self.is_true else TriBool.TRUE

    @classmethod
    def _operand(cls, value):
        if value is None or type(value) is bool:
            return cls.from_optional(value)
        return value

    def __and__(self, other: TriBool) -> TriBool:
        other = self._operand(other)
        if not isinstance(other, TriBool):
            return NotImplemented
        if self.is_false or other.is_false:
            return TriBool.FALSE
        return other if self.is_true else self

    def __or__(self, other: TriBool) -> TriBool:
        other = self._operand(other)
        if not isinstance(other, TriBool):
            return NotImplemented
        if self.is_true or other.is_true:
            return TriBool.TRUE
        return other if self.is_false else self

    def __rshift__(self, other: TriBool) -> TriBool:
        """Logical implication, equivalent to (`~self`) | other."""
        other = self._operand(other)
        if not isinstance(other, TriBool):
            return NotImplemented
        return ~self | other

    __rand__ = __and__
    __ror__ = __or__

    def __rrshift__(self, other):
        other = self._operand(other)
        if not isinstance(other, TriBool):
            return NotImplemented
        return ~other | self
