# SPDX-License-Identifier: Apache-2.0
"""Elementwise three-valued logic on resident arrays."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from retriever.types import TriBool

from ._array import Arrays, array_kind, is_zero, to_host
from ._gate import gate


@dataclass(frozen=True, eq=False, init=False)
class TruthArray:
    """A tensor of truth codes. Only 1 and 0 are conclusive.

    Missing values, including NaN and the code -1, stay unknown. Use
    `to_optional()` to explicitly export the result to a host object array.
    """

    codes: Any

    def __init__(self, values, *, backend=None, device=None):
        a = Arrays.infer([values], backend=backend, device=device)
        x = gate(values, "a truth array").values
        if array_kind(x) == "numpy":
            x = a.stage(np.where(np.isin(x, (0, 1)), x, -1), a.xp.int8)
        object.__setattr__(self, "codes", a.codes(x == 1, is_zero(a, x)))

    @classmethod
    def from_masks(cls, is_true, is_false):
        """Pack matching Boolean tensors without reading values on the host.

        Neither mask means unknown. Conflicting evidence (both set) also
        remains unknown, so malformed masks cannot create a pass.
        """
        a = Arrays.infer([is_true, is_false])
        yes, no = a.array(is_true), a.array(is_false)
        if yes.dtype != a.boolean or no.dtype != a.boolean:
            raise TypeError("truth masks must have Boolean dtype")
        if yes.shape != no.shape:
            raise ValueError("truth masks must have identical shapes")
        return cls._wrap(a.codes(yes & ~no, no & ~yes))

    def to_masks(self):
        """Return (confirmed true, confirmed false) Boolean arrays."""
        return self.is_true, self.is_false

    @classmethod
    def _wrap(cls, codes):
        """View validated result codes without a second allocation."""
        result = object.__new__(cls)
        object.__setattr__(result, "codes", codes)
        return result

    @property
    def is_true(self):
        return self.codes == 1

    @property
    def is_false(self):
        return self.codes == 0

    @property
    def is_known(self):
        return self.codes != -1

    @property
    def is_unknown(self):
        return self.codes == -1

    def to_optional(self) -> np.ndarray:
        return np.array([False, True, None], dtype=object)[to_host(self.codes)]

    def __bool__(self):
        raise TypeError("a truth array has no single truth value")

    def __invert__(self):
        a = Arrays.infer([self.codes])
        return self._wrap(a.codes(self.is_false, self.is_true))

    def _combine(self, other, conjunction):
        if isinstance(other, TriBool):
            a = Arrays.infer([self.codes])
            other = TruthArray(other, backend=a.name, device=a.device)
        if not isinstance(other, TruthArray):
            return NotImplemented
        if Arrays.infer([self.codes]).name != Arrays.infer([other.codes]).name:
            raise TypeError("truth operands must use the same array backend")
        a = Arrays.infer([self.codes, other.codes])
        if conjunction:
            yes, no = self.is_true & other.is_true, self.is_false | other.is_false
        else:
            yes, no = self.is_true | other.is_true, self.is_false & other.is_false
        return self._wrap(a.codes(yes, no))

    def __and__(self, other):
        return self._combine(other, True)

    def __or__(self, other):
        return self._combine(other, False)

    __rand__ = __and__
    __ror__ = __or__

    def __rshift__(self, other):
        return ~self | other

    def __rrshift__(self, other):
        if not isinstance(other, TriBool):
            return NotImplemented
        return (~other) | self
