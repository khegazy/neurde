# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define ``PatchConfig``, the box and ratio of the one refined patch of a case.

A patch is a box of coarse cells and an integer ratio. This file is separate because
case_models embeds it, and :mod:`neurde.grid.patch` and both solver families read it.
"""

from __future__ import annotations

from typing import Self

from pydantic import BaseModel, ConfigDict, model_validator


class PatchConfig(BaseModel):
    """A box of the coarse level, refined by a whole *ratio*."""

    model_config = ConfigDict(extra="forbid", strict=True)

    lo: list[int]
    """The first coarse cell of the box, per axis."""
    hi: list[int]
    """One past the last coarse cell of the box, per axis."""
    ratio: int
    """Fine cells per coarse cell along an axis."""

    @model_validator(mode="after")
    def _is_a_box_of_cells(self) -> Self:
        if len(self.lo) != len(self.hi):
            raise ValueError("a patch has one lower and one upper corner per axis")
        if any(low < 0 for low in self.lo):
            raise ValueError(f"a patch starts at a negative cell: {self.lo}")
        if any(high <= low for low, high in zip(self.lo, self.hi, strict=True)):
            raise ValueError(f"the box {self.lo}..{self.hi} is empty")
        if self.ratio < 2:
            raise ValueError(f"a refinement ratio is at least 2, got {self.ratio}")
        return self
