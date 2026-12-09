# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The flow scales a case authors under ``parameters.reference``.

``FlowReference`` is a separate file because the per-physics grid optimizers,
``neurde.runtime.optimize_grid`` and ``neurde.units.optimal`` all read it, and
``neurde.units`` sits below the physics.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class FlowReference:
    """
    The physical scales that define the flow a grid is derived for, in the case's units.

    Each is ``None`` where the case does not state it. The reference block of a physics
    carries the subset it uses. The acoustic physics uses a length and the shallow-water
    physics uses a height. The grid optimizers read them from here.

    Args:
        length: Reference length, in the case's units.
        velocity: Reference velocity, in the case's units.
        temperature: Reference temperature, in the case's units.
        density: Reference density, in the case's units.
        height: Reference height, in the case's units.
    """

    length: float | None = None
    velocity: float | None = None
    temperature: float | None = None
    density: float | None = None
    height: float | None = None

    @classmethod
    def from_mapping(cls, reference: Mapping[str, Any] | None) -> FlowReference:
        """
        Read the scales of an authored ``reference`` block.

        Each scale is converted to a float. A name that the block lacks, or sets to
        ``None``, stays ``None``.

        Args:
            reference: The authored block, or None for a case with no block.

        Returns:
            The scales of the block.
        """
        stated = {} if reference is None else reference
        return cls(
            **{
                name: None if stated.get(name) is None else float(stated[name])
                for name in ("length", "velocity", "temperature", "density", "height")
            }
        )

    @property
    def length_or_unit(self) -> float:
        """The reference length, one where the case states none."""
        return 1.0 if self.length is None else self.length

    @property
    def velocity_or_unit(self) -> float:
        """The reference velocity, one where the case states none."""
        return 1.0 if self.velocity is None else self.velocity

    @property
    def density_or_unit(self) -> float:
        """The reference density, one where the case states none."""
        return 1.0 if self.density is None else self.density
