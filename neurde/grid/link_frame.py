# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The frame a cell's links are measured in, when they are not the lattice's.

`LinkFrame` holds the per-cell scale of the links, and `UNIT_LINKS` is the frame of the
lattice's own links. `SpatialGrid` imports this file for its ``link_frame`` field. The
physics classes import it to build a frame (`BasePhysics.link_frame`) and to convert by
it.

In a medium where the sound speed changes from cell to cell [@Xia2022], a cell has
``n = c / c_s``. Here ``c`` is the sound speed of the cell and ``c_s`` is the lattice
sound speed. The population of the cell moves ``n e_i`` per step, where ``e_i`` is link
``i`` of the lattice. The links of the cell are the lattice's links scaled by ``n``.

The kernels that build a population from observables (an equilibrium, a Guo source) are
written for the unit links ``e_i``. Evaluated there, they are exact when fed ``u / n``
and ``F / n``. Here ``u`` is the velocity, ``F`` the force density and ``f_i`` the
population, and ``sum_i f_i (n e_i) = n sum_i f_i e_i = rho u`` with the density
``rho``. The observables stay physical. The conversion happens where a kernel reads a
velocity or a force, by `LinkFrame.in_unit_links`.

``n(x)`` is a per-cell conversion factor, a velocity unit that varies over the grid. So
the frame is a fact of the grid, its metric. `SpatialGrid.link_frame` holds it, and the
physics class builds it from the case's layers (`BasePhysics.link_frame`).

The stream needs more of the medium: how far each link goes in a step and where it
crosses an interface. That is not a fact of the run. The physics builds it and gives it
to the stream (`neurde.grid.medium_links.MediumLinks`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch

from neurde.constants import LINK_SCALE_INTEGER_TOLERANCE

if TYPE_CHECKING:
    from torch import Tensor


@dataclass(frozen=True, slots=True, eq=False)
class LinkFrame:
    """
    How long each cell's links are, in lattice links.

    The frame of a run on the lattice's own links (`UNIT_LINKS`) has no scale, and every
    conversion is the identity. So a kernel converts without asking whether there is a
    medium.

    Args:
        scale: ``n(x) = c(x) / c_s``, the sound speed in lattice sound speeds, shape
            ``(1, 1, *grid)`` over the cells this rank owns. None for the lattice's own
            links. A wave crosses ``n`` links per step [@Xia2022, Eq. 7].

    Attributes:
        has_unit_links: Whether every cell has the lattice's own links, ``n = 1`` within
            `LINK_SCALE_INTEGER_TOLERANCE`. The constructor decides it once, because
            deciding it is a device sync and a kernel asks at every step.
    """

    scale: Tensor | None = None
    has_unit_links: bool = field(init=False)

    def __post_init__(self) -> None:
        scale = self.scale
        unit = scale is None or bool(
            torch.all((scale - 1.0).abs() <= LINK_SCALE_INTEGER_TOLERANCE)
        )
        object.__setattr__(self, "has_unit_links", unit)

    @property
    def has_whole_links(self) -> bool:
        """Whether every cell's ``n`` is an integer, within a relative tolerance."""
        scale = self.scale
        return scale is None or bool(
            torch.all(
                (scale - scale.round()).abs() <= LINK_SCALE_INTEGER_TOLERANCE * scale
            )
        )

    def in_unit_links(self, values: Tensor) -> Tensor:
        """
        Divide values by each cell's ``n``, as the unit-link kernels read them.

        Args:
            values: A velocity or a force density, broadcastable against `scale`.

        Returns:
            *values* divided by `scale`. The same tensor when `scale` is None.
        """
        return values if self.scale is None else values / self.scale

    def on_physical_links(self, values: Tensor) -> Tensor:
        """
        Multiply values by each cell's ``n``, as they are on the cell's own links.

        The values are summed on the unit links first.

        Args:
            values: A velocity or a momentum density, broadcastable against `scale`.

        Returns:
            *values* multiplied by `scale`. The same tensor when `scale` is None.
        """
        return values if self.scale is None else values * self.scale


UNIT_LINKS = LinkFrame()
"""The frame of every cell on the lattice's own links."""
