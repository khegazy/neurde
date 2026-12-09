# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The overlay and the masks that record the immersed obstacles in the rollout geometry.

``immersed_geometry`` joins the solid and blanked cells of the immersed obstacles to the
recorded geometry. It returns the overlay that draws the blanked region.

The LBM and finite-volume solvers share it when they record geometry. It is a separate file
because they need no manager internals, and it sits in ``neurde.ibm`` below both solver
families. The manager can be ``None``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from neurde.ibm.fixed_region import FixedEquilibriumRegion
from neurde.io.rollout.geometry_metadata import BoundaryOverlay, style_of

if TYPE_CHECKING:
    from torch import Tensor

    from neurde.ibm.manager import ContinuumIBMManager


def immersed_geometry(
    solid: Tensor | None, manager: ContinuumIBMManager | None
) -> tuple[Tensor | None, Tensor | None, list[BoundaryOverlay]]:
    """
    Join the immersed obstacles to the solid mask that a solver records.

    Args:
        solid: The boolean mask of the solid cells that the solver already records, or
            ``None``.
        manager: The continuum IBM manager of the run. ``None`` means the run has no
            immersed obstacle.

    Returns:
        A tuple of three values. The first is ``solid`` joined by the solid cells of the
        obstacles. The second is the mask of the blanked cells, or ``None`` when no
        obstacle is blanked. The third is the list of overlays. It has one interior
        overlay when blanked cells exist and the display style fills the interior.
        Otherwise it is empty.
    """
    if manager is None:
        return solid, None, []
    obstacles = manager.solid_mask()
    if obstacles is not None:
        solid = (
            obstacles if solid is None else (solid | obstacles.to(device=solid.device))
        )
    blanked = manager.blanked_solid_mask()
    style = style_of(FixedEquilibriumRegion)
    if (
        blanked is None
        or not bool(blanked.any())
        or style is None
        or not style.fill_interior
    ):
        return solid, blanked, []
    return solid, blanked, [BoundaryOverlay(mask=blanked, style=style, kind="interior")]
