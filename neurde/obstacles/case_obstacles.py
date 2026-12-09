# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The case's obstacles at step zero, split by how each is enforced.

The module defines `CaseObstacles` and the empty `NO_OBSTACLES` value. The context
build, the physics, the solvers and the obstacle loader all import `CaseObstacles`, so
it cannot live in any one of them. The loader imports it, so it cannot live in the
loader either. The two groups it holds are one concept.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import torch
from torch import Tensor

from neurde.obstacles.geometry import BaseObstacle
from neurde.obstacles.immersed import ContinuumIBMObstacle


@dataclass(frozen=True, slots=True)
class CaseObstacles:
    """
    The obstacles of a case at step zero, split by how each is enforced.

    The loader builds them once on the grid of the model. The ``obstacles`` list is
    split into ``link_wall`` and ``continuum_ibm`` obstacles. The parameters hook sees
    these objects and can set the velocity of a plate. The solver steps the same
    objects, and nothing builds a second set.

    Args:
        link_walls: The obstacles with ``enforcement: link_wall``.
        continuum_ibm: The obstacles with ``enforcement: continuum_ibm``, with their
            marker state.
    """

    link_walls: tuple[BaseObstacle, ...]
    continuum_ibm: tuple[ContinuumIBMObstacle, ...]

    def __bool__(self) -> bool:
        """Return whether the case has an obstacle, however a solver enforces it."""
        return bool(self.link_walls or self.continuum_ibm)

    @property
    def link_wall_mask(self) -> Tensor | None:
        """The cells the link-wall obstacles occupy, ``None`` with no link wall."""
        return _occupied(obstacle.mask for obstacle in self.link_walls)

    @property
    def continuum_ibm_mask(self) -> Tensor | None:
        """The cells the immersed obstacles occupy, or ``None`` with none."""
        return _occupied(obstacle.geometry.mask for obstacle in self.continuum_ibm)


def _occupied(masks: Iterable[Tensor]) -> Tensor | None:
    """The cells that any of *masks* holds, ``None`` with no mask."""
    held = list(masks)
    return torch.stack(held).any(dim=0) if held else None


NO_OBSTACLES = CaseObstacles(link_walls=(), continuum_ibm=())
"""The empty set, which a model with no obstacles or no case behind its mesh steps."""
