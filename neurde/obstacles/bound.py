# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
An obstacle bound to the enforcement of its family, and the pose a checkpoint keeps.

`BoundObstacle` is the base class that the lattice wall, the finite-volume wall and the
immersed-boundary obstacle subclass. It is a separate file so that the solver wall
managers and `immersed` import it from one place. This keeps `geometry` free of solver
state.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
from torch import Tensor

from neurde.obstacles.geometry import BaseObstacle, PosedObstacle
from neurde.obstacles.pose import ObstaclePose


@dataclass
class BoundObstacle:
    """
    An obstacle and the state of its enforcement that every family shares.

    A family subclasses this class with what enforces the obstacle there. For a lattice
    wall these are the links, for a finite-volume wall the solid cells, and for an
    immersed obstacle the markers.

    Args:
        geometry: The solid geometry of the obstacle.
        wall_velocity: The velocity of the wall, shape ``(D,)``, in the solver's units.
            A marker obstacle can hold one per marker, shape ``(N, D)``. ``None`` while
            the wall has not moved.
        driven: The parameters that a runtime control set on the geometry, in cells, by
            dotted name. A resume puts them back, because the case states the obstacle
            where it started.
    """

    geometry: BaseObstacle
    wall_velocity: Tensor | None = field(default=None, kw_only=True)
    driven: dict[str, float] = field(default_factory=dict, kw_only=True)

    def pose(self) -> ObstaclePose:
        """
        Return the pose of the obstacle that a checkpoint keeps.

        The pose holds where the obstacle stands, how fast its wall moves and what a
        control drove on it.

        Returns:
            The `ObstaclePose` with the center of a posed geometry, the wall velocity
            and the driven parameters. The center is ``None`` for a geometry without
            one. The velocity is ``None`` when the wall has no velocity or one value per
            marker.
        """
        geometry = self.geometry
        return ObstaclePose(
            center=(
                tuple(geometry.center.detach().cpu().reshape(-1).tolist())
                if isinstance(geometry, PosedObstacle)
                else None
            ),
            velocity=(
                tuple(self.wall_velocity.detach().cpu().tolist())
                if self.wall_velocity is not None and self.wall_velocity.ndim == 1
                else None
            ),
            parameters=dict(self.driven),
        )

    def restore_geometry(self, pose: ObstaclePose) -> None:
        """
        Put the geometry where a checkpoint had it.

        The method sets the center and the parameters that a control drove. The family
        restores the wall velocity and whatever else the move changes.

        Args:
            pose: The pose that a checkpoint kept.
        """
        geometry = self.geometry
        if pose.center is not None and isinstance(geometry, PosedObstacle):
            geometry.move_to(
                torch.tensor(
                    pose.center, dtype=torch.float64, device=geometry.numeric.device
                )
            )
        if pose.parameters:
            geometry.apply_params(pose.parameters)
            self.driven.update(pose.parameters)
