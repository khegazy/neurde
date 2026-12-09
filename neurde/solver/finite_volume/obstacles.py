# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The obstacles of a finite-volume run: ghost walls for link walls, markers for the rest.

:class:`FiniteVolumeObstacles` fills the hooks of :class:`~neurde.solver.base.obstacles.Obstacles`
for the finite-volume family, as ``LBMObstacles`` does for the LBM. The finite-volume solver is its only
caller. It builds the walls and the markers when its own construction reaches them.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, cast, override

from neurde.obstacles.pose import ObstaclePose
from neurde.solver.base.obstacles import Components, Obstacles
from neurde.solver.finite_volume.continuum_ibm_manager import (
    FiniteVolumeContinuumIBMManager,
)

if TYPE_CHECKING:
    from neurde.fields import Fields
    from neurde.solver.finite_volume.boundaries.walls import GhostWalls
    from neurde.solver.finite_volume.solver import FiniteVolumeSolver


class FiniteVolumeObstacles(Obstacles["GhostWalls", FiniteVolumeContinuumIBMManager]):
    """
    The obstacles of a finite-volume run.

    The link walls are the :class:`GhostWalls` that the face pass reads. The markers are a
    :class:`FiniteVolumeContinuumIBMManager`. The solver hands over the gas that a moving wall
    sweeps.

    Args:
        case: The obstacles of the case, the link walls and the continuum IBM obstacles.
        solver: The finite-volume solver that steps the obstacles. The obstacles keep a weak
            reference to it.
    """

    @property
    @override
    def solver(self) -> FiniteVolumeSolver:
        return cast("FiniteVolumeSolver", super().solver)

    def build_walls(self) -> GhostWalls | None:
        """
        Build the ghost walls of the link-wall obstacles, after the kinetics exist.

        The method reads ``solver.kinetics``, so the solver calls it once the kinetics exist.

        Returns:
            The ghost walls, or ``None`` if the case has no link-wall obstacle.
        """
        from neurde.solver.finite_volume.boundaries.walls import GhostWalls

        solver = self.solver
        if self.case.link_walls:
            self.walls = GhostWalls.from_obstacles(
                self.case.link_walls,
                kinetics=solver.kinetics,
                numeric=solver.numeric,
                units=solver.context.units,
            )
        return self.walls

    def build_immersed(self) -> None:
        """
        Build the marker-obstacle manager and set it up on the grid of the solver.

        The method does nothing if the case has no continuum IBM obstacle.
        """
        solver = self.solver
        if not self.case.continuum_ibm:
            return
        self.immersed = FiniteVolumeContinuumIBMManager(
            list(self.case.continuum_ibm), solver.numeric
        )
        self.immersed.setup_from_finite_volume(solver)
        self.immersed.declare_units(solver.context)

    @override
    def move_walls(
        self,
        fields: Fields,
        *,
        centers: Components,
        params: Components,
        velocities: Components,
    ) -> None:
        self.solver.move_walls(
            fields, centers=centers, params=params, velocities=velocities
        )

    @override
    def slide_walls(self, fields: Fields, velocities: Components) -> None:
        self.solver.move_walls(fields, centers={}, params={}, velocities=velocities)

    @override
    def restore_wall_poses(
        self, fields: Fields, poses: Mapping[str, ObstaclePose]
    ) -> None:
        del fields
        self.solver.restore_walls(poses)
