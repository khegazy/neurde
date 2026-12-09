# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The obstacles of a lattice run: link walls on the lattice's links, markers for the rest.

The file holds ``LBMObstacles``, which builds the link walls as a ``WallManager`` and the
marker obstacles as an ``LBMContinuumIBMManager`` on the lattice grid.

``LBMObstacles`` is the LBM subclass of ``Obstacles`` in ``neurde.solver.base.obstacles``,
and ``LBMSolver`` imports it. The finite-volume family has its own subclass of the same base, so
each family keeps its own file, and ``solver.py`` is already over 1,300 lines.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, cast, override

from neurde.obstacles.pose import ObstaclePose
from neurde.solver.base.obstacles import Components, Obstacles
from neurde.solver.lbm.boundaries.walls.manager import WallManager
from neurde.solver.lbm.continuum_ibm_manager import LBMContinuumIBMManager

if TYPE_CHECKING:
    from neurde.fields import Fields
    from neurde.solver.lbm.solver import LBMSolver


class LBMObstacles(Obstacles[WallManager, LBMContinuumIBMManager]):
    """
    The obstacles of an LBM solver: link walls and marker obstacles.

    The link walls are a :class:`WallManager`. The markers are an
    :class:`LBMContinuumIBMManager`.

    Args:
        case: The obstacles of the case.
        solver: The LBM solver that steps the obstacles.
    """

    @property
    @override
    def solver(self) -> LBMSolver:
        return cast("LBMSolver", super().solver)

    def build_walls(self) -> None:
        """
        Mask the grid for the link walls and set up their links.

        The method runs once the lattice and the equilibria exist. The obstacles are
        built on the global grid. A decomposed rank keeps its brick.
        """
        solver = self.solver
        if not self.case.link_walls:
            return
        for obstacle in self.case.link_walls:
            obstacle.localize(solver.context.layout)
        self.walls = WallManager(list(self.case.link_walls), solver.context)
        self.walls.setup(solver)

    def build_immersed(self) -> None:
        """
        Set up the marker obstacles on the solver's grid.

        The method runs once the physics and the forcing of the solver exist.
        """
        solver = self.solver
        if not self.case.continuum_ibm:
            return
        self.immersed = LBMContinuumIBMManager(
            list(self.case.continuum_ibm), solver.numeric
        )
        self.immersed.bind(solver)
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
        assert self.walls is not None
        if centers:
            self.walls.apply_control_poses(
                self.solver, fields, updates=centers, velocities=velocities
            )
        if params:
            self.walls.apply_control_geometry_params(
                self.solver, fields, updates=params, velocities=velocities
            )

    @override
    def slide_walls(self, fields: Fields, velocities: Components) -> None:
        del fields
        assert self.walls is not None
        self.walls.apply_wall_velocities(velocities)

    @override
    def restore_wall_poses(
        self, fields: Fields, poses: Mapping[str, ObstaclePose]
    ) -> None:
        assert self.walls is not None
        for obstacle_id, pose in poses.items():
            self.walls.apply_pose(obstacle_id, pose)
        self.walls.finalize_pose_snapshots(self.solver)
        self.solver.sync_bulk_mask_from_boundaries(fields)
