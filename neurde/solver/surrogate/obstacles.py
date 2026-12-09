# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The obstacles of a surrogate run: the masks of their cells and nothing else.

A network that reads ``fluid_mask`` is told where the obstacles stand. This file holds
the handle that keeps the mask true: ``SurrogateObstacles`` builds it from the case at
step zero, moves the obstacles that a runtime-control track drives, puts them back on a
resume, and writes the new mask onto the carrier.

The file is separate from ``solver.py`` because the surrogate steps no wall. It is also
separate from ``neurde.solver.lbm.obstacles`` and ``neurde.solver.finite_volume.obstacles``: those
enforce a wall on links or on ghost cells, and this handle enforces nothing. It fills the
hooks of :class:`~neurde.solver.base.obstacles.Obstacles` so that the runtime control moves
the obstacles of a surrogate as it moves those of the other families.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, override

import torch
from torch import Tensor

from neurde.fields.variables.spec import VariableSpec, obstacle_field
from neurde.ibm.manager import ContinuumIBMManager
from neurde.obstacles.bound import BoundObstacle
from neurde.obstacles.geometry import BaseObstacle, PosedObstacle, resolve_geometry_id
from neurde.obstacles.pose import ObstaclePose, apply_absolute_center_components
from neurde.solver.base.obstacles import Components, Obstacles

if TYPE_CHECKING:
    from neurde.fields import Fields
    from neurde.obstacles.case_obstacles import CaseObstacles
    from neurde.solver.surrogate.solver import SurrogateSolver

FLUID_MASK = "fluid_mask"
"""The name of the obstacle field that a network reads and that this handle keeps."""


class MaskWalls:
    """
    The link-wall obstacles of a case, as the cells that they cover.

    The class gives :class:`SurrogateObstacles` what
    :class:`~neurde.solver.base.obstacles.BoundWalls` asks of the walls of a family. The
    obstacles hold their own geometry, so the mask is read from it and nothing is kept
    beside it.

    Args:
        geometries: The geometry of each obstacle, in the order of the case.

    Attributes:
        bound_obstacles: The obstacles, in the order of the case.
    """

    def __init__(self, geometries: Sequence[BaseObstacle]) -> None:
        self.bound_obstacles = tuple(BoundObstacle(geometry) for geometry in geometries)

    @property
    def solid(self) -> Tensor:
        """The cells that any obstacle covers ``(*spatial)``, as a boolean mask."""
        return torch.stack(
            [bound.geometry.mask.to(dtype=torch.bool) for bound in self.bound_obstacles]
        ).any(dim=0)


class SurrogateObstacles(Obstacles[MaskWalls, ContinuumIBMManager]):
    """
    The obstacles that a network surrogate conditions on.

    The handle keeps ``fluid_mask`` on the carrier: ``1`` in a fluid cell and ``0`` in a
    cell that an obstacle covers, with shape ``(1, 1, *spatial)``. The mask is the one
    that a rollout file records for the same geometry, so a network reads in a rollout
    what it read in training. A runtime-control track that moves or resizes an obstacle
    changes the geometry, and the handle writes the mask again.

    The obstacles have no wall. A surrogate has no velocity set and no ghost cell, so
    the wall velocity that a track states does not enter the mask, and a track that only
    slides a wall has nothing to act on.

    Args:
        case: The obstacles of the case. They are ``link_wall`` obstacles.
        solver: The surrogate that steps the obstacles. The handle keeps a weak
            reference to it.

    Raises:
        ValueError: If the case has an obstacle that a continuum immersed boundary
            enforces. The mask of such an obstacle comes from the marker manager of a
            kinetic solver.
    """

    def __init__(self, case: CaseObstacles, solver: SurrogateSolver) -> None:
        if case.continuum_ibm:
            raise ValueError(
                "a surrogate reads the cells of link-wall obstacles, and the case has "
                f"{len(case.continuum_ibm)} continuum immersed-boundary "
                "obstacle(s): the mask of those comes from the marker manager of a "
                "kinetic solver"
            )
        super().__init__(case, solver)
        for obstacle in case.link_walls:
            obstacle.localize(solver.context.layout)
        if case.link_walls:
            self.walls = MaskWalls(case.link_walls)

    def declare_units(self) -> None:
        """Add ``fluid_mask`` to the variables and the units of the context."""
        context = self.solver.context
        context.declare(self.variables(context.grid.D), {FLUID_MASK: None})

    @staticmethod
    def variables(D: int) -> tuple[VariableSpec, ...]:
        """
        List the variables that the handle writes.

        Args:
            D: The number of spatial axes.

        Returns:
            The spec of ``fluid_mask``.
        """
        return (
            obstacle_field(
                FLUID_MASK,
                D,
                owner="SurrogateObstacles",
                frame_policy="passthrough",
                record=False,
            ),
        )

    def fluid(self) -> Tensor:
        """
        Return the fluid cells of the geometry as it stands.

        Returns:
            ``1`` in a fluid cell and ``0`` in a covered cell, in the precision of the
            run, with shape ``(1, 1, *spatial)``.
        """
        numeric = self.solver.numeric
        if self.walls is None:
            return numeric.ones((1, 1, *self.solver.context.layout.local_grid))
        return numeric.tensor(~self.walls.solid).unsqueeze(0).unsqueeze(0)

    def publish(self, fields: Fields) -> None:
        """
        Write the mask of the geometry as it stands onto the carrier.

        Args:
            fields: The carrier.
        """
        fields.obstacles[FLUID_MASK] = self.fluid()

    @override
    def move_walls(
        self,
        fields: Fields,
        *,
        centers: Components,
        params: Components,
        velocities: Components,
    ) -> None:
        """
        Move and resize the named obstacles, and write the new mask.

        The wall velocities do not enter: the mask depends on the position alone.

        Args:
            fields: The carrier.
            centers: The new center components in cells on the global grid, by obstacle
                ``control_id``.
            params: The new geometry parameters in cells, by obstacle ``control_id``.
            velocities: The wall velocities. The method ignores them.

        Raises:
            TypeError: If an obstacle named in *centers* has no center.
        """
        del velocities
        assert self.walls is not None
        bound = self.walls.bound_obstacles
        geometries = [obstacle.geometry for obstacle in bound]
        for obstacle_id, components in centers.items():
            geometry = geometries[resolve_geometry_id(geometries, obstacle_id)]
            if not isinstance(geometry, PosedObstacle):
                raise TypeError(
                    f"{type(geometry).__name__} does not support pose.center"
                )
            apply_absolute_center_components(
                geometry, components, self.solver.context.layout
            )
        for obstacle_id, values in params.items():
            index = resolve_geometry_id(geometries, obstacle_id)
            geometries[index].apply_params(values)
            bound[index].driven.update(values)
        self.publish(fields)
        self.solver.recording_geometry_changed()

    @override
    def slide_walls(self, fields: Fields, velocities: Components) -> None:
        """
        Refuse a wall velocity, because a surrogate has no wall to slide.

        Args:
            fields: The carrier.
            velocities: The wall velocity components, by obstacle ``control_id``.

        Raises:
            ValueError: Always.
        """
        del fields
        raise ValueError(
            f"a surrogate has no wall velocity to set on {sorted(velocities)}: its "
            "obstacles are the cells they cover, so drive a center or a parameter"
        )

    @override
    def restore_wall_poses(
        self, fields: Fields, poses: Mapping[str, ObstaclePose]
    ) -> None:
        """
        Put the obstacles where a checkpoint had them, and write the mask.

        Args:
            fields: The carrier.
            poses: The checkpoint poses, by obstacle ``control_id``.
        """
        assert self.walls is not None
        geometries = [bound.geometry for bound in self.walls.bound_obstacles]
        for obstacle_id, pose in poses.items():
            self.walls.bound_obstacles[
                resolve_geometry_id(geometries, obstacle_id)
            ].restore_geometry(pose)
        self.publish(fields)
        self.solver.recording_geometry_changed()


__all__ = ["FLUID_MASK", "MaskWalls", "SurrogateObstacles"]
