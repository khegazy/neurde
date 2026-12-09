# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define ``Obstacles``, the one handle on the obstacles that a run steps.

``LBMObstacles``, ``FiniteVolumeObstacles`` and ``SurrogateObstacles`` subclass it, and the runtime
control imports it.
It sits in ``solver.base`` so that code which moves, resizes or restores an obstacle
depends on no solver family.
"""

from __future__ import annotations

import abc
import weakref
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Protocol

import torch.nn as nn

from neurde.obstacles.bound import BoundObstacle
from neurde.obstacles.identity import obstacle_id_of
from neurde.obstacles.pose import ObstaclePose

if TYPE_CHECKING:
    from neurde.fields import Fields
    from neurde.ibm.manager import ContinuumIBMManager
    from neurde.obstacles.case_obstacles import CaseObstacles
    from neurde.obstacles.geometry import BaseObstacle
    from neurde.solver.base.solver import BaseSolver

type Components = Mapping[str, Mapping[str, float]]
"""Values by obstacle ``control_id``, and in each, by component (``x``, ``y``, ...)."""


class BoundWalls(Protocol):
    """
    What the obstacles of a run ask of the walls of a family.

    Attributes:
        bound_obstacles: The obstacles that the walls enforce, in the order of the case.
    """

    @property
    def bound_obstacles(self) -> Sequence[BoundObstacle]:
        """The obstacles the walls enforce, in the order of the case."""
        ...


class Obstacles[WallsT: BoundWalls, ImmersedT: ContinuumIBMManager](nn.Module, abc.ABC):
    """
    The obstacles of a run: the case's, and what its solver enforces them with.

    A case's ``obstacles`` list is one list, and each entry is enforced in one of two
    ways. A ``link_wall`` obstacle uses the wall machinery of the family (*walls*): the
    links of a lattice or the ghost cells of a finite-volume run. A ``continuum_ibm``
    obstacle uses markers (*immersed*, shared by the families). The solver, the runtime
    control, a checkpoint and a rollout file ask things of an obstacle. They ask it to
    move, to resize, to set its wall velocity, and to say where it stands. They ask it
    here, whichever way the obstacle is enforced and whichever family steps it.

    The solver builds the enforcement in its own order (:meth:`build_walls` and
    :meth:`build_immersed` of a family). Each needs parts of the solver that exist at
    different points of its construction.

    Args:
        case: The obstacles of the case.
        solver: The solver that steps the obstacles. The object keeps a weak reference
            to it.

    Attributes:
        case: The obstacles of the case.
        walls: The link-wall enforcement of this family. ``None`` with no link-wall
            obstacle.
        immersed: The continuum-IBM manager. ``None`` with no continuum-IBM obstacle.
    """

    walls: WallsT | None
    immersed: ImmersedT | None

    def __init__(self, case: CaseObstacles, solver: BaseSolver) -> None:
        super().__init__()
        self.case = case
        self.walls = None
        self.immersed = None
        self._solver = weakref.ref(solver)

    @property
    def solver(self) -> BaseSolver:
        """The solver these obstacles are stepped by."""
        solver = self._solver()
        if solver is None:
            raise RuntimeError("the solver these obstacles belong to is gone")
        return solver

    def geometries(self) -> list[BaseObstacle]:
        """
        List the geometry of every obstacle, however it is enforced.

        Returns:
            The geometries of the link-wall obstacles, then those of the continuum-IBM
            obstacles.
        """
        return [
            *self.case.link_walls,
            *(obstacle.geometry for obstacle in self.case.continuum_ibm),
        ]

    # ---------------------------------------------------------------- what moves

    def apply_poses(
        self, fields: Fields, *, centers: Components, velocities: Components | None
    ) -> None:
        """
        Move the named obstacles to the given centers.

        Each obstacle moves by the way it is enforced. The centers are absolute and in
        cells. An obstacle with a velocity in *velocities* moves its wall, or its
        markers, with it. A wall that has no velocity stated is at rest again.

        Args:
            fields: The carrier. The walls make it the gas that a moved link-wall
                obstacle leaves.
            centers: The new center components, by obstacle ``control_id``.
            velocities: The wall velocities, in cells per step, or ``None`` for none.
        """
        immersed, walls = self._split(centers)
        velocities = velocities or {}
        if immersed:
            assert self.immersed is not None
            self.immersed.apply_control_poses(
                centers=immersed,
                velocities=velocities,
                domain=self.solver.context.layout,
            )
        if walls:
            self._require_walls("pose bindings")
            self.move_walls(
                fields,
                centers=walls,
                params={},
                velocities={
                    obstacle: components
                    for obstacle, components in velocities.items()
                    if obstacle in walls
                },
            )

    def apply_wall_velocities(self, fields: Fields, velocities: Components) -> None:
        """
        Set the velocity of the named obstacles without moving them.

        The velocity is in cells per step. A lid that slides along a fixed wall is an
        example, and so is a plate that slides along a fixed one.

        Args:
            fields: The carrier.
            velocities: The wall velocity components, by obstacle ``control_id``.
        """
        immersed, walls = self._split(velocities)
        if immersed:
            assert self.immersed is not None
            self.immersed.apply_prescribed_velocities(immersed)
        if walls:
            self._require_walls("wall-velocity bindings")
            self.slide_walls(fields, walls)

    def apply_geometry_params(
        self,
        fields: Fields,
        *,
        updates: Components,
        velocities: Components | None,
        radius_dots: Mapping[str, float] | None,
    ) -> None:
        """
        Set the geometry parameters of the named obstacles.

        Each obstacle changes by the way it is enforced. A geometry parameter is a
        radius or the corners of a box. *radius_dots* holds the rates of the radii that
        move. A marker obstacle turns a rate into the velocity of its markers.

        Args:
            fields: The carrier.
            updates: The new parameter values, by obstacle ``control_id``.
            velocities: The wall velocities, in cells per step, or ``None`` for none.
            radius_dots: The rates of the radii that move, by obstacle ``control_id``,
                or ``None`` for none.
        """
        immersed, walls = self._split(updates)
        if immersed:
            assert self.immersed is not None
            self.immersed.apply_control_geometry_params(
                updates=immersed, radius_dots=dict(radius_dots or {})
            )
        if walls:
            self._require_walls("geometry bindings of a link-wall obstacle")
            self.move_walls(
                fields,
                centers={},
                params=walls,
                velocities={
                    obstacle: components
                    for obstacle, components in (velocities or {}).items()
                    if obstacle in walls
                },
            )

    def _split(self, values: Components) -> tuple[dict[str, Mapping[str, float]], ...]:
        """
        Split *values* by the way their obstacles are enforced.

        The markers' obstacles come first and the walls' second. A name that is neither
        goes to the walls, which refuse it.

        Args:
            values: The values by obstacle ``control_id``.

        Returns:
            The values of the continuum-IBM obstacles and the values of all other names.
        """
        immersed: dict[str, Mapping[str, float]] = {}
        walls: dict[str, Mapping[str, float]] = {}
        for obstacle_id, components in values.items():
            if self.immersed is not None and self.immersed.find_obstacle(obstacle_id):
                immersed[obstacle_id] = components
            else:
                walls[obstacle_id] = components
        return immersed, walls

    def reset_radius_rates(self) -> None:
        """
        Forget the rates of the radii that a control moved last time.

        A radius that is not driven this step does not move its markers.
        """
        if self.immersed is not None:
            for obstacle in self.immersed.obstacles:
                obstacle.radius_dot = 0.0

    # ------------------------------------------------------- where an obstacle stands

    def poses(self) -> dict[str, ObstaclePose]:
        """
        Return where each obstacle stands, by ``control_id``.

        A checkpoint keeps these poses.

        Returns:
            The pose of each obstacle.
        """
        walls = () if self.walls is None else self.walls.bound_obstacles
        out = {
            obstacle_id_of(bound.geometry, index): bound.pose()
            for index, bound in enumerate(walls)
        }
        if self.immersed is not None:
            out |= {
                obstacle.control_id: obstacle.pose()
                for obstacle in self.immersed.obstacles
            }
        return out

    def restore(self, fields: Fields, poses: Mapping[str, ObstaclePose]) -> None:
        """
        Put the obstacles where a checkpoint had them.

        Args:
            fields: The carrier. It holds the masks that follow the obstacles.
            poses: The checkpoint poses, by obstacle ``control_id``.
        """
        immersed = {
            obstacle_id: pose
            for obstacle_id, pose in poses.items()
            if self.immersed is not None and self.immersed.find_obstacle(obstacle_id)
        }
        walls = {k: v for k, v in poses.items() if k not in immersed}
        if immersed:
            assert self.immersed is not None
            self.immersed.restore(immersed)
        if walls and self.walls is not None:
            self.restore_wall_poses(fields, walls)

    def _require_walls(self, what: str) -> None:
        """Raise ``TypeError`` when a binding needs link walls and the run has none."""
        if self.walls is None:
            raise TypeError(
                f"{what} move link-wall obstacles, and this run has none "
                f"({type(self.solver).__name__})"
            )

    # ------------------------------------------- what a family's walls know how to do

    @abc.abstractmethod
    def move_walls(
        self,
        fields: Fields,
        *,
        centers: Components,
        params: Components,
        velocities: Components,
    ) -> None:
        """
        Move and resize the named link-wall obstacles.

        The method also makes *fields* the gas that the obstacles leave.

        Args:
            fields: The carrier.
            centers: The new center components, by obstacle ``control_id``.
            params: The new geometry parameters, by obstacle ``control_id``.
            velocities: The wall velocities, in cells per step, by obstacle
                ``control_id``.
        """

    @abc.abstractmethod
    def slide_walls(self, fields: Fields, velocities: Components) -> None:
        """
        Set the wall velocities of the named link-wall obstacles.

        Args:
            fields: The carrier.
            velocities: The wall velocity components, by obstacle ``control_id``.
        """

    @abc.abstractmethod
    def restore_wall_poses(
        self, fields: Fields, poses: Mapping[str, ObstaclePose]
    ) -> None:
        """
        Put the link-wall obstacles where a checkpoint had them.

        The walls must exist.

        Args:
            fields: The carrier.
            poses: The checkpoint poses, by obstacle ``control_id``.
        """
