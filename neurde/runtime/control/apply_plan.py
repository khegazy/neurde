# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Apply a :class:`~neurde.runtime.control.compiled.BindingApplyPlan` to the solver.

The apply step converts the plan from the case's units to cells and cells per step. It
then calls the consumers that write each kind of driven value.

This file is separate from ``compiled.py`` because evaluating bindings needs no
solver, and from ``consumers.py`` because the unit conversion runs once for every
consumer. ``engine.py`` is the only importer in the package.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from neurde.fields import Fields
from neurde.obstacles.geometry import POSITION_DECIMALS
from neurde.runtime.control.compiled import BindingApplyPlan
from neurde.runtime.control.consumers import (
    apply_boundary_faces,
    apply_forcing_params,
    apply_geometry_params,
    apply_obstacle_poses,
    apply_wall_velocities,
)
from neurde.units.dimension import VELOCITY
from neurde.units.quantities import quantity_factor

if TYPE_CHECKING:
    from neurde.solver.base import BaseSolver


def obstacles_in_cells(solver: BaseSolver, plan: BindingApplyPlan) -> BindingApplyPlan:
    """
    Return a plan with its obstacle values in cells and cells per step.

    A track is authored, and a wall velocity derived from it, in the case's units. An
    obstacle's geometry is on the cell grid, whatever the unit system. So this function
    divides a driven centre, radius or corner by the length of one cell in the case's
    units. That length is the authored grid's cell size. On a lattice Boltzmann grid it
    is the lattice length ``C_x``. On a finite-volume grid of a case in lattice units it
    is not 1.

    A driven centre is a position from the corner of the box, and the cell index grid
    has cell ``j`` at ``j``. So this function also subtracts half a cell from a driven
    centre.

    A driven velocity is divided by the velocity that the solver measures in the
    case's units. That is one cell per step on a lattice and the solver's lattice
    velocity on a finite-volume grid. The same factor converts the radius rates. The
    carrier is written with the converted value and converts it back on the way to disk.

    Args:
        solver: The solver whose context gives the case grid and the unit
            conversion.
        plan: The plan with obstacle values in the case's units.

    Returns:
        A new plan with the obstacle centres, velocities, geometry parameters and radius
        rates converted. ``plan`` is unchanged, and its other fields carry over.
    """
    context = solver.context
    D = context.grid.D
    length = context.grid.case.dx
    velocity = quantity_factor(VELOCITY, context.units.conversion, D)

    def per_obstacle(
        values: dict[str, dict[str, float]], factor: float
    ) -> dict[str, dict[str, float]]:
        return {
            obstacle: {name: value / factor for name, value in components.items()}
            for obstacle, components in values.items()
        }

    centers = {
        obstacle: {
            name: round(value / length - 0.5, POSITION_DECIMALS)
            for name, value in components.items()
        }
        for obstacle, components in plan.obstacle_centers.items()
    }

    return replace(
        plan,
        # A driven centre is a position: from the corner of the box, as a case states
        # one, so half a cell on the cell index grid the geometry is built on.
        obstacle_centers=centers,
        obstacle_velocities=per_obstacle(plan.obstacle_velocities, velocity),
        wall_velocities_only=per_obstacle(plan.wall_velocities_only, velocity),
        geometry_params=per_obstacle(plan.geometry_params, length),
        geometry_wall_vels=per_obstacle(plan.geometry_wall_vels, velocity),
        geometry_radius_dots={
            obstacle: rate / velocity
            for obstacle, rate in plan.geometry_radius_dots.items()
        },
    )


def apply_binding_plan(
    solver: BaseSolver,
    fields: Fields | None,
    plan: BindingApplyPlan,
) -> None:
    """
    Apply a compiled binding plan to the solver and the fields carrier.

    The function converts obstacle values to cells first. It then drives forcing knobs
    and boundary faces, then obstacle poses, then geometry parameters. If the plan
    drives no centre, it sets wall velocities in place of poses. An obstacle that a
    centre and a radius drive together gets one wall velocity, so neither drive undoes
    the other.

    Args:
        solver: The solver to mutate.
        fields: The carrier on which the consumers record driven values. It can be
            ``None`` only when the plan drives nothing that needs it.
        plan: The plan for one accepted step, in the case's units.

    Raises:
        TypeError: If the plan drives an obstacle and the solver has no obstacles.
    """
    plan = obstacles_in_cells(solver, plan)

    if plan.forcing_params:
        assert fields is not None
        apply_forcing_params(solver, fields, plan.forcing_params)

    if plan.boundary_faces:
        assert fields is not None
        apply_boundary_faces(solver, fields, plan.boundary_faces)

    obstacles = solver.obstacles
    if obstacles is None:
        if plan.obstacle_centers or plan.wall_velocities_only or plan.geometry_params:
            raise TypeError(
                "obstacle pose / geometry bindings need a solver with obstacles; "
                f"{type(solver).__name__} has none"
            )
        return
    obstacles.reset_radius_rates()
    # One wall velocity for an obstacle a step drives, whichever of its drives states it:
    # a centre and a radius driven together must not undo each other's.
    velocities = {
        obstacle: {
            **plan.obstacle_velocities.get(obstacle, {}),
            **plan.geometry_wall_vels.get(obstacle, {}),
        }
        for obstacle in {*plan.obstacle_velocities, *plan.geometry_wall_vels}
    }

    if plan.obstacle_centers:
        assert fields is not None
        apply_obstacle_poses(
            solver,
            fields,
            updates=plan.obstacle_centers,
            velocities=velocities or None,
        )
    elif plan.wall_velocities_only:
        assert fields is not None
        apply_wall_velocities(solver, fields, plan.wall_velocities_only)

    if plan.geometry_params:
        assert fields is not None
        apply_geometry_params(
            solver,
            fields,
            updates=plan.geometry_params,
            velocities=velocities or None,
            radius_dots=plan.geometry_radius_dots or None,
        )
