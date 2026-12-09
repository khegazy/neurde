# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Consumers that apply binding patches to the solver and its obstacles.

Each function drives one kind of value and records what it drove on the fields carrier,
so the rollout holds the values that shaped it.

This file is separate from ``apply_plan.py`` because that file decides the order and the
units and these functions write the state. The solver and the forcing law own the
mutation, and this file holds only the calls into them.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from neurde.fields import Fields
from neurde.normalization.units_norm import convert_mapping
from neurde.obstacles.identity import (
    obstacle_output_key,
)
from neurde.runtime.control.targets import (
    ForcingParamTarget,
)
from neurde.solver.base.obstacles import Obstacles

if TYPE_CHECKING:
    from neurde.solver.base import BaseSolver


def _obstacles_of(solver: BaseSolver) -> Obstacles[Any, Any]:
    """The obstacles ``solver`` steps, or a ``TypeError`` if it has none."""
    obstacles = solver.obstacles
    if obstacles is None:
        raise TypeError(
            "obstacle pose / geometry bindings need a solver with obstacles; "
            f"{type(solver).__name__} has none"
        )
    return obstacles


def apply_obstacle_poses(
    solver: BaseSolver,
    fields: Fields,
    *,
    updates: dict[str, dict[str, float]],
    velocities: dict[str, dict[str, float]] | None = None,
) -> None:
    """
    Move link-wall obstacles to new centres.

    A solver with no obstacles raises a ``TypeError``.

    Args:
        solver: The solver that owns the obstacles.
        fields: The carrier that holds the obstacle masks.
        updates: New centre of each obstacle, in cells, by obstacle id and axis name.
        velocities: Wall velocity of each obstacle, in cells per step, by obstacle id
            and axis name. ``None`` leaves the walls at rest.
    """
    _obstacles_of(solver).apply_poses(fields, centers=updates, velocities=velocities)


def apply_wall_velocities(
    solver: BaseSolver, fields: Fields, velocities: dict[str, dict[str, float]]
) -> None:
    """
    Set the wall velocity of the named obstacles without moving them.

    A lid that slides along a fixed wall is an example. A solver with no obstacles
    raises a ``TypeError``.

    Args:
        solver: The solver that owns the obstacles.
        fields: The carrier that holds the obstacle masks.
        velocities: Wall velocity of each obstacle, in cells per step, by obstacle id
            and axis name.
    """
    _obstacles_of(solver).apply_wall_velocities(fields, velocities)


def in_solver_frame(solver: BaseSolver, key: str, value: float) -> float:
    """
    Convert a driven value to the units that the solver computes in now.

    A track is authored in the case's units. Inside the bracket of a rollout the
    solver computes in lattice units. There the function converts the value by the
    factor that the unit table declares for ``key``. Outside the bracket the driven
    object is in the case's units too, so the function returns the value unchanged. The
    carrier is written with the converted value, so the case's units come back out of it
    on the way to disk.

    Args:
        solver: The solver whose context says which units apply.
        key: The recorded name of the driven variable.
        value: The driven value in the case's units.

    Returns:
        The value in the units the solver computes in now.
    """
    context = solver.context
    if not context.in_solver_units:
        return value
    return convert_mapping({key: value}, context.units)[key]


def apply_forcing_params(
    solver: BaseSolver, fields: Fields, updates: dict[ForcingParamTarget, float]
) -> None:
    """
    Drive the knobs of the configured forcing law, and record what was driven.

    The value goes on ``fields.forcing`` as well as into the law. A drive that is not on
    disk cannot be checked against the rollout it produced. A knob of one source is
    recorded under the name of that source, such as ``src_gain``. The law raises if it
    has no buffer for the knob.

    Args:
        solver: The solver that holds the forcing law.
        fields: The carrier that records the driven values.
        updates: Driven value of each knob, in the case's units, by target.

    Raises:
        KeyError: If the solver has no forcing law.
    """
    law = getattr(solver, "forcing_term", None)
    if law is None:
        raise KeyError(
            "a forcing.params binding needs a configured forcing law; the run has none"
        )
    for target, value in updates.items():
        converted = in_solver_frame(solver, target.key, value)
        law.set_driven(target.param, converted, source=target.source, axis=target.axis)
        fields.forcing[target.key] = converted


def apply_boundary_faces(
    solver: BaseSolver,
    fields: Fields,
    updates: dict[tuple[str, str], dict[str, float]],
) -> None:
    """
    Drive one domain face at a time, and record what was driven.

    The key on disk is ``<axis>_<side>_<param>`` with the component folded in. So
    ``boundary.x.low.velocity.y`` is recorded as ``x_low_velocity_y``. A dotted name
    would be a nested group, and nothing else in the layout has one.

    Args:
        solver: The solver that holds the boundary conditions.
        fields: The carrier that records the driven values.
        updates: Driven value of each face parameter, in the case's units, by
            ``(axis, side)`` and then by flat parameter name.

    Raises:
        KeyError: If the solver has no lattice Boltzmann boundary condition to drive. A
            finite-volume run holds its faces as frozen configuration.
    """
    condition = getattr(solver, "boundary_conditions", None)
    if condition is None:
        raise KeyError(
            "a boundary.<axis>.<side> binding needs a Lattice Boltzmann domain "
            "boundary condition to drive. A finite-volume run holds its faces "
            "as frozen configuration on `BoundaryState`, which the step reads "
            "and never writes, so there is nothing to override yet -- see "
            "docs/notes/decisions/driving_a_finite_volume_face.md"
        )
    for (axis, side), params in updates.items():
        for param, value in params.items():
            key = f"{axis}_{side}_{param}".replace(".", "_")
            converted = in_solver_frame(solver, key, value)
            condition.set_driven(axis, side, param, converted)
            fields.boundary[key] = converted


def apply_geometry_params(
    solver: BaseSolver,
    fields: Fields,
    *,
    updates: dict[str, dict[str, float]],
    velocities: dict[str, dict[str, float]] | None = None,
    radius_dots: dict[str, float] | None = None,
) -> None:
    """
    Apply the parametric updates of each geometry.

    Each obstacle moves the way it is enforced (:class:`Obstacles`). The scalar that a
    track drove goes on the carrier, as a driven face value does. A drive that is not on
    disk cannot be checked against the rollout it produced. A vector parameter, such as
    a corner, is not recorded. A solver with no obstacles raises a ``TypeError``.

    Args:
        solver: The solver that owns the obstacles.
        fields: The carrier that records the driven scalars.
        updates: Driven parameters in cells, by geometry id and flat parameter name.
        velocities: Wall velocity of each obstacle, in cells per step, by obstacle id
            and axis name.
        radius_dots: Rate of each driven radius, in cells per step, by geometry id.
    """
    if not updates:
        return

    for geometry_id, params in updates.items():
        for param, value in params.items():
            if "." in param:
                continue
            fields.obstacles[obstacle_output_key(geometry_id, param)] = value

    _obstacles_of(solver).apply_geometry_params(
        fields, updates=updates, velocities=velocities, radius_dots=radius_dots
    )
