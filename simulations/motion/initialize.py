# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Paint the initial state of the ``motion`` cases and derive their viscosity.

Each case moves a prescribed obstacle through ambient gas at rest. ``projectile_tube``
translates a cylinder through ``runtime_control`` pose bindings.
``cylinder_radius_ramp`` changes a radius through ``geometry.*.params.radius``.
``box_piston`` moves a box face through ``geometry.piston.params.high.x``.

The loader imports this file for the group ``motion``. It is a separate file because
every group registers its own initializers and parameter hooks in
``simulations/<group>/initialize.py``.
"""

from __future__ import annotations

from collections.abc import Sequence

from neurde.api.core import Fields
from neurde.api.initialization import (
    InitializeContext,
    ambient_observables,
    initializer,
    paint_observables,
)
from neurde.api.obstacles import BaseObstacle, Box, Cylinder
from neurde.api.physics import (
    CompressibleFluidsParameters,
    ParametersHookContext,
    apply_freestream_closure,
    with_reference_length,
)
from neurde.api.solvers import KineticSolver


def _find_obstacle[ObstacleT: BaseObstacle](
    obstacles: Sequence[BaseObstacle], kind: type[ObstacleT], *, control_id: str
) -> ObstacleT:
    """
    Return the obstacle of *kind* named by *control_id*, else the first of *kind*.

    A ``control_id`` or a ``name`` that equals *control_id* selects the obstacle.

    Args:
        obstacles: The obstacles to search.
        kind: The obstacle class to look for.
        control_id: The control id or name of the wanted obstacle.

    Returns:
        The matching obstacle, or the first obstacle of *kind* when none matches.

    Raises:
        ValueError: If no obstacle is an instance of *kind*.
    """
    of_kind = [obs for obs in obstacles if isinstance(obs, kind)]
    for obs in of_kind:
        if control_id in (obs.control_id, obs.name):
            return obs
    if of_kind:
        return of_kind[0]
    raise ValueError(
        f"motion case requires a {kind.__name__} with control_id={control_id!r}"
    )


def _find_cylinder(solver: KineticSolver, *, control_id: str) -> Cylinder:
    return _find_obstacle(
        solver.obstacles.case.link_walls, Cylinder, control_id=control_id
    )


def _find_bullet(solver: KineticSolver) -> Cylinder:
    return _find_cylinder(solver, control_id="bullet")


def _quiescent_ambient(solver: KineticSolver, ctx: InitializeContext) -> Fields:
    """Paint the ambient gas at rest, with zero velocity in the link-wall solids."""
    return paint_observables(
        solver,
        ctx,
        ambient_observables(solver, ctx, solid=solver.obstacles.case.link_wall_mask),
    )


@initializer("projectile_tube")
def init_projectile_tube(solver: KineticSolver, ctx: InitializeContext) -> Fields:
    """
    Paint ambient gas at rest around the projectile.

    The projectile is the ``bullet`` cylinder. ``runtime_control`` moves it through its
    pose.

    Args:
        solver: The solver of the run.
        ctx: The initialize context of the case.

    Returns:
        The painted observables: the reference density and temperature, and zero velocity.
    """
    return _quiescent_ambient(solver, ctx)


@initializer("cylinder_radius_ramp")
def init_cylinder_radius_ramp(solver: KineticSolver, ctx: InitializeContext) -> Fields:
    """
    Paint ambient gas at rest around the cylinder whose radius ramps.

    ``runtime_control`` changes the radius through ``geometry.body.params.radius``.

    Args:
        solver: The solver of the run.
        ctx: The initialize context of the case.

    Returns:
        The painted observables: the reference density and temperature, and zero velocity.
    """
    return _quiescent_ambient(solver, ctx)


@initializer("box_piston")
def init_box_piston(solver: KineticSolver, ctx: InitializeContext) -> Fields:
    """
    Paint ambient gas at rest around the piston box.

    ``runtime_control`` moves the right face of the box through
    ``geometry.piston.params.high.x``.

    Args:
        solver: The solver of the run.
        ctx: The initialize context of the case.

    Returns:
        The painted observables: the reference density and temperature, and zero velocity.
    """
    return _quiescent_ambient(solver, ctx)


def _viscosity_from_mach_diameter(
    ctx: ParametersHookContext, *, cylinder: Cylinder, label: str
) -> CompressibleFluidsParameters:
    """
    Close the freestream of a cylinder case with the Reynolds number held fixed.

    The reference length is the cylinder diameter, twice the radius in cells times the
    cell size. The Mach number sets the characteristic speed and the Reynolds number
    sets the viscosity. The function logs the result.

    Args:
        ctx: The parameters hook context of the case.
        cylinder: The cylinder whose diameter is the reference length.
        label: The case name that starts the log line.

    Returns:
        The parameters after the freestream closure.
    """
    length = 2.0 * float(cylinder.radius) * ctx.grid.dx
    closed = apply_freestream_closure(
        with_reference_length(ctx.parameters, length), hold="reynolds"
    )
    if ctx.logger is not None:
        ctx.logger.info(
            "%s: Ma=%.3f u_ref=%.4f D=%.1f Re=%.1f nu=%.5f",
            label,
            float(closed.mach),
            float(closed.reference.velocity),
            length,
            float(closed.reynolds),
            float(closed.kinematic_viscosity),
        )
    return closed


@init_projectile_tube.parameters
def parameters_calculator_projectile_tube(
    ctx: ParametersHookContext,
) -> CompressibleFluidsParameters:
    """
    Derive the viscosity of the projectile case from its Mach and Reynolds numbers.

    The reference length is the diameter of the ``bullet`` cylinder. The hook sets no
    wall velocity and no freestream velocity from the Mach number. The ambient gas stays
    at rest. The wall speed comes from the pose change per time step. The hook raises
    ``ValueError`` when the case has no ``bullet`` cylinder.

    Args:
        ctx: The parameters hook context of the case.

    Returns:
        The parameters after the freestream closure.
    """
    bullet = _find_obstacle(ctx.obstacles.link_walls, Cylinder, control_id="bullet")
    closed = _viscosity_from_mach_diameter(
        ctx, cylinder=bullet, label="projectile_tube"
    )
    if ctx.logger is not None:
        ctx.logger.info("projectile_tube: pose via runtime_control")
    return closed


@init_cylinder_radius_ramp.parameters
def parameters_calculator_cylinder_radius_ramp(
    ctx: ParametersHookContext,
) -> CompressibleFluidsParameters:
    """
    Derive the viscosity of the radius-ramp case from its initial diameter.

    The Mach and Reynolds numbers give the viscosity with the initial diameter of the
    ``body`` cylinder as reference length. ``runtime_control`` then changes the radius
    through ``geometry.body.params.radius``. The ambient gas stays at rest. The cylinder
    has no radial wall velocity, so the acoustics are staircased. The hook raises
    ``ValueError`` when the case has no ``body`` cylinder.

    Args:
        ctx: The parameters hook context of the case.

    Returns:
        The parameters after the freestream closure.
    """
    obstacle = _find_obstacle(ctx.obstacles.link_walls, Cylinder, control_id="body")
    closed = _viscosity_from_mach_diameter(
        ctx, cylinder=obstacle, label="cylinder_radius_ramp"
    )
    if ctx.logger is not None:
        ctx.logger.info(
            "cylinder_radius_ramp: radius via geometry.body.params.radius "
            "(no radial wall velocity — expect staircased acoustics)"
        )
    return closed


@init_box_piston.parameters
def parameters_calculator_box_piston(
    ctx: ParametersHookContext,
) -> CompressibleFluidsParameters:
    """
    Derive the viscosity of the piston case from the piston thickness.

    The reference length is the extent of the ``piston`` box along x, from the Mach and
    Reynolds numbers. The right face moves through ``geometry.piston.params.high.x``,
    and the engine derives the wall velocity from that motion. The hook raises
    ``ValueError`` when the case has no ``piston`` box.

    Args:
        ctx: The parameters hook context of the case.

    Returns:
        The parameters after the freestream closure.
    """
    piston = _find_obstacle(ctx.obstacles.link_walls, Box, control_id="piston")
    low = piston.low
    high = piston.high
    length = float(high[0].item() - low[0].item())
    closed = apply_freestream_closure(
        with_reference_length(ctx.parameters, length), hold="reynolds"
    )
    if ctx.logger is not None:
        ctx.logger.info(
            "box_piston: Ma=%.3f L=%.1f Re=%.1f nu=%.5f "
            "(face via geometry.piston.params.high.x)",
            float(closed.mach),
            length,
            float(closed.reynolds),
            float(closed.kinematic_viscosity),
        )
    return closed
