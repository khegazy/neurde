# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Initial states of the flow-around-objects cases: the freestream past a cylinder.

The cases are ``cylinder``, ``cylinder_mesh``, ``naca0012``, ``naca0012_laminar``,
``cylinder_dugks``, ``cylinder_sl`` and ``cylinder_acoustic``. The decorator of each initializer names the cases
that it paints. Each initializer returns the fields of its case.

The loader reads the initializers of the ``flow_around_objects`` cases from this file.
The cases differ in the solver that steps them and in the physics, so the group keeps
one initializer for each state.
"""

import math

import torch
from neurde.api.core import Fields
from neurde.api.initialization import (
    InitializeContext,
    ambient_observables,
    initializer,
    paint_observables,
)
from neurde.api.obstacles import Cylinder
from neurde.api.physics import (
    ParametersHookContext,
    WeaklyCompressibleParameters,
    apply_freestream_closure,
    freestream_speed,
    obstacle_characteristic_radius,
    with_reference_length,
)
from neurde.api.solvers import KineticSolver
from pydantic import BaseModel


# ---- cylinder ----
@initializer("cylinder", "cylinder_mesh", "naca0012")
def init_cylinder(solver: KineticSolver, ctx: InitializeContext) -> Fields:
    """
    Paint the freestream of the inlet axes, with solid cells at rest.

    The velocity is the freestream speed along each axis that has an inlet. It is zero
    in the cells of the link-wall mask of the obstacles.

    Args:
        solver: The solver that the state is painted for. It gives the physics, the grid
            and the precision.
        ctx: The case facts. They give the inlet axes of the boundary conditions.

    Returns:
        The fields of the initial state.
    """
    return paint_observables(
        solver,
        ctx,
        ambient_observables(
            solver,
            ctx,
            streaming_axes=ctx.boundary_conditions.inlet_axes(),
            solid=solver.obstacles.case.link_wall_mask,
        ),
    )


@initializer("naca0012_laminar")
def init_airfoil_laminar(solver: KineticSolver, ctx: InitializeContext) -> Fields:
    """
    Paint the freestream of a weakly compressible isothermal gas past a resting airfoil.

    The density is the reference density of the physics and the temperature is the one
    that the parameters state. The velocity is the freestream speed along each axis that
    has an inlet. It is zero in the cells of the link-wall mask.

    Args:
        solver: The solver that the state is painted for. It gives the physics, the grid
            and the precision.
        ctx: The case facts. They give the inlet axes of the boundary conditions.

    Returns:
        The fields of the initial state.
    """
    return paint_observables(
        solver,
        ctx,
        ambient_observables(
            solver,
            ctx,
            default=1.0,
            temperature=float(
                solver.physics.physics_parameters.as_mapping()["temperature"]
            ),
            streaming_axes=ctx.boundary_conditions.inlet_axes(),
            solid=solver.obstacles.case.link_wall_mask,
        ),
    )


@initializer("cylinder_dugks", "cylinder_sl")
def init_cylinder_finite_volume(
    solver: KineticSolver, ctx: InitializeContext
) -> Fields:
    """
    Paint the freestream of ``cylinder`` as primitives for the finite-volume solver.

    The state is uniform. The density and the temperature come from the reference of the
    physics, else from the reference of the case. The velocity is the freestream speed
    along x. The pressure is ``density * R_specific * temperature``, with ``R_specific``
    of 1 when the parameters state none. The function does not set the cells inside the
    obstacle at rest.

    Args:
        solver: The solver that the state is painted for. It gives the physics, the grid
            and the precision.
        ctx: The case facts. They give the reference of the case.

    Returns:
        The fields of the initial state.
    """
    ref = solver.physics.physics_parameters.reference.as_mapping()
    yaml_ref = ctx.physics_reference
    density0 = float(ref.get("density", yaml_ref["density"]))
    temperature0 = float(ref.get("temperature", yaml_ref["temperature"]))
    r_specific = float(
        solver.physics.physics_parameters.as_mapping().get("R_specific", 1.0)
    )
    u_inf = float(freestream_speed(solver.physics))

    def observables(x: torch.Tensor, y: torch.Tensor) -> dict[str, torch.Tensor]:
        xx, _yy = torch.meshgrid(x, y, indexing="ij")
        return {
            "density": torch.full_like(xx, density0),
            "velocity": torch.stack(
                (torch.full_like(xx, u_inf), torch.zeros_like(xx)), dim=-1
            ),
            "pressure": torch.full_like(xx, density0 * r_specific * temperature0),
        }

    return paint_observables(solver, ctx, observables)


# Freestream Ma/Re closure runs at compose time (``build_context``).


# Mesh twin of cylinder (same IC / Re setup; solid from assets/cylinder_prism.glb).


# ---- cylinder_acoustic ----
def wake_kick_cells(solver: KineticSolver) -> tuple[slice, slice]:
    """
    Find the cells of the cross-stream kick behind the first cylinder of the case.

    Along x the cells run from one radius to three radii downstream of the centre.
    Along y they run over the cells whose centre is at most half a radius from the centre
    of the cylinder, ends included, so the kick is symmetric about that centre. A cell
    index is the position of its centre, in cells. The slices stop at the lower edge of
    the grid.

    Args:
        solver: The solver. It gives the obstacles of the case.

    Returns:
        The slices along x and y.

    Raises:
        ValueError: If the case has no cylinder with ``enforcement: link_wall``.
    """
    cylinder = next(
        (
            obstacle
            for obstacle in solver.obstacles.case.link_walls
            if isinstance(obstacle, Cylinder)
        ),
        None,
    )
    if cylinder is None:
        raise ValueError("cylinder_acoustic needs a link-wall cylinder to kick behind")
    x, y = cylinder.center[:2].tolist()
    r = cylinder.radius
    return (
        slice(max(math.ceil(x + r), 0), max(math.ceil(x + 3.0 * r), 0)),
        slice(max(math.ceil(y - 0.5 * r), 0), max(math.floor(y + 0.5 * r) + 1, 0)),
    )


@initializer("cylinder_acoustic", "cylinder_oscillating")
def init_cylinder_acoustic(solver: KineticSolver, ctx: InitializeContext) -> Fields:
    """
    Paint the freestream past the cylinder.

    A weakly compressible isothermal fluid also gets a small cross-stream kick behind
    the cylinder, to start the vortex shedding sooner. The kick adds ``0.01`` times the
    freestream speed to the velocity along y. It covers the cells from one radius to
    three radii downstream of the centre of the cylinder along x. Along y it covers the
    cells within half a radius of the centre, ends included. The kick lands before the
    solid is set at rest, so a cell of the kick inside the obstacle is at rest. A thermal
    fluid gets no kick. Its cells inside the obstacle are at rest. An isothermal case
    needs a cylinder with ``enforcement: link_wall``.

    Args:
        solver: The solver that the state is painted for. It gives the physics, the grid,
            the precision and the cylinder.
        ctx: The case facts. They give the physics type and the inlet axes.

    Returns:
        The fields of the initial state.
    """
    isothermal = ctx.physics.type == "weakly_compressible_isothermal_fluids"
    solid = solver.obstacles.case.link_wall_mask
    kick = wake_kick_cells(solver) if isothermal else None
    ambient = ambient_observables(
        solver,
        ctx,
        default=1.0 if isothermal else None,
        temperature=(
            float(solver.physics.physics_parameters.as_mapping()["temperature"])
            if isothermal
            else None
        ),
        streaming_axes=ctx.boundary_conditions.inlet_axes(),
        solid=None if isothermal else solid,
    )

    def observables(*cell_centres: torch.Tensor) -> dict[str, torch.Tensor]:
        state = ambient(*cell_centres)
        if kick is not None:
            # The kick lands before the solid is zeroed, so a cell of it inside the
            # obstacle is at rest.
            state["velocity"][*kick, 1] += 0.01 * freestream_speed(solver.physics)
            if solid is not None:
                state["velocity"][solid] = 0.0
        return state

    return paint_observables(solver, ctx, observables)


@init_cylinder_acoustic.parameters
def parameters_calculator_cylinder_acoustic(
    ctx: ParametersHookContext,
) -> BaseModel | None:
    """
    Set the Reynolds length of the thermal case to the cylinder diameter.

    A weakly compressible isothermal case needs no change. The hook logs its Mach and
    Reynolds numbers and returns ``None``. For a thermal case, the hook takes the radius
    of the first link-wall obstacle. It sets the reference length to the diameter and
    closes the freestream with the Reynolds number held. It logs the result.

    Args:
        ctx: The hook context. It gives the physics type, the parameters, the obstacles,
            the grid and the log.

    Returns:
        The closed parameters for a thermal case, or ``None`` for an isothermal case.

    Raises:
        ValueError: If a thermal case has no link-wall obstacle.
    """
    if ctx.physics_type == "weakly_compressible_isothermal_fluids":
        if ctx.logger is not None:
            ctx.logger.info("Isothermal solver initialized")
            parameters = ctx.parameters_as(WeaklyCompressibleParameters)
            ctx.logger.info("  mach = %s", parameters.mach)
            ctx.logger.info("  reynolds (domain) = %s", parameters.reynolds)
        return None

    if not ctx.obstacles.link_walls:
        raise ValueError("cylinder_acoustic requires an obstacle for Re length")
    radius = obstacle_characteristic_radius(ctx.obstacles.link_walls[0], ctx.grid.dx)
    closed = apply_freestream_closure(
        with_reference_length(ctx.parameters, 2.0 * radius),
        hold="reynolds",
    )
    if ctx.logger is not None:
        ctx.logger.info("Thermal Case 12 setup:")
        ctx.logger.info("  reference.velocity = %.4f", float(closed.reference.velocity))
        ctx.logger.info("  mach = %s", closed.mach)
        ctx.logger.info("  reynolds = %s", closed.reynolds)
        ctx.logger.info("  nu = %.6f", float(closed.dynamic_viscosity))
    return closed
