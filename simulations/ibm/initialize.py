# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Paint the initial state of the continuum-IBM cases and derive their parameters.

The cases use the continuum immersed boundary method (Peskin and Guo). The cases are:

- ``cylinder_stationary``: freestream past a stationary IBM cylinder with ``u_d = 0``.
- ``cylinder_finite_volume``: finite-volume solver freestream past an IBM cylinder with ``t_passive`` thermal.
- ``cylinder_link_wall``: the same freestream, grid and boundary conditions, with a
  halfway bounce-back solid.
- ``cylinder_ma2``: [@Lerogeron2025, Case 3], an adiabatic cylinder at Ma = 2 and Re = 300.
- ``cylinder_mesh``: a 2D Mesh continuum IBM (extruded-disk GLB).
- ``cylinder_expand``: an expanding Cylinder, with ``geometry.params.radius`` and
  ``R_dot n_hat``.
- ``sphere``: a 3D analytic Sphere continuum IBM (D3Q27).
- ``sphere_link_wall``: the matched link-wall Bouzidi Sphere baseline.
- ``thermal_couette``: a double Couette flow with a ``hybrid_neumann`` bottom plate and
  an isothermal top plate.
- ``thermal_couette_link_wall``: the matched halfway bounce-back twin, which isolates
  the dual populations.
- ``thermal_conduction``: ``U = 0`` between two isothermal plates, a unit test with
  linear temperature.

Run a case with the simulate app, for example::

    python -m neurde.apps.simulate case=ibm/cylinder_stationary

The two unit tests ``thermal_couette_link_wall`` and ``thermal_conduction`` run with the
verify app. Add ``task.protocol=hold_analytic`` and ``task.steps=1000``::

    python -m neurde.apps.verify case=ibm/thermal_couette_link_wall
    python -m neurde.apps.verify case=ibm/thermal_conduction

The loader imports this file for the group ``ibm``. ``verify.py`` also imports its plate
helpers, so the Couette geometry has one definition for the initial state and for the
verification.
"""

from __future__ import annotations

from weakref import WeakKeyDictionary

import torch
from neurde.api.core import Fields
from neurde.api.initialization import (
    InitializeContext,
    InitializeResult,
    ambient_observables,
    initializer,
    paint_observables,
)
from neurde.api.obstacles import BaseObstacle, Box, ContinuumIBMObstacle
from neurde.api.physics import (
    CompressibleFluidsParameters,
    ParametersHookContext,
    apply_freestream_closure,
    freestream_speed,
    obstacle_characteristic_radius,
    with_reference_length,
)
from neurde.api.solvers import KineticSolver
from pydantic import BaseModel


def _device_dtype(ctx: ParametersHookContext) -> tuple[torch.device, torch.dtype]:
    device = ctx.device if ctx.device is not None else torch.device("cpu")
    dtype = ctx.dtype if ctx.dtype is not None else torch.float64
    return device, dtype


def _ambient_observables(
    solver: KineticSolver, ctx: InitializeContext
) -> tuple[float, float]:
    """
    Return the reference density and temperature of the case.

    The reference of the physics wins, then the one in the case file, then 1.

    Args:
        solver: The solver of the run.
        ctx: The initialize context of the case.

    Returns:
        The density and the temperature.
    """
    ref = solver.physics.physics_parameters.reference.as_mapping()
    yaml_ref = ctx.physics_reference
    density = float(ref.get("density", yaml_ref.get("density", 1.0)))
    temperature = float(ref.get("temperature", yaml_ref.get("temperature", 1.0)))
    return density, temperature


def _find_ibm_obstacle_ctx(
    ctx: ParametersHookContext, *, control_id: str
) -> ContinuumIBMObstacle:
    if not ctx.obstacles.continuum_ibm:
        raise ValueError(
            f"ibm case requires continuum_ibm obstacles with control_id={control_id!r}"
        )
    for obstacle in ctx.obstacles.continuum_ibm:
        if str(obstacle.control_id) == control_id:
            return obstacle
    raise ValueError(
        f"ibm case requires continuum IBM obstacle control_id={control_id!r}; "
        f"got {[b.control_id for b in ctx.obstacles.continuum_ibm]}"
    )


def _find_ibm_obstacle(
    solver: KineticSolver, *, control_id: str
) -> ContinuumIBMObstacle:
    """
    Return the continuum IBM obstacle with the given control id.

    Compose-time hooks see the obstacles on ``ctx.obstacles.continuum_ibm``. The solver
    steps the same objects through ``solver.obstacles``.

    Args:
        solver: The solver of the run.
        control_id: The control id of the wanted obstacle.

    Returns:
        The obstacle.

    Raises:
        ValueError: If the case has no continuum IBM obstacle with that control id.
    """
    obstacles = solver.obstacles.case.continuum_ibm
    if not obstacles:
        raise ValueError(
            f"ibm case requires continuum_ibm obstacles with control_id={control_id!r}"
        )
    for obstacle in obstacles:
        if str(obstacle.control_id) == control_id:
            return obstacle
    raise ValueError(
        f"ibm case requires continuum IBM obstacle control_id={control_id!r}; "
        f"got {[b.control_id for b in obstacles]}"
    )


def _couette_plate_geometry_ctx(
    ctx: ParametersHookContext, *, control_id: str
) -> Plate:
    try:
        return _find_ibm_obstacle_ctx(ctx, control_id=control_id)
    except ValueError:
        pass
    for geom in ctx.obstacles.link_walls:
        if geom.control_id == control_id:
            return geom
    raise ValueError(
        f"Couette case requires plate control_id={control_id!r} on IBM obstacles or obstacles"
    )


def _couette_plate_geometry(solver: KineticSolver, *, control_id: str) -> Plate:
    """
    Return a Couette plate of a continuum-IBM case or of its link-wall twin.

    The result is an IBM obstacle or a link-wall ``Box``. An IBM obstacle exposes the
    ``Box`` as ``.geometry`` and a ``.wall_velocity``. Both give ``low``, ``high`` and
    ``mask``, directly or through ``.geometry``.

    Args:
        solver: The solver of the run.
        control_id: The control id of the plate, ``bottom`` or ``top``.

    Returns:
        The IBM obstacle if there is one with that control id, else the link-wall
        obstacle.

    Raises:
        ValueError: If neither kind of obstacle has that control id.
    """
    # Continuum IBM path.
    try:
        return _find_ibm_obstacle(solver, control_id=control_id)
    except ValueError:
        pass

    for geom in solver.obstacles.case.link_walls:
        if geom.control_id == control_id:
            return geom
    raise ValueError(
        f"Couette plate control_id={control_id!r} not found on "
        f"continuum_ibm obstacles or link_wall obstacles"
    )


def _plate_box(plate: Plate) -> Box:
    """Return the ``Box`` of an IBM plate or of a link-wall plate."""
    geom = plate.geometry if isinstance(plate, ContinuumIBMObstacle) else plate
    if not isinstance(geom, Box):
        raise ValueError(f"Couette plate must be a Box, got {type(geom).__name__}")
    return geom


# A Couette plate: a continuum-IBM obstacle, or the Box of a link-wall twin.
Plate = ContinuumIBMObstacle | BaseObstacle


def couette_gap(bottom: Plate, top: Plate) -> tuple[float, float]:
    """
    Return the channel faces of a Couette gap.

    The faces sit halfway outside the inclusive plate boxes, in cell units with the
    centre of cell ``j`` at ``j``.

    Args:
        bottom: The bottom plate.
        top: The top plate.

    Returns:
        The y position of the bottom face and of the top face.
    """
    return (
        float(_plate_box(bottom).high[1].item()) + 0.5,
        float(_plate_box(top).low[1].item()) - 0.5,
    )


def _plate_wall_temperature(plate: Plate) -> float | None:
    """Return the wall temperature that a plate states, or ``None``."""
    if not isinstance(plate, ContinuumIBMObstacle):
        return None
    if plate.ibm.wall_temperature is not None:
        return float(plate.ibm.wall_temperature)
    prescribed = plate.prescribed_temperature
    return None if prescribed is None else float(prescribed)


def conduction_wall_temperatures(
    bottom: Plate, top: Plate
) -> tuple[float, float] | None:
    """
    Return the wall temperatures of two plates when both are isothermal walls.

    Args:
        bottom: The bottom plate.
        top: The top plate.

    Returns:
        ``(T_bottom, T_top)``, or ``None`` if either plate states no wall temperature.
    """
    t_bot = _plate_wall_temperature(bottom)
    t_top = _plate_wall_temperature(top)
    if t_bot is None or t_top is None:
        return None
    return t_bot, t_top


# Link-wall Couette plate -> its wall speed in the case's units, applied once the walls
# exist.
_LINK_WALL_COUETTE_VELOCITY: WeakKeyDictionary[BaseObstacle, tuple[float, ...]] = (
    WeakKeyDictionary()
)


def _set_plate_velocity(plate: Plate, u: tuple[float, ...]) -> None:
    """
    State the ``u_d`` of a plate, in the case's units.

    An IBM plate keeps it for the manager, which converts it when it sets the plate up.
    The speed of a link-wall plate waits for the walls the solver builds.

    Args:
        plate: The plate.
        u: The velocity of the plate, one entry per axis, in the case's units.
    """
    if isinstance(plate, ContinuumIBMObstacle):
        plate.stated_wall_velocity = u
        return
    # Do not set wall_velocity (that translates the solid).
    _LINK_WALL_COUETTE_VELOCITY[plate] = u


def _wire_link_wall_couette_velocities(solver: KineticSolver) -> None:
    """Copy the stashed speeds onto the link walls and enable the Ladd term."""
    mgr = solver.obstacles.walls
    if mgr is None:
        return
    for bound in mgr.bound_obstacles:
        geom = bound.geometry
        u = _LINK_WALL_COUETTE_VELOCITY.get(geom)
        if u is None:
            continue
        u_w = torch.stack([solver.scalar_to("velocity", v) for v in u])
        bound.wall_velocity = u_w
        thermal = bound.thermal
        if thermal is not None and hasattr(thermal, "wall_velocity"):
            thermal.wall_velocity = u_w
        if bound.momentum is not None and hasattr(
            bound.momentum, "apply_ladd_correction"
        ):
            bound.momentum.apply_ladd_correction = True


def _find_ibm_cylinder(
    solver: KineticSolver, *, control_id: str = "body"
) -> ContinuumIBMObstacle:
    obstacle = _find_ibm_obstacle(solver, control_id=control_id)
    if type(obstacle.geometry).__name__ != "Cylinder":
        raise ValueError(
            f"expected Cylinder for control_id={control_id!r}, "
            f"got {type(obstacle.geometry).__name__}"
        )
    return obstacle


def _init_freestream_cylinder(
    solver: KineticSolver, ctx: InitializeContext, *, zero_obstacle_velocity: bool
) -> Fields:
    """Paint the freestream of the IBM cylinders and of their link-wall baselines."""
    solid = solver.obstacles.case.link_wall_mask if zero_obstacle_velocity else None
    return paint_observables(
        solver,
        ctx,
        ambient_observables(solver, ctx, default=1.0, streaming_axes=(0,), solid=solid),
    )


@initializer("cylinder_stationary")
def init_cylinder_stationary(solver: KineticSolver, ctx: InitializeContext) -> Fields:
    """
    Paint a uniform freestream past a stationary continuum-IBM cylinder.

    The cylinder has ``u_d = 0``.

    Args:
        solver: The solver of the run.
        ctx: The initialize context of the case.

    Returns:
        The painted observables of the initial state.
    """
    return _init_freestream_cylinder(solver, ctx, zero_obstacle_velocity=False)


@initializer("cylinder_finite_volume")
def init_cylinder_finite_volume(
    solver: KineticSolver, ctx: InitializeContext
) -> Fields:
    """
    Paint the finite-volume freestream of ``cylinder_finite_volume``.

    The case is an IBM cylinder with ``t_passive`` thermal. The state is uniform: the
    reference density, the freestream speed along x and the pressure
    ``density * R_specific * temperature``. ``R_specific`` is 1 when the physics states
    none. The state is 2D.

    Args:
        solver: The solver of the run.
        ctx: The initialize context of the case.

    Returns:
        The painted observables: density, velocity and pressure.
    """
    density0, temperature0 = _ambient_observables(solver, ctx)
    u_inf = float(freestream_speed(solver.physics))
    r_specific = float(
        solver.physics.physics_parameters.as_mapping().get("R_specific", 1.0)
    )
    pressure0 = density0 * r_specific * temperature0

    def observables(x: torch.Tensor, y: torch.Tensor) -> dict[str, torch.Tensor]:
        xx, _yy = torch.meshgrid(x, y, indexing="ij")
        return {
            "density": torch.full_like(xx, density0),
            "velocity": torch.stack(
                (torch.full_like(xx, u_inf), torch.zeros_like(xx)), dim=-1
            ),
            "pressure": torch.full_like(xx, pressure0),
        }

    return paint_observables(solver, ctx, observables)


@initializer("cylinder_ma2")
def init_cylinder_ma2(solver: KineticSolver, ctx: InitializeContext) -> Fields:
    """
    Paint the freestream past the adiabatic cylinder of [@Lerogeron2025, Case 3].

    Args:
        solver: The solver of the run.
        ctx: The initialize context of the case.

    Returns:
        The painted observables of the initial state.
    """
    return _init_freestream_cylinder(solver, ctx, zero_obstacle_velocity=False)


@initializer("cylinder_link_wall")
def init_cylinder_link_wall(solver: KineticSolver, ctx: InitializeContext) -> Fields:
    """
    Paint the matched freestream with zero velocity inside the solid cylinder.

    The cylinder is the link-wall mask.

    Args:
        solver: The solver of the run.
        ctx: The initialize context of the case.

    Returns:
        The painted observables of the initial state.
    """
    return _init_freestream_cylinder(solver, ctx, zero_obstacle_velocity=True)


@initializer("cylinder_mesh")
def init_cylinder_mesh(solver: KineticSolver, ctx: InitializeContext) -> Fields:
    """
    Paint the freestream past a 2D Mesh continuum-IBM cylinder.

    The case is the twin of ``flow_around_objects/cylinder_mesh``.

    Args:
        solver: The solver of the run.
        ctx: The initialize context of the case.

    Returns:
        The painted observables of the initial state.
    """
    return _init_freestream_cylinder(solver, ctx, zero_obstacle_velocity=False)


@initializer("cylinder_expand")
def init_cylinder_expand(solver: KineticSolver, ctx: InitializeContext) -> Fields:
    """
    Paint a uniform freestream around an expanding continuum-IBM cylinder.

    The state is the one of ``cylinder_stationary``. The freestream speed along x is the
    speed that the physics states.

    Args:
        solver: The solver of the run.
        ctx: The initialize context of the case.

    Returns:
        The painted observables of the initial state.
    """
    return _init_freestream_cylinder(solver, ctx, zero_obstacle_velocity=False)


@initializer("sphere")
def init_sphere(solver: KineticSolver, ctx: InitializeContext) -> Fields:
    """
    Paint a uniform freestream past an analytic Sphere with continuum IBM.

    The velocity is zero in the cells of the continuum IBM mask.

    Args:
        solver: The solver of the run.
        ctx: The initialize context of the case.

    Returns:
        The painted observables of the initial state.
    """
    return _init_freestream_sphere_3d(solver, ctx, zero_obstacle_velocity=False)


@initializer("sphere_link_wall")
def init_sphere_link_wall(solver: KineticSolver, ctx: InitializeContext) -> Fields:
    """
    Paint the matched freestream with zero velocity inside the Sphere.

    The Sphere is the link-wall mask.

    Args:
        solver: The solver of the run.
        ctx: The initialize context of the case.

    Returns:
        The painted observables of the initial state.
    """
    return _init_freestream_sphere_3d(solver, ctx, zero_obstacle_velocity=True)


def _init_freestream_sphere_3d(
    solver: KineticSolver,
    ctx: InitializeContext,
    *,
    zero_obstacle_velocity: bool = False,
) -> Fields:
    """Paint the freestream of the 3D Sphere cases with the matching solid mask."""
    obstacles = solver.obstacles.case
    solid = (
        obstacles.link_wall_mask
        if zero_obstacle_velocity
        else obstacles.continuum_ibm_mask
    )
    stated = solver.physics.physics_parameters.as_mapping().get("temperature")
    stated_temperature = None if stated is None else float(stated)
    return paint_observables(
        solver,
        ctx,
        ambient_observables(
            solver,
            ctx,
            default=1.0,
            temperature=stated_temperature,
            streaming_axes=(0,),
            solid=solid,
        ),
    )


@initializer("thermal_couette")
def init_thermal_couette(solver: KineticSolver, ctx: InitializeContext) -> Fields:
    """
    Paint linear Couette shear in both gaps of a periodic double Couette flow.

    The case has two immersed plates and a fully periodic domain, in the manner of
    [@Lerogeron2025]. The main gap lies between the channel faces. The wrap-around outer gap
    lies between the outer faces. Each gap gets a linear profile from the bottom wall
    speed ``0`` to the top wall speed ``U``. Solid cells take the wall velocity of their
    plate. The function also copies the stashed wall speeds onto the link walls of a
    link-wall twin.

    A single clamp outside the main gap leaves a jump of ``U`` across the periodic ``y``
    seam. That jump seeds an unstable sheet at once. The profile of the wrap-around gap
    avoids it. The state is 2D.

    Args:
        solver: The solver of the run.
        ctx: The initialize context of the case.

    Returns:
        The painted observables: reference density and temperature, and the velocity along x.
    """
    _wire_link_wall_couette_velocities(solver)
    discretization = ctx.discretization
    spatial_grid = discretization.spatial.require_grid()
    device = solver.numeric.device
    dtype = solver.numeric.dtype
    density0, temperature0 = _ambient_observables(solver, ctx)
    nx, ny = int(spatial_grid[0]), int(spatial_grid[1])

    bottom = _plate_box(_couette_plate_geometry(solver, control_id="bottom"))
    top = _plate_box(_couette_plate_geometry(solver, control_id="top"))
    # Channel-facing and outer face midlines (halfway outside inclusive solid).
    y_bot_ch = float(bottom.high[1].item()) + 0.5
    y_bot_out = float(bottom.low[1].item()) - 0.5
    y_top_ch = float(top.low[1].item()) - 0.5
    y_top_out = float(top.high[1].item()) + 0.5
    u_top = float(freestream_speed(solver.physics))
    gap_main = max(y_top_ch - y_bot_ch, 1e-6)
    gap_outer = max((float(ny) - y_top_out) + y_bot_out, 1e-6)

    bot_mask = bottom.mask.to(device=device)
    top_mask = top.mask.to(device=device)
    # Per-y fluid classification (plates span full x).
    u_y = torch.zeros(ny, dtype=dtype, device=device)
    for j in range(ny):
        y = float(j)
        if bool(bot_mask[0, j]):  # any x; mask is (nx, ny)
            u_y[j] = 0.0
        elif bool(top_mask[0, j]):
            u_y[j] = u_top
        elif y_bot_ch <= y <= y_top_ch:
            u_y[j] = u_top * (y - y_bot_ch) / gap_main
        else:
            # Arc length from top outer face along +y, with wrap.
            if y >= y_top_out:
                arc = y - y_top_out
            else:
                arc = y + (float(ny) - y_top_out)
            frac = min(max(arc / gap_outer, 0.0), 1.0)
            u_y[j] = u_top * (1.0 - frac)

    def observables(*_: torch.Tensor) -> dict[str, torch.Tensor | float]:
        along_x = u_y.expand(nx, ny)
        return {
            "density": density0,
            "velocity": torch.stack([along_x, torch.zeros_like(along_x)], dim=-1),
            "temperature": temperature0,
        }

    return paint_observables(solver, ctx, observables)


@initializer("thermal_couette_link_wall")
def init_thermal_couette_link_wall(
    solver: KineticSolver, ctx: InitializeContext
) -> InitializeResult:
    """
    Paint the link-wall twin of ``thermal_couette``, with no continuum IBM.

    The plates are link walls. The twin isolates the dual populations. Its state is the
    one of ``init_thermal_couette``.

    Args:
        solver: The solver of the run.
        ctx: The initialize context of the case.

    Returns:
        The initialize result of ``init_thermal_couette``.
    """
    return init_thermal_couette(solver, ctx)


@initializer("thermal_conduction")
def init_thermal_conduction(solver: KineticSolver, ctx: InitializeContext) -> Fields:
    """
    Paint a fluid at rest with a linear temperature between two isothermal plates.

    The plate geometry is the one of thermal Couette, and both walls are at rest. The
    main gap and the wrap-around gap get a linear temperature from the bottom wall
    temperature to the top one. On the wrap arc the temperature runs back from the top
    wall temperature to the bottom one. This keeps the periodic seam continuous.

    Args:
        solver: The solver of the run.
        ctx: The initialize context of the case.

    Returns:
        The painted observables: reference density, zero velocity and the temperature
        profile.

    Raises:
        ValueError: If a plate states no wall temperature.
    """
    discretization = ctx.discretization
    spatial_grid = discretization.spatial.require_grid()
    device = solver.numeric.device
    dtype = solver.numeric.dtype
    density0, _ = _ambient_observables(solver, ctx)
    nx, ny = int(spatial_grid[0]), int(spatial_grid[1])

    bottom_plate = _couette_plate_geometry(solver, control_id="bottom")
    top_plate = _couette_plate_geometry(solver, control_id="top")
    walls = conduction_wall_temperatures(bottom_plate, top_plate)
    if walls is None:
        raise ValueError(
            "thermal_conduction requires ibm.wall_temperature on both plates"
        )
    t_bot, t_top = walls
    bottom = _plate_box(bottom_plate)
    top = _plate_box(top_plate)
    y_bot_ch, y_top_ch = couette_gap(bottom, top)
    y_bot_out = float(bottom.low[1].item()) - 0.5
    y_top_out = float(top.high[1].item()) + 0.5
    gap_main = max(y_top_ch - y_bot_ch, 1e-6)
    gap_outer = max((float(ny) - y_top_out) + y_bot_out, 1e-6)

    bot_mask = bottom.mask.to(device=device)
    top_mask = top.mask.to(device=device)
    t_y = torch.zeros(ny, dtype=dtype, device=device)
    for j in range(ny):
        y = float(j)
        if bool(bot_mask[0, j]):
            t_y[j] = t_bot
        elif bool(top_mask[0, j]):
            t_y[j] = t_top
        elif y_bot_ch <= y <= y_top_ch:
            frac = (y - y_bot_ch) / gap_main
            t_y[j] = t_bot + (t_top - t_bot) * frac
        else:
            if y >= y_top_out:
                arc = y - y_top_out
            else:
                arc = y + (float(ny) - y_top_out)
            frac = min(max(arc / gap_outer, 0.0), 1.0)
            # Outer arc: top outer → bottom outer (T_top → T_bot).
            t_y[j] = t_top + (t_bot - t_top) * frac

    return paint_observables(
        solver,
        ctx,
        lambda *_: {
            "density": density0,
            "velocity": 0.0,
            "temperature": t_y.expand(nx, ny),
        },
    )


def _ibm_cylinder_freestream_length(
    ctx: ParametersHookContext, ibm_obstacle: ContinuumIBMObstacle
) -> float:
    """
    Return the reference length of an IBM cylinder for the freestream closure.

    The radius of the obstacle is in cells. The diameter is a length in the case's
    units, so the viscosity ``ν = u∞ L / Re`` is physical.

    Args:
        ctx: The parameters hook context of the case.
        ibm_obstacle: The cylinder obstacle.

    Returns:
        The diameter, in the case's length units.
    """
    return 2.0 * obstacle_characteristic_radius(ibm_obstacle.geometry, ctx.grid.dx)


def _parameters_calculator_ibm_cylinder(
    ctx: ParametersHookContext, *, case_label: str
) -> CompressibleFluidsParameters:
    """
    Close the freestream of an IBM cylinder case and hold its markers at rest.

    The Mach and Reynolds numbers give the freestream velocity and the viscosity. The
    function sets the wall velocity of the ``body`` obstacle to zero, so the stationary
    obstacle sits in a moving stream. The function logs the result.

    Args:
        ctx: The parameters hook context of the case.
        case_label: The case name that starts the log line.

    Returns:
        The parameters after the freestream closure.
    """
    ibm_obstacle = _find_ibm_obstacle_ctx(ctx, control_id="body")
    length = _ibm_cylinder_freestream_length(ctx, ibm_obstacle)
    closed = apply_freestream_closure(
        with_reference_length(ctx.parameters, length),
        hold="reynolds",
    )
    device, dtype = _device_dtype(ctx)
    ibm_obstacle.wall_velocity = torch.zeros(2, device=device, dtype=dtype)
    if ctx.logger is not None:
        ctx.logger.info(
            "%s: freestream Ma=%.3f u_inf=%.4f L=%.4g nu=%.4g; continuum IBM u_d=0",
            case_label,
            float(closed.mach),
            float(closed.reference.velocity),
            float(closed.reference.length),
            float(closed.dynamic_viscosity),
        )
    return closed


@init_cylinder_stationary.parameters
def parameters_calculator_cylinder_stationary(
    ctx: ParametersHookContext,
) -> CompressibleFluidsParameters:
    """
    Derive the freestream parameters of ``cylinder_stationary``.

    Args:
        ctx: The parameters hook context of the case.

    Returns:
        The parameters after the freestream closure.
    """
    return _parameters_calculator_ibm_cylinder(ctx, case_label="cylinder_stationary")


@init_cylinder_finite_volume.parameters
def parameters_calculator_cylinder_finite_volume(
    ctx: ParametersHookContext,
) -> CompressibleFluidsParameters:
    """
    Derive the freestream parameters of ``cylinder_finite_volume``.

    Args:
        ctx: The parameters hook context of the case.

    Returns:
        The parameters after the freestream closure.
    """
    return _parameters_calculator_ibm_cylinder(ctx, case_label="cylinder_finite_volume")


@init_cylinder_ma2.parameters
def parameters_calculator_cylinder_ma2(
    ctx: ParametersHookContext,
) -> CompressibleFluidsParameters:
    """
    Derive the freestream parameters of [@Lerogeron2025, Case 3].

    The case is an adiabatic IBM cylinder at Ma = 2 and Re = 300.

    Args:
        ctx: The parameters hook context of the case.

    Returns:
        The parameters after the freestream closure.
    """
    return _parameters_calculator_ibm_cylinder(ctx, case_label="cylinder_ma2")


@init_cylinder_link_wall.parameters
def parameters_calculator_cylinder_link_wall(
    ctx: ParametersHookContext,
) -> CompressibleFluidsParameters:
    """
    Derive the matched freestream parameters of the link-wall cylinder baseline.

    The reference length is the cylinder diameter, as in the IBM case.

    Args:
        ctx: The parameters hook context of the case.

    Returns:
        The parameters after the freestream closure.

    Raises:
        ValueError: If the case has no link-wall obstacle.
    """
    if not ctx.obstacles.link_walls:
        raise ValueError("cylinder_link_wall requires a Cylinder obstacle")
    radius = obstacle_characteristic_radius(ctx.obstacles.link_walls[0], ctx.grid.dx)
    closed = apply_freestream_closure(
        with_reference_length(ctx.parameters, 2.0 * radius),
        hold="reynolds",
    )
    if ctx.logger is not None:
        ctx.logger.info(
            "cylinder_link_wall: freestream Ma=%.3f u_inf=%.4f; halfway BB solid wall",
            float(closed.mach),
            float(closed.reference.velocity),
        )
    return closed


@init_thermal_couette.parameters
def parameters_calculator_thermal_couette(
    ctx: ParametersHookContext,
) -> CompressibleFluidsParameters:
    """
    Derive the top wall velocity and the viscosity of the thermal Couette case.

    The Mach number gives the top wall velocity and the Reynolds number gives the
    viscosity. The reference length is the gap between the channel faces. The bottom
    wall is stationary and adiabatic: ``hybrid_neumann`` for an IBM plate. The top
    wall moves at ``U_B = Ma c_s`` and is isothermal. The function stores the wall
    speeds on the plates. The hook raises ``ValueError`` if a plate is missing.

    Args:
        ctx: The parameters hook context of the case.

    Returns:
        The parameters after the freestream closure.
    """
    bottom = _couette_plate_geometry_ctx(ctx, control_id="bottom")
    top = _couette_plate_geometry_ctx(ctx, control_id="top")
    y_bot, y_top = couette_gap(bottom, top)
    # The gap is in cells and a reference length is in the case's length units.
    H = max(y_top - y_bot, 1.0) * ctx.grid.dx

    closed = apply_freestream_closure(
        with_reference_length(ctx.parameters, H), hold="reynolds"
    )
    u_top = float(closed.reference.velocity)
    mach = float(closed.mach)
    re = float(closed.reynolds)
    nu = float(closed.kinematic_viscosity)

    _set_plate_velocity(top, (u_top, 0.0))
    _set_plate_velocity(bottom, (0.0, 0.0))

    if ctx.logger is not None:
        ctx.logger.info(
            "thermal_couette: Ma=%.3f U_top=%.4f H=%.1f Re=%.1f nu=%.5f "
            "(bottom adiabatic, top isothermal)",
            mach,
            u_top,
            H,
            re,
            nu,
        )
    return closed


@init_thermal_couette_link_wall.parameters
def parameters_calculator_thermal_couette_link_wall(
    ctx: ParametersHookContext,
) -> BaseModel | None:
    """
    Derive the parameters of the link-wall twin with the closure of ``thermal_couette``.

    The Mach number, the Reynolds number and the gap are the same as in the
    continuum-IBM case.

    Args:
        ctx: The parameters hook context of the case.

    Returns:
        The parameters after the freestream closure.
    """
    return parameters_calculator_thermal_couette(ctx)


@init_thermal_conduction.parameters
def parameters_calculator_thermal_conduction(
    ctx: ParametersHookContext,
) -> CompressibleFluidsParameters:
    """
    Derive the viscosity of the conduction case from a small Mach and Reynolds number.

    Both walls are isothermal, and the plate temperatures come from
    ``ibm.wall_temperature``. The Mach number only sets ``U_ref = Ma c_s`` in
    ``ν = U_ref H / Re``, with ``H`` the gap. The plates stay at ``u_d = 0``. The
    returned parameters have a reference velocity of 0. The hook raises ``ValueError``
    if a plate is missing.

    Args:
        ctx: The parameters hook context of the case.

    Returns:
        The parameters after the freestream closure.

    Raises:
        ValueError: If a plate states no wall temperature.
    """
    bottom = _couette_plate_geometry_ctx(ctx, control_id="bottom")
    top = _couette_plate_geometry_ctx(ctx, control_id="top")
    y_bot, y_top = couette_gap(bottom, top)
    # The gap is in cells and a reference length is in the case's length units.
    H = max(y_top - y_bot, 1.0) * ctx.grid.dx

    walls = conduction_wall_temperatures(bottom, top)
    if walls is None:
        raise ValueError(
            "thermal_conduction requires ibm.wall_temperature on both plates"
        )
    t_bot, t_top = walls

    closed = apply_freestream_closure(
        with_reference_length(ctx.parameters, H), hold="reynolds"
    )
    closed = closed.model_copy(
        update={"reference": closed.reference.model_copy(update={"velocity": 0.0})}
    )
    nu = float(closed.kinematic_viscosity)
    re = float(closed.reynolds)

    _set_plate_velocity(top, (0.0, 0.0))
    _set_plate_velocity(bottom, (0.0, 0.0))

    if ctx.logger is not None:
        ctx.logger.info(
            "thermal_conduction: U=0 T_bot=%.3f T_top=%.3f H=%.1f "
            "Re_ref=%.1f nu=%.5f (dual isothermal IBM)",
            t_bot,
            t_top,
            H,
            re,
            nu,
        )
    return closed
