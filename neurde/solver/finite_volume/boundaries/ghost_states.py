# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The ghost-cell boundary conditions of a finite-volume run, and their value units.

The face pass imports :func:`ghost_state` and :class:`GhostContext`. Its
``normal_ghost_state`` passes the observable slices next to the boundary, with the
:data:`~neurde.config.common.boundary_conditions.GhostSpec` of the face. The
:mod:`neurde.solver.finite_volume.boundaries.resolution` module resolves that spec from the
``boundary_conditions`` of the case. The solver imports :class:`SolverScales` and
:func:`in_solver_units` to convert the spec. This file evaluates a resolved spec at run
time. It is separate from ``resolution.py``, which resolves the authored faces, and from
``walls.py``, which holds the walls of the obstacles.

:func:`ghost_state` and :func:`in_solver_units` look the face up in the registry of
:mod:`neurde.solver.finite_volume.boundaries.registry` by its ``type``. The functions of this file
hold the numerics that the built-in behaviours of ``faces.py`` call.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from neurde.config.common.boundary_conditions import (
    FixedStripFace,
    GhostSpec,
    MovingMachShockFace,
    NestedSpec,
    SplitFace,
)
from neurde.normalization.units_norm import convert_mapping
from neurde.porous.physics import PorousPhysics
from neurde.solver.finite_volume.boundaries.registry import finite_volume_face
from neurde.utils.tensor import broadcast_spatial_mask

if TYPE_CHECKING:
    from neurde.solver.finite_volume.populations.kinetics import Kinetics
    from neurde.units.conversion import ConversionFactors
    from neurde.units.table import Units

Tensor = torch.Tensor

# ---------------------------------------------------------------------------
# Case units -> solver units
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SolverScales:
    """
    What converts a boundary value from the units of the case to the solver's.

    It multiplies a boundary value authored in the case's units to give the solver's.

    The numbers of a face are the case's, such as a density in kg/m^3 or a coordinate in m.
    The ghost state is evaluated beside the cells, which are in the units of the solver inside
    a rollout. The physics gives the temperature that closes the state
    (:meth:`Kinetics.get_temperature_from_pressure`), in the units of the solver too. So no
    temperature factor is needed.

    Args:
        mass: The factor of the conserved quantity of the physics. It is a density for a gas
            and a depth for shallow water.
        velocity: The factor of a velocity.
        pressure: The factor of a pressure.
        length: The factor of a length or a coordinate.
        time: The factor of a time.
    """

    mass: float
    velocity: float
    pressure: float
    length: float
    time: float

    @classmethod
    def of(
        cls, table: Units, conversion: ConversionFactors, *, mass_observable: str
    ) -> SolverScales:
        """
        Compute the factors that the units table and the conversion of the run give.

        Args:
            table: The units table of the run.
            conversion: The conversion factors of the run. ``C_x`` gives the length factor.
            mass_observable: The observable that the physics conserves.

        Returns:
            The factors for the mass, the velocity, the pressure, the length and the time.
        """
        scales = convert_mapping(
            {name: 1.0 for name in (mass_observable, "velocity", "pressure", "time")},
            table,
        )
        return cls(
            mass=scales[mass_observable],
            velocity=scales["velocity"],
            pressure=scales["pressure"],
            time=scales["time"],
            length=1.0 / conversion.C_x,
        )

    def state(self, state: Sequence[float]) -> tuple[float, ...]:
        """
        Convert a ``(mass, *u, p)`` state to the units of the solver.

        Args:
            state: The mass, the velocity components and the pressure, in the units of the case.

        Returns:
            The state in the units of the solver.
        """
        rho, *velocity, pressure = state
        return (
            rho * self.mass,
            *(u * self.velocity for u in velocity),
            pressure * self.pressure,
        )


def in_solver_units[S: GhostSpec | NestedSpec](spec: S, scales: SolverScales) -> S:
    """
    Give *spec* with its dimensional numbers in the units of the solver.

    Every dimensional number that the spec carries is converted. The behaviour that is
    registered under the ``type`` of the spec converts them. A nested spec converts through
    the same lookup.

    Args:
        spec: The ghost spec of a face, or a spec nested in one.
        scales: The factors from the units of the case to the units of the solver.

    Returns:
        A copy of the spec in the units of the solver.
    """
    return finite_volume_face(spec.type).in_solver_units(spec, scales)


# ---------------------------------------------------------------------------
# Runtime ghost primitives
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GhostContext:
    """
    The metadata of one face for the dispatch of a finite-volume ghost state.

    Args:
        kinetics: The kinetics of the run. It gives the observable that the physics conserves
            (``density`` of a gas), under which the first entry of the ghost state is read and
            written. It also gives the temperature that closes a state stated by its
            pressure.
        axis: The index of the face normal, 0 for ``x``, 1 for ``y`` and 2 for ``z``.
            :func:`reflective` uses it to flip the correct velocity component.
        tangents: The tangential coordinate fields on the face. A 2D face has one tensor, for
            example ``y`` along a face normal to ``x``. A 1D face has none.
        time: The simulation time of the evaluation. A time-dependent BC such as
            ``moving_mach_shock`` requires it.
        dt: The current time step. A BC uses it with ``time`` for the motion of a shock front
            and the scaling of the transition width.
        spacing: The cell size along the face normal (``dx``, ``dy`` or ``dz``).
    """

    kinetics: Kinetics
    axis: int = 0
    tangents: tuple[Tensor | None, ...] = ()
    time: float | Tensor = 0.0
    dt: float | Tensor = 0.0
    spacing: float = 1.0

    @property
    def tangential_coord(self) -> Tensor | None:
        """The primary tangential coordinate, the first entry of ``tangents``."""
        if not self.tangents:
            return None
        return self.tangents[0]


def _velocity_component_index(u: Tensor, component: int) -> tuple[slice | int, ...]:
    """
    Build the index tuple that selects the velocity channel ``component``.

    The velocity has the live layout ``(B, D, *spatial)``.

    Args:
        u: The velocity.
        component: The channel to select.

    Returns:
        The index tuple.
    """
    idx: list[slice | int] = [slice(None)] * u.ndim
    idx[1] = component
    return tuple(idx)


def outflow(
    observables: Mapping[str, Tensor], *, mass_observable: str
) -> tuple[Tensor, Tensor, Tensor]:
    """
    Apply the zero-gradient (outflow) BC: copy the cell next to the boundary unchanged.

    Args:
        observables: The observables of the cells next to the boundary.
        mass_observable: The name of the observable that the physics conserves.

    Returns:
        The mass, the velocity and the temperature, taken from ``observables`` with no
        change.
    """
    return (
        observables[mass_observable],
        observables["velocity"],
        observables["temperature"],
    )


def reflective(
    observables: Mapping[str, Tensor], *, axis: int, mass_observable: str
) -> tuple[Tensor, Tensor, Tensor]:
    """
    Apply the slip-wall BC: copy ``rho`` and ``T``, flip the velocity along ``axis``.

    The face velocity has the live layout ``(B, D, *face)``.

    Args:
        observables: The observables of the cells next to the boundary.
        axis: The index of the face normal, 0 for ``x``, 1 for ``y`` and 2 for ``z``.
        mass_observable: The name of the observable that the physics conserves.

    Returns:
        The mass, the velocity with the normal component flipped, and the temperature.
    """
    rho = observables[mass_observable]
    u = observables["velocity"]
    T = observables["temperature"]
    u_ghost = u.clone()
    idx = _velocity_component_index(u_ghost, axis)
    u_ghost[idx] = -u_ghost[idx]
    return rho, u_ghost, T


def fixed_state(
    observables: Mapping[str, Tensor], state: Sequence[float], *, kinetics: Kinetics
) -> tuple[Tensor, Tensor, Tensor]:
    """
    Apply the Dirichlet BC: impose a uniform primitive state on the ghost face.

    ``state`` is ``(mass, *u_components, p)``. The temperature is the temperature that the
    physics gives for that mass and pressure, ``T = p / (R rho)`` for a gas. The 2D cases pass
    ``(rho, ux, uy, p)``. The output tensors have the shape of ``observables``.

    In a porous medium, ``observables`` carry the porosity of the adjacent cells. The state is
    then stated in the superficial variables that a case states its state in. The ghost carries
    the pore variables of it at that porosity
    (:meth:`~neurde.porous.physics.PorousPhysics.pore_variables`).

    Args:
        observables: The observables of the cells next to the boundary.
        state: The mass, the velocity components and the pressure, in the units of the solver.
        kinetics: The kinetics of the run.

    Returns:
        The mass, the velocity and the temperature of the ghost.

    Raises:
        ValueError: If ``state`` has fewer than three entries.
    """
    if len(state) < 3:
        raise ValueError(
            f"fixed_state expects (rho, *u, p); got {len(state)} element(s)."
        )
    rho_fixed = state[0]
    p_fixed = state[-1]
    u_fixed = list(state[1:-1])

    rho = observables[kinetics.populations.mass_observable]
    u = observables["velocity"]
    rho_g = torch.full_like(rho, rho_fixed)
    T_g = kinetics.get_temperature_from_pressure(torch.full_like(rho, p_fixed), rho_g)
    u_g = u.clone()
    for index, value in enumerate(u_fixed):
        u_g[_velocity_component_index(u_g, index)] = value
    porosity = observables.get("porosity")
    if porosity is not None:
        physics = kinetics.physics
        assert isinstance(physics, PorousPhysics)
        rho_g, u_g = physics.pore_variables(rho_g, u_g, porosity)
    return rho_g, u_g, T_g


def fixed_velocity(
    observables: Mapping[str, Tensor],
    velocity: Sequence[float],
    *,
    kinetics: Kinetics,
) -> tuple[Tensor, Tensor, Tensor]:
    """
    Apply the inflow of a fixed flux.

    The ghost has the stated *velocity*, and the mass and the temperature of the adjacent
    cell. This is a subsonic inlet, where one characteristic leaves through the face.

    In a porous medium, ``observables`` carry the porosity of the adjacent cells. The
    velocity is then the superficial one, the Darcy flux. The ghost carries the pore velocity
    of it at that porosity, ``u / eps``. Its mass is the mass of the cell, which is already
    per bulk volume.

    Args:
        observables: The observables of the cells next to the boundary.
        velocity: The velocity components to impose, in the units of the solver.
        kinetics: The kinetics of the run.

    Returns:
        The mass, the velocity and the temperature of the ghost.
    """
    rho = observables[kinetics.populations.mass_observable]
    u = observables["velocity"]
    u_g = u.clone()
    for index, value in enumerate(velocity):
        u_g[_velocity_component_index(u_g, index)] = value
    porosity = observables.get("porosity")
    if porosity is not None:
        physics = kinetics.physics
        assert isinstance(physics, PorousPhysics)
        _, u_g = physics.pore_variables(rho, u_g, porosity)
    return rho, u_g, observables["temperature"]


def _require_tangential_coord(ctx: GhostContext) -> Tensor:
    """Return the primary tangential coordinate or raise if absent."""
    coord = ctx.tangential_coord
    if coord is None:
        raise ValueError("This boundary requires a tangential coordinate.")
    return coord


def strip_mask(bc: FixedStripFace, ctx: GhostContext, like: Tensor) -> Tensor:
    """
    Mark where the tangential coordinate lies in the band of a ``fixed_strip``.

    The band is ``[coord_min, coord_max]``. The function raises ``ValueError`` if the context has no tangential coordinate.

    Args:
        bc: The ``fixed_strip`` spec.
        ctx: The context of the face.
        like: A tensor that gives the dtype and the device.

    Returns:
        A boolean mask on the face.
    """
    coord = torch.as_tensor(
        _require_tangential_coord(ctx), device=like.device, dtype=like.dtype
    )
    return (coord >= bc.coord_min) & (coord <= bc.coord_max)


def split_mask(bc: SplitFace, ctx: GhostContext, like: Tensor) -> Tensor:
    """
    Mark where the tangential coordinate is at most the ``threshold`` of a ``split``.

    The function raises ``ValueError`` if the context has no tangential coordinate.

    Args:
        bc: The ``split`` spec.
        ctx: The context of the face.
        like: A tensor that gives the dtype and the device.

    Returns:
        A boolean mask on the face.
    """
    coord = torch.as_tensor(
        _require_tangential_coord(ctx), device=like.device, dtype=like.dtype
    )
    return coord <= bc.threshold


def fixed_strip(
    observables: Mapping[str, Tensor],
    bc: FixedStripFace,
    ctx: GhostContext,
) -> tuple[Tensor, Tensor, Tensor]:
    """
    Apply a Dirichlet strip on a coordinate band, and a fallback BC elsewhere.

    Inside ``[coord_min, coord_max]`` the BC applies ``fixed_state`` from ``bc.state``.
    Outside the band it recurses into ``bc.fallback``.

    Args:
        observables: The observables of the cells next to the boundary.
        bc: The ``fixed_strip`` spec.
        ctx: The context of the face.

    Returns:
        The mass, the velocity and the temperature of the ghost.
    """
    rho_fb, u_fb, T_fb = ghost_state(
        observables=observables,
        bc=bc.fallback,
        ctx=ctx,
    )
    rho = observables[ctx.kinetics.populations.mass_observable]
    mask = strip_mask(bc, ctx, rho)
    rho_g, u_g, T_g = fixed_state(observables, bc.state, kinetics=ctx.kinetics)
    return (
        torch.where(broadcast_spatial_mask(mask, rho_g), rho_g, rho_fb),
        torch.where(broadcast_spatial_mask(mask, u_g), u_g, u_fb),
        torch.where(broadcast_spatial_mask(mask, T_g), T_g, T_fb),
    )


def split(
    observables: Mapping[str, Tensor],
    bc: SplitFace,
    ctx: GhostContext,
) -> tuple[Tensor, Tensor, Tensor]:
    """
    Apply a piecewise BC that splits at a tangential threshold.

    The BC applies ``bc.below_or_equal`` where ``coord <= threshold`` and ``bc.above``
    elsewhere. Both recurse through :func:`ghost_state`.

    Args:
        observables: The observables of the cells next to the boundary.
        bc: The ``split`` spec.
        ctx: The context of the face.

    Returns:
        The mass, the velocity and the temperature of the ghost.
    """
    rho = observables[ctx.kinetics.populations.mass_observable]
    mask = split_mask(bc, ctx, rho)
    rho_lo, u_lo, T_lo = ghost_state(
        observables=observables,
        bc=bc.below_or_equal,
        ctx=ctx,
    )
    rho_hi, u_hi, T_hi = ghost_state(
        observables=observables,
        bc=bc.above,
        ctx=ctx,
    )
    return (
        torch.where(broadcast_spatial_mask(mask, rho_lo), rho_lo, rho_hi),
        torch.where(broadcast_spatial_mask(mask, u_lo), u_lo, u_hi),
        torch.where(broadcast_spatial_mask(mask, T_lo), T_lo, T_hi),
    )


def shock_side(bc: MovingMachShockFace, ctx: GhostContext, like: Tensor) -> Tensor:
    """
    Find the side of the front of a ``moving_mach_shock`` that the coordinate is on.

    The result is a boolean mask of the post-shock side for a hard cut. For
    ``transition_cells > 0`` it is the weight of the post-shock state across the tanh layer.

    Args:
        bc: The ``moving_mach_shock`` spec.
        ctx: The context of the face. It gives the tangential coordinate, the time and the
            time step.
        like: A tensor that gives the dtype and the device.

    Returns:
        The mask, or the weight of the post-shock state.
    """
    coord = _require_tangential_coord(ctx)
    device, dtype = like.device, like.dtype
    coord_t = torch.as_tensor(coord, device=device, dtype=dtype)
    time_v = (
        ctx.time
        if isinstance(ctx.time, Tensor)
        else torch.as_tensor(ctx.time, device=device, dtype=dtype)
    )
    dt_v = (
        ctx.dt
        if isinstance(ctx.dt, Tensor)
        else torch.as_tensor(ctx.dt, device=device, dtype=dtype)
    )
    theta = math.radians(bc.shock_angle_deg)
    bc_time = time_v + bc.time_offset_fraction * dt_v
    shock_front = bc.front0 + bc.shock_normal_speed * bc_time / math.sin(theta)
    if bc.transition_cells > 0.0:
        width = bc.transition_cells * ctx.spacing
        return 0.5 * (1.0 + torch.tanh((shock_front - coord_t) / width))
    return coord_t <= shock_front


def moving_mach_shock(
    observables: Mapping[str, Tensor],
    bc: MovingMachShockFace,
    ctx: GhostContext,
) -> tuple[Tensor, Tensor, Tensor]:
    """
    Apply an inclined shock front that moves along a face.

    This is the top BC of Double Mach Reflection. The front position along the face tangent is::

        s(t) = front0 + Us * t / sin(theta)

    Here ``front0`` is the initial intersection of the shock with this face. It already
    includes any normal offset and ``tan(theta)`` geometry. ``Us`` is ``shock_normal_speed``,
    and ``theta`` is ``shock_angle_deg``. The BC applies ``postshock`` and ``preshock`` on
    either side of ``s(t)``. When ``transition_cells > 0``, the BC blends across a tanh layer
    that is ``transition_cells * ctx.spacing`` wide, and not with a hard cut
    (:func:`shock_side`).

    Args:
        observables: The observables of the cells next to the boundary.
        bc: The ``moving_mach_shock`` spec.
        ctx: The context of the face.

    Returns:
        The mass, the velocity and the temperature of the ghost.
    """
    side = shock_side(bc, ctx, observables[ctx.kinetics.populations.mass_observable])
    rho_post, u_post, T_post = fixed_state(
        observables, bc.postshock, kinetics=ctx.kinetics
    )
    rho_pre, u_pre, T_pre = fixed_state(observables, bc.preshock, kinetics=ctx.kinetics)
    if side.dtype != torch.bool:
        w_u = broadcast_spatial_mask(side, u_post)
        return (
            side * rho_post + (1.0 - side) * rho_pre,
            w_u * u_post + (1.0 - w_u) * u_pre,
            side * T_post + (1.0 - side) * T_pre,
        )
    return (
        torch.where(broadcast_spatial_mask(side, rho_post), rho_post, rho_pre),
        torch.where(broadcast_spatial_mask(side, u_post), u_post, u_pre),
        torch.where(broadcast_spatial_mask(side, T_post), T_post, T_pre),
    )


def ghost_state(
    *,
    observables: Mapping[str, Tensor],
    bc: GhostSpec | NestedSpec,
    ctx: GhostContext,
) -> tuple[Tensor, Tensor, Tensor]:
    """
    Dispatch the macroscopic ghost primitives from a resolved BC spec.

    ``observables`` must be the slice next to the boundary, and not the full domain. The
    result has the same tensor layout. The behaviour registered under the ``type`` of the
    spec gives the ghost. The built-in types are:

    * ``outflow``: copy the adjacent cell.
    * ``reflective``: flip ``u[..., ctx.axis]``.
    * ``fixed_state``: a uniform Dirichlet state.
    * ``fixed_velocity``: the stated velocity, with the mass and the temperature of the
      adjacent cell.
    * ``fixed_strip``: a Dirichlet band along the tangential coordinate.
    * ``split``: two BCs partitioned at a tangential threshold.
    * ``moving_mach_shock``: a time-dependent shock front (top BC of DMR).

    A periodic face, which has no ghost state, and an unresolved inlet raise
    ``ValueError``. A type with no registered behaviour raises
    ``FiniteVolumeBoundaryConditionError``.

    Args:
        observables: The observables of the cells next to the boundary.
        bc: The resolved BC spec of the face.
        ctx: The context of the face.

    Returns:
        The mass, the velocity and the temperature of the ghost, ``(rho_g, u_g, T_g)``.
    """
    return finite_volume_face(bc.type).ghost_primitives(bc, observables, ctx)


__all__ = [
    "GhostContext",
    "SolverScales",
    "ghost_state",
    "in_solver_units",
    "shock_side",
    "split_mask",
    "strip_mask",
]
