# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Initial states of the compressible MHD cases.

The cases are Orszag-Tang, random plasma, blast wave, waves and shock tubes.

The loader reads the initializers of the ``compressible_mhd`` cases from this file.
``simulations/testing/initialize.py`` imports it so that the smoke cases of the group
start from the Orszag-Tang state.

Each state is authored in physical amplitudes. The file scales each one so that its
fastest wave crosses ``cfl`` lattice speeds. ``with_auxiliary_observables`` adds the observables
that the populations of the solver carry beside the state.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Literal

import torch
from neurde.api.calculators import gradient
from neurde.api.core import Fields
from neurde.api.initialization import InitialConditions, InitializeContext, initializer
from neurde.api.physics import (
    CompressibleMhd,
    CompressibleMhdParameters,
    CompressibleMhdPhysicsParameters,
    CompressibleMhdReferenceSpec,
)
from neurde.api.reference import MhdState, MhdWave, mhd_wave_speeds
from neurde.api.solvers import KineticSolver
from pydantic import BaseModel, ConfigDict, Field

if TYPE_CHECKING:
    from neurde.api.core import Numeric
    from neurde.api.physics import ParametersHookContext


class CompressibleMhdIC(InitialConditions):
    """The speed that the initial state is scaled to."""

    cfl: float
    """
    The fastest wave of the initial state, in lattice speeds.

    On the lattice solver the unit is cells per step, because a step is one cell long.
    On the finite-volume solver the unit is the speed of the node set. The D2Q16 nodes
    reach 2.33.

    The lattice physics steps one cell a step. It is stable while that step bounds the
    wave speeds. A state authored in physical amplitudes is therefore scaled by
    ``cfl / max(|u| + c_f)``, with ``c_f`` the fast magnetosonic speed. The scale
    applies to the velocities and to the magnetic field. The pressure takes its square,
    and the density does not change. This is the acoustic scaling of the paper at a
    constant CFL. On the finite-volume solver the step follows the grid. The horizon of
    the case is then ``t_end = 0.5 max(|u| + c_f) / cfl``.
    """


def with_auxiliary_observables(
    solver: KineticSolver, observables: dict[str, torch.Tensor]
) -> dict[str, torch.Tensor]:
    """
    Add the observables that the populations of the solver carry beside the state.

    The finite-volume solver gets the internal energy density ``p / (gamma - 1)``. Every
    solver gets the temperature of the nodes. A solver whose populations carry ``psi``
    gets the cleaning scalar ``psi``, zero where the divergence of the field is. A run
    with out-of-plane components gets zero ``u_z`` and ``B_z`` where the state has none.

    Args:
        solver: The solver of the compressible MHD physics.
        observables: The state, shaped ``(B, C, *spatial)``: ``density``, ``velocity``,
            ``magnetic_field`` and ``pressure``. The function adds to this mapping in
            place.

    Returns:
        The same mapping with the added observables.
    """
    physics = CompressibleMhd.require(solver.physics, reader="the initial state")
    for name in ("velocity", "magnetic_field"):
        field = observables[name]
        missing = solver.context.grid.components - field.shape[1]
        if missing > 0:
            observables[name] = torch.cat(
                [field, field.new_zeros(field.shape[0], missing, *field.shape[2:])],
                dim=1,
            )
    if physics.solver_family == "finite_volume":
        observables["internal_energy"] = observables["pressure"] / (
            physics.physics_parameters.specific_heat_ratio - 1.0
        )
    observables["temperature"] = observables["pressure"] / physics.numeric.clamp_floor(
        observables["density"]
    )
    if solver.physics.populations.carries("psi"):
        observables["psi"] = torch.zeros_like(observables["density"])
    return observables


def orszag_tang_primitives(
    grid: tuple[int, ...], gamma: float, cfl: float, numeric: Numeric | None = None
) -> tuple[float, float, torch.Tensor, torch.Tensor]:
    """
    Return the primitives of the compressible Orszag-Tang vortex on the unit box.

    The state is the one of [@Bukreev2026], after [@OrszagTang1979].
    The density is ``rho = 25 / (36 pi)`` and the pressure is
    ``p = 5 / (12 pi)``. The velocity is ``u = (-sin 2 pi y, sin 2 pi x)``. The magnetic
    field is ``B = (-sin 2 pi y, sin 4 pi x) / sqrt(4 pi)``. The function scales the
    state so that its fastest wave crosses ``cfl`` a step. The velocity and the field
    take the factor ``cfl / max(|u| + c_f)``, and the pressure takes its square.

    Args:
        grid: The number of cells along each axis. The function supports two axes.
        gamma: The ratio of specific heats.
        cfl: The speed of the fastest wave after the scaling, in lattice speeds.
        numeric: The ``Numeric`` of the run. ``None`` means float64 on the host.

    Returns:
        A tuple of the density and the pressure, which are numbers, and of the velocity
        and the magnetic field, each shaped ``(2, *grid)``.
    """
    coordinates = [
        (
            torch.arange(float(n), dtype=torch.float64)
            if numeric is None
            else numeric.arange(float(n))
        )
        for n in grid
    ]
    x, y = torch.meshgrid(
        *((c + 0.5) / n for c, n in zip(coordinates, grid, strict=True)), indexing="ij"
    )
    density = 25.0 / (36.0 * math.pi)
    pressure = 5.0 / (12.0 * math.pi)
    amplitude = 1.0 / math.sqrt(4.0 * math.pi)
    velocity = torch.stack(
        [-torch.sin(2.0 * math.pi * y), torch.sin(2.0 * math.pi * x)]
    )
    field = amplitude * torch.stack(
        [-torch.sin(2.0 * math.pi * y), torch.sin(4.0 * math.pi * x)]
    )
    scale = cfl / fastest_wave(density, velocity, field, pressure, gamma)
    return density, pressure * float(scale) ** 2, scale * velocity, scale * field


@initializer(
    "orszag_tang_vortex",
    "orszag_tang_dugks",
    "orszag_tang_sl",
    initial_conditions=CompressibleMhdIC,
)
def init_orszag_tang_vortex(
    solver: KineticSolver, ctx: InitializeContext, ic: CompressibleMhdIC
) -> Fields:
    """
    Paint the compressible Orszag-Tang vortex.

    Every realization has the state of :func:`orszag_tang_primitives`.

    Args:
        solver: The solver that the state is painted for. It gives the physics, the grid
            and the precision.
        ctx: The case facts. They give the grid and ``N_simulations``.
        ic: The speed ``cfl`` that the state is scaled to.

    Returns:
        The fields with the observables and no populations.
    """
    physics = solver.context.physics_parameters_as(
        CompressibleMhdPhysicsParameters,
        reader="the Orszag-Tang vortex",
        case_units=True,
    )
    gamma = float(physics.specific_heat_ratio)
    grid = tuple(ctx.discretization.spatial.require_grid())
    numeric = solver.numeric
    density, pressure, velocity, field = orszag_tang_primitives(
        grid, gamma, ic.cfl, numeric
    )
    shape = (ctx.N_simulations, 1, *grid)
    observables = {
        "density": numeric.full(shape, density),
        "velocity": velocity.unsqueeze(0).expand(ctx.N_simulations, -1, -1, -1),
        "magnetic_field": field.unsqueeze(0).expand(ctx.N_simulations, -1, -1, -1),
        "pressure": numeric.full(shape, pressure),
    }
    return solver.make_fields(
        dists={},
        mesoscopic={},
        observables=with_auxiliary_observables(solver, observables),
    )


def with_reference_velocity(
    parameters: CompressibleMhdParameters, speed: float
) -> CompressibleMhdParameters:
    """
    Return the parameters with the reference speed set.

    Args:
        parameters: The authored parameters of the physics.
        speed: The speed that the Reynolds numbers are taken with.

    Returns:
        A copy of the parameters whose ``reference.velocity`` is ``speed``.
    """
    reference = parameters.reference or CompressibleMhdReferenceSpec()
    return parameters.model_copy(
        update={"reference": reference.model_copy(update={"velocity": speed})}
    )


def reynolds_needs_a_speed(parameters: CompressibleMhdParameters) -> bool:
    """
    Tell whether a Reynolds number lacks the speed that it needs.

    A Reynolds number lacks it when ``reynolds`` or ``magnetic_reynolds`` is authored
    and ``reference.velocity`` is not.

    Args:
        parameters: The authored parameters of the physics.

    Returns:
        True if a Reynolds number needs a reference speed, and False otherwise.
    """
    return (
        parameters.reynolds is not None or parameters.magnetic_reynolds is not None
    ) and (parameters.reference is None or parameters.reference.velocity is None)


@init_orszag_tang_vortex.parameters
def orszag_tang_reference_velocity(
    ctx: ParametersHookContext,
) -> CompressibleMhdParameters | None:
    """
    Set the reference speed to the rms speed of the scaled vortex.

    A Reynolds number is taken with that speed. The hook acts only when the case authors
    a Reynolds number and no reference speed.

    Args:
        ctx: The hook context. It gives the authored parameters, the initial conditions
            and the grid.

    Returns:
        The parameters with ``reference.velocity`` set, or ``None`` when no Reynolds
        number needs a speed.
    """
    parameters = ctx.parameters_as(CompressibleMhdParameters)
    if not reynolds_needs_a_speed(parameters):
        return None
    ic = init_orszag_tang_vortex.validate(ctx.initial_conditions, case=ctx.case_id)
    _, _, velocity, _ = orszag_tang_primitives(
        tuple(ctx.grid.counts), parameters.specific_heat_ratio, ic.cfl
    )
    return with_reference_velocity(
        parameters, float((velocity * velocity).sum(dim=0).mean().sqrt())
    )


class RandomTurbulenceIC(CompressibleMhdIC):
    """
    A random smooth plasma that the regime numbers set.

    The numbers say how fast, how magnetized and how compressive the plasma is, and at
    what scale.
    """

    sonic_mach: float = Field(gt=0.0)
    """
    The rms speed over the sound speed of the unscaled state.

    The sound speed is ``c_s = sqrt(gamma p / rho)``. The rest state has ``rho = 1`` and
    ``c_s = 1``.
    """
    alfven_mach: float = Field(gt=0.0)
    """
    The rms speed over the rms Alfvén speed ``|B|_rms / sqrt(rho)``.

    The total field counts, the uniform part and the fluctuation. At a given ``gamma``
    the plasma beta is then ``(2 / gamma) (alfven_mach / sonic_mach)^2``. Of the two
    Mach numbers and the beta, two are free.
    """
    mean_field: float = Field(default=0.5, ge=0.0, le=1.0)
    """The share of the energy of the field in the uniform field along ``x``."""
    compressive_fraction: float = Field(default=0.1, ge=0.0, le=1.0)
    """
    The share of the energy of the velocity in its curl-free part.

    The rest is solenoidal.
    """
    cross_helicity: float = Field(default=0.0, ge=-1.0, le=1.0)
    """
    The correlation of the solenoidal velocity with the field fluctuation.

    A value of 0 means independent, and 1 means the Alfvénic state ``u = b``.
    """
    density_rms: float = Field(default=0.1, ge=0.0, lt=0.5)
    """
    The rms of the relative density fluctuation.

    The pressure is uniform.
    """
    k_peak: float = Field(default=4.0, ge=1.0)
    """The wavenumber, in boxes, at which the energy spectrum peaks."""
    spectrum_slope: float = Field(default=3.0, gt=0.0)
    """
    The decay ``k^-slope`` of the energy spectrum above the peak.

    The spectrum grows as ``k^4`` below the peak.
    """
    seed: int = 0
    """
    The seed of the first realization.

    A batch of ``N_simulations`` takes ``seed``, ``seed + 1`` and so on.
    """


def smooth_noise(
    grid: tuple[int, ...], ic: RandomTurbulenceIC, generator: torch.Generator
) -> torch.Tensor:
    """
    Return a real Gaussian field on a periodic grid, with no mean.

    The amplitude spectrum is the one of a stream function whose velocity has the energy
    spectrum ``E(k) ~ k^4 / (1 + (k / k_p)^(4 + slope))``. In two dimensions
    ``|psi_k|^2 = E / k^3``.

    Args:
        grid: The number of cells along each axis.
        ic: The block that gives the peak wavenumber ``k_p`` and the ``spectrum_slope``.
        generator: The random generator. The function draws one normal field from it.

    Returns:
        The field, shaped ``grid``, in float64.
    """
    waves = torch.meshgrid(
        *(torch.fft.fftfreq(n, d=1.0 / n, dtype=torch.float64) for n in grid),
        indexing="ij",
    )
    k = torch.sqrt(torch.stack([w * w for w in waves]).sum(dim=0))
    k_safe = torch.where(k > 0.0, k, torch.ones_like(k))
    ratio = k_safe / ic.k_peak
    energy = ratio**4 / (1.0 + ratio ** (4.0 + ic.spectrum_slope))
    amplitude = torch.where(
        k > 0.0, torch.sqrt(energy / k_safe**3), torch.zeros_like(k)
    )
    white = torch.fft.fftn(torch.randn(grid, generator=generator, dtype=torch.float64))
    return torch.fft.ifftn(white * amplitude).real


def central_curl(potential: torch.Tensor) -> torch.Tensor:
    """
    Return ``(d_y psi, -d_x psi)`` of a potential by central differences.

    The central divergence of the result is zero to roundoff. It is the stencil that the
    finite-volume step differences with. The grid is periodic.

    Args:
        potential: The potential ``psi``, shaped ``(Nx, Ny)``.

    Returns:
        The curl, shaped ``(2, Nx, Ny)``, in units of ``psi`` per cell.
    """
    d_x, d_y = central_gradient(potential)
    return torch.stack([d_y, -d_x])


def central_gradient(potential: torch.Tensor) -> torch.Tensor:
    """
    Return the gradient of a potential by central differences.

    The grid is periodic.

    Args:
        potential: The potential, shaped ``(Nx, Ny)``.

    Returns:
        The gradient ``(d_x, d_y)``, shaped ``(2, Nx, Ny)``, in units of the potential
        per cell.
    """
    return gradient(potential[None, None], periodic=(True, True), spacing=(1.0, 1.0))[0]


def unit_rms(field: torch.Tensor) -> torch.Tensor:
    """
    Scale a field so that its rms magnitude is 1.

    The magnitude is ``sqrt(mean(sum_c field_c^2))``.

    Args:
        field: The field, shaped ``(C, *grid)``.

    Returns:
        The scaled field, with the shape of ``field``.
    """
    return field / torch.sqrt((field * field).sum(dim=0).mean())


def random_turbulence_state(
    grid: tuple[int, ...],
    ic: RandomTurbulenceIC,
    gamma: float,
    seed: int,
    solenoidal: Callable[[torch.Tensor], torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """
    Return one unscaled realization of the random plasma.

    The mean density is ``rho_0 = 1`` and the pressure is ``p_0 = 1 / gamma``, so
    ``c_s = 1``. The rms speed is ``sonic_mach`` and the rms field is
    ``sonic_mach / alfven_mach``. The field comes from the ``solenoidal`` map of a
    potential. That map makes the divergence zero in the stencil of the solver that
    steps the field (``CompressibleMhd.solenoidal_field``). The solenoidal part of the
    velocity is a central curl.

    Args:
        grid: The number of cells along each axis. The function supports two axes.
        ic: The regime numbers.
        gamma: The ratio of specific heats.
        seed: The seed of the random generator.
        solenoidal: A function that maps a potential shaped ``grid`` to a field shaped
            ``(2, *grid)`` without divergence.

    Returns:
        A tuple of the density, shaped ``grid``, the velocity and the magnetic field,
        each shaped ``(2, *grid)``, and the pressure, which is the number ``1 / gamma``.

    Raises:
        ValueError: If ``grid`` does not have two axes.
    """
    if len(grid) != 2:
        raise ValueError(f"a random turbulence initial condition is 2-D, got {grid}")
    generator = torch.Generator().manual_seed(seed)
    potential = smooth_noise(grid, ic, generator)
    independent = smooth_noise(grid, ic, generator)
    stream = (
        ic.cross_helicity * potential
        + math.sqrt(1.0 - ic.cross_helicity**2) * independent
    )
    scalar = smooth_noise(grid, ic, generator)
    compressive = smooth_noise(grid, ic, generator)
    fluctuation = unit_rms(solenoidal(potential))
    solenoidal_velocity = unit_rms(central_curl(stream))
    curl_free = unit_rms(central_gradient(compressive))
    velocity = ic.sonic_mach * unit_rms(
        math.sqrt(1.0 - ic.compressive_fraction) * solenoidal_velocity
        + math.sqrt(ic.compressive_fraction) * curl_free
    )
    field_rms = ic.sonic_mach / ic.alfven_mach
    uniform = torch.zeros_like(fluctuation)
    uniform[0] = math.sqrt(ic.mean_field) * field_rms
    field = uniform + math.sqrt(1.0 - ic.mean_field) * field_rms * fluctuation
    density = 1.0 + ic.density_rms * unit_rms(scalar.unsqueeze(0))[0]
    pressure = torch.full(grid, 1.0 / gamma, dtype=torch.float64)
    return density, velocity, field, float(pressure.flatten()[0])


def fastest_wave(
    density: float | torch.Tensor,
    velocity: torch.Tensor,
    field: torch.Tensor,
    pressure: float | torch.Tensor,
    gamma: float,
) -> torch.Tensor:
    """
    Return the largest ``|u| + c_f`` over the cells.

    ``c_f^2 = c_s^2 + v_A^2`` bounds the fast magnetosonic speed for any direction of
    the wave.

    Args:
        density: The density, a number or a tensor shaped ``grid``.
        velocity: The velocity, shaped ``(2, *grid)``.
        field: The magnetic field, shaped ``(2, *grid)``.
        pressure: The pressure, a number or a tensor shaped ``grid``.
        gamma: The ratio of specific heats.

    Returns:
        The speed, as a scalar tensor.
    """
    sound_sq = gamma * pressure / density
    alfven_sq = (field * field).sum(dim=0) / density
    return (
        torch.sqrt((velocity * velocity).sum(dim=0)) + torch.sqrt(sound_sq + alfven_sq)
    ).max()


@initializer("random_turbulence", initial_conditions=RandomTurbulenceIC)
def init_random_turbulence(
    solver: KineticSolver, ctx: InitializeContext, ic: RandomTurbulenceIC
) -> Fields:
    """
    Paint a batch of random smooth plasmas of one regime.

    Each of the ``N_simulations`` realizations has the regime numbers of ``ic`` and its
    own seed. The function scales each one so that its fastest wave crosses ``cfl``
    cells a step. The velocities and the field take the factor ``cfl / max(|u| + c_f)``,
    and the pressure takes its square. The regime numbers are ratios of speeds, so they
    stay the authored ones.

    Args:
        solver: The solver that the state is painted for. It gives the physics, the grid
            and the precision.
        ctx: The case facts. They give the grid and ``N_simulations``.
        ic: The regime numbers, the seed and the speed ``cfl`` of the scaling.

    Returns:
        The fields with the observables and no populations.
    """
    parameters = solver.context.physics_parameters_as(
        CompressibleMhdPhysicsParameters,
        reader="the random turbulence",
        case_units=True,
    )
    physics = CompressibleMhd.require(solver.physics, reader="the random turbulence")
    gamma = float(parameters.specific_heat_ratio)
    grid = tuple(ctx.discretization.spatial.require_grid())
    numeric = solver.numeric
    members: dict[str, list[torch.Tensor]] = {
        name: [] for name in ("density", "velocity", "magnetic_field", "pressure")
    }
    for member in range(ctx.N_simulations):
        density, velocity, field, pressure = random_turbulence_state(
            grid, ic, gamma, ic.seed + member, physics.solenoidal_field
        )
        scale = ic.cfl / fastest_wave(density, velocity, field, pressure, gamma)
        members["density"].append(density.unsqueeze(0))
        members["velocity"].append(scale * velocity)
        members["magnetic_field"].append(scale * field)
        members["pressure"].append(
            torch.full((1, *grid), pressure * float(scale) ** 2, dtype=torch.float64)
        )
    observables = {
        name: numeric.tensor(torch.stack(parts)) for name, parts in members.items()
    }
    return solver.make_fields(
        dists={},
        mesoscopic={},
        observables=with_auxiliary_observables(solver, observables),
    )


@init_random_turbulence.parameters
def random_turbulence_reference_velocity(
    ctx: ParametersHookContext,
) -> CompressibleMhdParameters | None:
    """
    Set the reference speed to the mean rms speed of the scaled plasmas.

    A Reynolds number is taken with that speed. The mean runs over the realizations of
    the batch. Each realization is scaled by its own fastest wave, so its rms speed is
    ``sonic_mach`` times its scale. The hook builds the realizations as the initializer
    does, but with the central curl. That field differs from the one of the lattice by
    the stencil only. The fastest wave, and so the scale, differs by a part in a
    thousand.

    Args:
        ctx: The hook context. It gives the authored parameters, the initial conditions,
            the grid and the number of realizations.

    Returns:
        The parameters with ``reference.velocity`` set, or ``None`` when no Reynolds
        number needs a speed.
    """
    parameters = ctx.parameters_as(CompressibleMhdParameters)
    if not reynolds_needs_a_speed(parameters):
        return None
    ic = init_random_turbulence.validate(ctx.initial_conditions, case=ctx.case_id)
    grid = tuple(ctx.grid.counts)
    gamma = parameters.specific_heat_ratio
    speeds = []
    for member in range(ctx.members):
        density, velocity, field, pressure = random_turbulence_state(
            grid, ic, gamma, ic.seed + member, central_curl
        )
        scale = ic.cfl / fastest_wave(density, velocity, field, pressure, gamma)
        speeds.append(float(scale * (velocity * velocity).sum(dim=0).mean().sqrt()))
    return with_reference_velocity(parameters, sum(speeds) / len(speeds))


class BlastWaveIC(CompressibleMhdIC):
    """
    A pressurized disc in a magnetized gas at rest, on the unit box.

    The state is the MHD blast wave of [@Gardiner2005]. The defaults are those of the
    strong-field test that they use for the Athena code. The blast is round at the start
    and not round later, because the field holds the gas back across its lines.
    """

    radius: float = Field(default=0.1, gt=0.0, lt=0.5)
    """The radius of the disc, in box lengths."""
    pressure_inside: float = Field(default=10.0, gt=0.0)
    """The pressure of the disc, in units of the density at rest and the unit sound
    speed."""
    pressure_outside: float = Field(default=0.1, gt=0.0)
    """The pressure of the gas outside the disc, in the same units."""
    field_strength: float = Field(default=1.0, ge=0.0)
    """
    The magnitude of the uniform field, ``|B|``.

    The plasma beta outside the disc is ``2 pressure_outside / field_strength^2``.
    """
    field_angle_deg: float = Field(default=45.0, ge=0.0, lt=360.0)
    """The angle of the field from the ``x`` axis, in degrees."""
    edge_cells: float = Field(default=1.5, gt=0.0)
    """
    The width of the edge of the disc, in cells.

    The pressure follows ``tanh`` across the edge. A step of one cell rings on the
    lattice, so the edge is smooth over a few cells.
    """


def blast_wave_primitives(
    grid: tuple[int, ...], gamma: float, ic: BlastWaveIC, numeric: Numeric
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Return the primitives of the blast wave, scaled to ``cfl``.

    The density is 1 everywhere, and the gas is at rest. The pressure is
    ``pressure_outside`` plus a smooth disc of ``pressure_inside`` about the center of
    the box. The field is uniform. The velocity and the field take the factor
    ``cfl / max(|u| + c_f)``, and the pressure takes its square.

    Args:
        grid: The number of cells along each axis. The function supports two axes.
        gamma: The ratio of specific heats.
        ic: The shape of the state and the speed ``cfl`` that it is scaled to.
        numeric: The ``Numeric`` of the run.

    Returns:
        The density and the pressure, each shaped ``grid``, and the velocity and the
        magnetic field, each shaped ``(2, *grid)``.
    """
    x, y = torch.meshgrid(
        *((numeric.arange(float(n)) + 0.5) / n for n in grid), indexing="ij"
    )
    radial = torch.sqrt((x - 0.5) ** 2 + (y - 0.5) ** 2)
    width = ic.edge_cells / min(grid)
    disc = 0.5 * (1.0 - torch.tanh((radial - ic.radius) / width))
    pressure = ic.pressure_outside + (ic.pressure_inside - ic.pressure_outside) * disc
    density = torch.ones_like(pressure)
    velocity = torch.zeros(2, *grid, dtype=pressure.dtype, device=pressure.device)
    angle = math.radians(ic.field_angle_deg)
    field = ic.field_strength * torch.stack(
        [
            torch.full_like(pressure, math.cos(angle)),
            torch.full_like(pressure, math.sin(angle)),
        ]
    )
    scale = ic.cfl / fastest_wave(density, velocity, field, pressure, gamma)
    return density, pressure * scale**2, scale * velocity, scale * field


@initializer("blast_wave", initial_conditions=BlastWaveIC)
def init_blast_wave(
    solver: KineticSolver, ctx: InitializeContext, ic: BlastWaveIC
) -> Fields:
    """
    Paint the MHD blast wave.

    Every realization has the state of :func:`blast_wave_primitives`.

    Args:
        solver: The solver that the state is painted for. It gives the physics, the grid
            and the precision.
        ctx: The case facts. They give the grid and ``N_simulations``.
        ic: The disc, the field and the speed ``cfl`` that the state is scaled to.

    Returns:
        The fields with the observables and no populations.
    """
    physics = solver.context.physics_parameters_as(
        CompressibleMhdPhysicsParameters, reader="the blast wave", case_units=True
    )
    grid = tuple(ctx.discretization.spatial.require_grid())
    density, pressure, velocity, field = blast_wave_primitives(
        grid, float(physics.specific_heat_ratio), ic, solver.numeric
    )
    batch = ctx.N_simulations
    observables = {
        "density": density.expand(batch, 1, *grid).contiguous(),
        "velocity": velocity.expand(batch, -1, *grid).contiguous(),
        "magnetic_field": field.expand(batch, -1, *grid).contiguous(),
        "pressure": pressure.expand(batch, 1, *grid).contiguous(),
    }
    return solver.make_fields(
        dists={},
        mesoscopic={},
        observables=with_auxiliary_observables(solver, observables),
    )


class MhdWaveIC(CompressibleMhdIC):
    """
    One wave of ideal MHD in a periodic box, on a uniform plasma at rest.

    The wave is the exact circularly polarised Alfvén wave or one linear mode
    (`MhdWave`). The state has the density 1 and the field 1, and the plasma beta sets the
    pressure. ``cfl`` scales it.
    """

    mode: Literal["circular", "alfven", "fast", "slow"]
    """
    ``circular`` is the Alfvén wave of any amplitude.

    The others are linear modes.
    """
    plasma_beta: float = Field(gt=0.0)
    """The pressure over the magnetic pressure, ``2 p / B_0^2``."""
    amplitude: float = Field(gt=0.0)
    """
    The size of the wave.

    For ``circular`` and ``alfven`` it is the transverse field over ``B_0``. For ``fast``
    and ``slow`` it is the relative density perturbation.
    """
    cycles: list[int]
    """The whole number of waves in the box along each axis."""
    field_angle_deg: float = Field(default=0.0, ge=0.0, lt=90.0)
    """
    The angle between the uniform field and the wave vector, in degrees.

    It is 0 for ``circular``. A linear mode needs an angle above 0, where the modes differ.
    """

    def wave(self) -> MhdWave:
        """
        Return the wave in the units of the state, before the scaling to ``cfl``.

        Returns:
            The wave with the density 1 and the field 1.
        """
        return MhdWave(
            self.mode,
            1.0,
            0.5 * self.plasma_beta,
            1.0,
            self.amplitude,
            tuple(self.cycles),
            math.radians(self.field_angle_deg),
        )


@initializer("alfven_wave", "fast_wave", "slow_wave", initial_conditions=MhdWaveIC)
def init_mhd_wave(
    solver: KineticSolver, ctx: InitializeContext, ic: MhdWaveIC
) -> Fields:
    """
    Paint a wave of ideal MHD.

    The state is :meth:`MhdWaveIC.wave` scaled so that its fastest wave crosses ``cfl``
    cells a step, at the time 0. The reference of the group
    (``simulations/compressible_mhd/reference.py``) evaluates the same wave at a later time.

    Args:
        solver: The solver that the state is painted for. It gives the physics, the grid
            and the precision.
        ctx: The case facts. They give ``N_simulations``.
        ic: The wave and the speed ``cfl`` that the state is scaled to.

    Returns:
        The fields with the observables and no populations.

    Raises:
        ValueError: If the wave has a component along ``z`` and the run has two.
    """
    physics = solver.context.physics_parameters_as(
        CompressibleMhdPhysicsParameters, reader="the MHD wave", case_units=True
    )
    gamma = float(physics.specific_heat_ratio)
    grid = solver.context.grid
    components = solver.context.grid.components
    if components < 3 and ic.mode in ("circular", "alfven"):
        raise ValueError(
            f"the {ic.mode} wave moves the field along z: state "
            "physics.parameters.dimension: 3 for a two-dimensional grid"
        )
    state = (
        ic.wave()
        .scaled(ic.cfl, gamma)
        .fields(
            [
                grid.cell_centers(
                    axis, device=solver.numeric.device, dtype=solver.numeric.dtype
                )
                for axis in range(grid.D)
            ],
            lo=(0.0,) * grid.D,
            length=grid.lengths,
            t=0.0,
            gamma=gamma,
        )
    )
    batch, shape = ctx.N_simulations, tuple(grid.counts)
    observables = {
        "density": state["density"].expand(batch, 1, *shape).contiguous(),
        "velocity": state["velocity"]
        .movedim(-1, 0)[:components]
        .expand(batch, -1, *shape)
        .contiguous(),
        "magnetic_field": state["magnetic_field"]
        .movedim(-1, 0)[:components]
        .expand(batch, -1, *shape)
        .contiguous(),
        "pressure": state["pressure"].expand(batch, 1, *shape).contiguous(),
    }
    return solver.make_fields(
        dists={},
        mesoscopic={},
        observables=with_auxiliary_observables(solver, observables),
    )


class MhdTubeState(BaseModel):
    """One side of an MHD shock tube, in the physical amplitudes of the case."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    density: float = Field(gt=0.0)
    """The density of the state."""
    pressure: float = Field(gt=0.0)
    """The gas pressure of the state."""
    velocity: tuple[float, float, float] = (0.0, 0.0, 0.0)
    """The velocity ``(u, v, w)``, with ``u`` along the tube."""
    transverse_field: tuple[float, float]
    """
    The field ``(By, Bz)`` across the tube.

    The permeability is absorbed into it.
    """


class MhdShockTubeIC(CompressibleMhdIC):
    """
    A band of one uniform state of ideal MHD in another, in a periodic box.

    The box is periodic, because the compressible MHD solver has no open ends yet. The left
    state fills a band across the first axis, and the right state fills the rest of the box.
    The band has two interfaces. At ``interface`` the box goes from the right state to the
    left state, and at ``1 - interface`` it goes from the left state to the right state, so
    the second interface is the Riemann problem of the two states and the first is its
    mirror image. The normal field is the same on both sides, because the divergence of the
    field is zero. ``cfl`` scales the velocities, the field and the
    pressure of both states by one factor, so that the fastest wave of either state crosses
    ``cfl`` cells a step. The scaling is exact: ideal MHD maps a solution to a solution when
    the velocity and the field take a factor and the pressure takes its square. The exact
    solution of the group reference uses the scaled states.
    """

    interface: float = Field(gt=0.0, lt=0.5)
    """
    Where the band of the left state begins, as a fraction of the length of the box.

    The band ends at ``1 - interface``.
    """
    normal_field: float
    """
    The field ``Bx`` along the tube, equal on both sides.

    It must not be zero.
    """
    left: MhdTubeState
    """The state of the band, on the left of its second interface."""
    right: MhdTubeState
    """The state outside the band, on the right of its second interface."""

    def states(self, gamma: float) -> tuple[MhdState, MhdState, float]:
        """
        Return the two states and the normal field, scaled to ``cfl``.

        Args:
            gamma: The ratio of specific heats.

        Returns:
            The left state, the right state and ``Bx``, in lattice units.
        """

        def fastest(state: MhdTubeState) -> float:
            field = math.hypot(self.normal_field, *state.transverse_field)
            angle = math.atan2(
                math.hypot(*state.transverse_field), abs(self.normal_field)
            )
            fast = mhd_wave_speeds(state.density, state.pressure, field, gamma, angle)[
                0
            ]
            return math.hypot(*state.velocity) + fast

        factor = self.cfl / max(fastest(self.left), fastest(self.right))

        def scaled(state: MhdTubeState) -> MhdState:
            u, v, w = state.velocity
            by, bz = state.transverse_field
            return MhdState(
                state.density,
                (factor * u, factor * v, factor * w),
                (factor * by, factor * bz),
                state.pressure * factor**2,
            )

        return scaled(self.left), scaled(self.right), factor * self.normal_field


@initializer("ryu_jones_2a", "torrilhon_tube", initial_conditions=MhdShockTubeIC)
def init_mhd_shock_tube(
    solver: KineticSolver, ctx: InitializeContext, ic: MhdShockTubeIC
) -> Fields:
    """
    Paint a band of one uniform state of ideal MHD in another.

    The reference of the group (``simulations/compressible_mhd/reference.py``) holds the
    exact Riemann solution of the same two states.

    Args:
        solver: The solver that the state is painted for. It gives the physics, the grid
            and the precision.
        ctx: The case facts. They give ``N_simulations``.
        ic: The two states, the normal field and the speed ``cfl`` that they are scaled to.

    Returns:
        The fields with the observables and no populations.

    Raises:
        ValueError: If a state has a component along ``z`` and the run has two.
    """
    physics = solver.context.physics_parameters_as(
        CompressibleMhdPhysicsParameters, reader="the MHD shock tube", case_units=True
    )
    grid = solver.context.grid
    components = solver.context.grid.components
    left, right, bx = ic.states(float(physics.specific_heat_ratio))
    out_of_plane = (
        left.velocity[2],
        right.velocity[2],
        *left.transverse_field[1:],
        *right.transverse_field[1:],
    )
    if components < 3 and any(out_of_plane):
        raise ValueError(
            "the shock tube has a component along z: state "
            "physics.parameters.dimension: 3 for a two-dimensional grid"
        )
    numeric = solver.numeric
    centres = numeric.arange(grid.counts[0]) + 0.5
    in_band = (
        (centres >= ic.interface * grid.counts[0])
        & (centres < (1.0 - ic.interface) * grid.counts[0])
    ).reshape(-1, *(1,) * (grid.D - 1))

    def paint(low: Sequence[float], high: Sequence[float]) -> torch.Tensor:
        """The channels of the two states, shaped ``(batch, channels, *grid)``."""
        channels = (len(low), *(1,) * grid.D)
        painted = torch.where(
            in_band,
            numeric.tensor(low).reshape(channels),
            numeric.tensor(high).reshape(channels),
        )
        return painted.expand(ctx.N_simulations, -1, *grid.counts).contiguous()

    observables = {
        "density": paint([left.density], [right.density]),
        "pressure": paint([left.pressure], [right.pressure]),
        "velocity": paint(left.velocity[:components], right.velocity[:components]),
        "magnetic_field": paint(
            (bx, *left.transverse_field[: components - 1]),
            (bx, *right.transverse_field[: components - 1]),
        ),
    }
    return solver.make_fields(
        dists={},
        mesoscopic={},
        observables=with_auxiliary_observables(solver, observables),
    )
