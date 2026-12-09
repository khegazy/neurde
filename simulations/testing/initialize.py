# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Initial states of the testing cases: small states that smoke the machinery.

The file registers these states, each for the cases that start from it:

- a fluid at rest (``minimal``),
- a rest fluid with an optional Gaussian density pulse (the compressible smokes),
- a single-mode Taylor-Green velocity on a uniform density (the weakly compressible
  smokes),
- uniform finite-volume states and an acoustic wave for the finite-volume smokes,
- the states of the ``acoustic``, ``mhd``, ``compressible_mhd`` and ``shallow_water``
  groups, for the smoke cases that start from them.

The loader reads the initializers of the ``testing`` cases from this file. The file
imports the other groups as modules and registers their initializers again for its own
case ids. A name in a module is registered in that module, so the import of a bare
initializer would register nothing here.
"""

import math

import torch
from neurde.api.core import Fields
from neurde.api.initialization import (
    InitialConditions,
    InitializeContext,
    RiemannIC,
    ambient_observables,
    box_fractions,
    cells_from_middle,
    initializer,
    paint_observables,
    paint_riemann,
    reference_state,
)
from neurde.api.physics import (
    CompressibleFluidsParameters,
    CompressibleReferenceSpec,
    ParametersHookContext,
    constant_temperature,
    freestream_speed,
)
from neurde.api.solvers import KineticSolver
from pydantic import BaseModel, ConfigDict
from simulations.acoustic import initialize as acoustic
from simulations.compressible_mhd import initialize as compressible_mhd
from simulations.mhd import initialize as mhd
from simulations.shallow_water import initialize as shallow_water


# ---- minimal ----
@initializer("minimal")
def init_minimal(solver: KineticSolver, ctx: InitializeContext) -> Fields:
    """
    Paint a fluid at rest at the reference density and unit temperature.

    The density is the reference density, and 1 when the case states none.

    Args:
        solver: The solver that the state is painted for. It gives the physics, the grid
            and the precision.
        ctx: The case facts. They give the reference state.

    Returns:
        The fields of the initial state.
    """
    return paint_observables(
        solver, ctx, ambient_observables(solver, ctx, default=1.0, temperature=1.0)
    )


# ---- control_source_drive, minimal_mhd, minimal_swe: another group's state ----
# (the module is imported, not the initializer: a name in this module is registered here)
init_control_source_drive = acoustic.init_quiet_fluid.for_cases("control_source_drive")
init_minimal_mhd = mhd.init_orszag_tang_vortex.for_cases("minimal_mhd")
init_minimal_compressible_mhd = compressible_mhd.init_orszag_tang_vortex.for_cases(
    "minimal_compressible_mhd"
)
init_minimal_compressible_mhd_finite_volume = (
    compressible_mhd.init_orszag_tang_vortex.for_cases(
        "minimal_compressible_mhd_finite_volume", "minimal_compressible_mhd_sl"
    )
)
init_minimal_swe = shallow_water.init_test_run.for_cases("minimal_swe")


# ---- finite_volume_raw_sod ----
init_finite_volume_raw_sod = initializer(
    "finite_volume_raw_sod", initial_conditions=RiemannIC
)(paint_riemann)


# ---- finite_volume_sl_periodic ----
@initializer("finite_volume_sl_periodic")
def init_finite_volume_sl_periodic(
    solver: KineticSolver, ctx: InitializeContext
) -> Fields:
    """
    Paint a right-moving Euler acoustic wave of one period across the box.

    The gas has ``rho = 1`` and ``p = 1`` at rest, plus a sine wave of amplitude
    ``1e-5``. The wave has ``u = c rho' / rho`` and ``p' = c^2 rho'``. The ratio of
    specific heats ``gamma`` is the one of the case, and the box is as long as the
    case says. The state has one axis.

    Args:
        solver: The solver that the state is painted for. It gives the physics, the grid
            and the precision.
        ctx: The case facts. They give the grid and ``N_simulations``.

    Returns:
        The fields of the initial state.
    """
    gamma = float(solver.physics.physics_parameters.as_mapping()["specific_heat_ratio"])
    amplitude = 1e-5

    def observables(x: torch.Tensor) -> dict[str, torch.Tensor]:
        (fraction,) = box_fractions(solver, x)
        wave = amplitude * torch.sin(2 * math.pi * fraction)
        rho = 1.0 + wave
        return {
            "density": rho,
            "velocity": math.sqrt(gamma) * wave,
            "pressure": 1.0 + gamma * (rho - 1.0),
        }

    return paint_observables(solver, ctx, observables)


# ---- finite_volume_3d_uniform, finite_volume_2d_uniform ----
@initializer("finite_volume_3d_uniform", "finite_volume_2d_uniform")
def init_finite_volume_uniform(solver: KineticSolver, ctx: InitializeContext) -> Fields:
    """
    Paint the uniform state ``rho = 1``, ``u = 0`` and ``p = 1``.

    The box is 2D or 3D. Every field is a full tensor shaped ``(*spatial)``.

    Args:
        solver: The solver that the state is painted for. It gives the physics, the grid
            and the precision.
        ctx: The case facts. They give the grid and ``N_simulations``.

    Returns:
        The fields of the initial state.
    """

    def observables(*cells: torch.Tensor) -> dict[str, torch.Tensor]:
        ones = torch.ones_like(torch.meshgrid(*cells, indexing="ij")[0])
        return {
            "density": ones,
            "velocity": torch.zeros_like(ones)
            .unsqueeze(-1)
            .expand(*ones.shape, len(cells)),
            "pressure": ones,
        }

    return paint_observables(solver, ctx, observables)


# ---- compressible smokes: rest + optional Gaussian density pulse ----
class DensityPulse(BaseModel):
    """A Gaussian bump of the density at the centre of the grid."""

    model_config = ConfigDict(extra="forbid")

    amplitude: float = 0.0
    """The peak height of the pulse above the background density."""
    sigma: float = 8.0
    """The standard deviation of the pulse, in cells."""


class DensityPulseIC(InitialConditions):
    """The background state and the pulse on it."""

    density_pulse: DensityPulse | None = None
    """
    The pulse.

    ``None`` means no pulse.
    """


@initializer(
    "minimal_compressible", "control_inlet_ramp", initial_conditions=DensityPulseIC
)
def init_density_pulse(
    solver: KineticSolver, ctx: InitializeContext, ic: DensityPulseIC
) -> Fields:
    """
    Paint the rest far field with an optional Gaussian density pulse.

    The cases use the ``F`` and ``G`` populations of the compressible physics. The
    ``control_inlet_ramp`` track drives its face. The density is the stated density,
    else the reference density, else 1. The temperature is the stated temperature, else
    the reference temperature, else 0.2. The pulse applies when its amplitude is not
    zero and its ``sigma`` is positive.

    Args:
        solver: The solver that the state is painted for. It gives the physics, the grid
            and the precision.
        ctx: The case facts. They give the reference state.
        ic: The background state and the pulse.

    Returns:
        The fields of the initial state.
    """
    background = reference_state(solver, ctx, "density", stated=ic.density, default=1.0)
    temperature = reference_state(
        solver, ctx, "temperature", stated=ic.temperature, default=0.2
    )
    pulse = ic.density_pulse

    def observables(*cell_centres: torch.Tensor) -> dict[str, torch.Tensor | float]:
        density: torch.Tensor | float = background
        if pulse is not None and pulse.amplitude != 0.0 and pulse.sigma > 0.0:
            distance_sq = torch.stack(
                [offset**2 for offset in cells_from_middle(solver, *cell_centres)]
            ).sum(dim=0)
            density = background + pulse.amplitude * torch.exp(
                -distance_sq / (2.0 * pulse.sigma**2)
            )
        return {"density": density, "velocity": 0.0, "temperature": temperature}

    return paint_observables(solver, ctx, observables)


init_control_steady_stop = init_density_pulse.for_cases("control_steady_stop")
"""The pulse and sponges of the signalling demo, driven by ``runtime_control``."""


@init_control_steady_stop.parameters
def parameters_control_steady_stop(
    ctx: ParametersHookContext,
) -> CompressibleFluidsParameters:
    """
    Set the reference velocity to zero and keep the viscosity of the YAML.

    The case has no freestream drive, so the far field is at rest.

    Args:
        ctx: The hook context. It gives the authored parameters.

    Returns:
        The parameters with ``reference.velocity`` set to 0.
    """
    parameters = ctx.parameters_as(CompressibleFluidsParameters)
    reference = (parameters.reference or CompressibleReferenceSpec()).model_copy(
        update={"velocity": 0.0}
    )
    return parameters.model_copy(update={"reference": reference})


# ---- weakly compressible smokes: single-mode Taylor-Green ----
class SingleModeIC(InitialConditions):
    """
    The wavenumber of the mode.

    The amplitude is ``velocity`` or the freestream speed.
    """

    k: int = 1
    """The number of periods of the mode across the box."""


@initializer(
    "minimal_weakly",
    "minimal_weakly_re5000",
    "minimal_weakly_re10000",
    "minimal_stabilizer",
    "control_forcing_ramp",
    "control_forcing_pulse",
    "minimal_random_modes",
    "minimal_weakly_optimal",
    initial_conditions=SingleModeIC,
)
def init_single_mode(
    solver: KineticSolver, ctx: InitializeContext, ic: SingleModeIC
) -> Fields:
    """
    Paint a single-mode Taylor-Green velocity on a uniform density.

    The velocity is ``amplitude (sin kx cos ky, -cos kx sin ky)`` on the periodic box
    ``[0, 2 pi)^2``. The amplitude is ``velocity`` of the initial conditions, else the
    freestream speed. The density is the stated density, else the reference density,
    else 1. The temperature is the constant temperature of the physics. The track of a
    driven case, or its forcing law, does the rest.

    Args:
        solver: The solver that the state is painted for. It gives the physics, the grid
            and the precision.
        ctx: The case facts. They give the reference state.
        ic: The wavenumber and the stated amplitude and density.

    Returns:
        The fields of the initial state.
    """
    amplitude = (
        ic.velocity
        if ic.velocity is not None
        else float(freestream_speed(solver.physics))
    )
    background = reference_state(solver, ctx, "density", stated=ic.density, default=1.0)

    def observables(*cell_centres: torch.Tensor) -> dict[str, torch.Tensor | float]:
        # The cell centres of the periodic box [0, 2 pi)^2.
        x, y = (2.0 * math.pi * s for s in box_fractions(solver, *cell_centres))
        density = torch.full_like(x, background)
        return {
            "density": density,
            "velocity": amplitude
            * torch.stack(
                [
                    torch.sin(ic.k * x) * torch.cos(ic.k * y),
                    -torch.cos(ic.k * x) * torch.sin(ic.k * y),
                ],
                dim=-1,
            ),
            "temperature": constant_temperature(
                solver.physics, density[None, None]
            ).item(),
        }

    return paint_observables(solver, ctx, observables)


@initializer("finite_volume_weakly_compressible_2d", initial_conditions=SingleModeIC)
def init_finite_volume_weakly_compressible_2d(
    solver: KineticSolver, ctx: InitializeContext, ic: SingleModeIC
) -> Fields:
    """
    Paint the Taylor-Green seed of ``minimal_weakly`` for the DUGKS.

    The function paints the seed with ``init_single_mode`` and hands its observables to the
    solver, which builds the populations.

    Args:
        solver: The solver of the case, a DUGKS one.
        ctx: The case facts. They give the reference state.
        ic: The wavenumber and the stated amplitude and density.

    Returns:
        The fields with the observables of the seed. The rollout seeds the populations.
    """
    seed = init_single_mode.paint(solver, ctx, ic)
    assert isinstance(seed, Fields)
    observables = seed.observables
    density = observables["density"]
    fields = solver.initialize_from_primitives(
        {
            "density": density,
            "velocity": observables["velocity"],
            "temperature": observables["temperature"] * torch.ones_like(density),
        }
    )
    return fields


def track_gaussian_pulse(
    x: float, *, peak: float, width: float, height: float = 1.0
) -> float:
    """
    Return the value of a Gaussian pulse of the clock.

    The cases of the group name it as a runtime-control track
    (``type: gaussian_pulse``).

    Args:
        x: The clock value.
        peak: The clock value of the maximum.
        width: The standard deviation of the pulse, in the units of ``x``.
        height: The value at the peak.

    Returns:
        The value ``height * exp(-0.5 ((x - peak) / width)^2)``.
    """
    return height * math.exp(-0.5 * ((x - peak) / width) ** 2)
