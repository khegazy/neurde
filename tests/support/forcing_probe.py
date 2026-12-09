# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Uniform-cell helpers for finite-volume forcing moment regression tests.

The energy population source is `neurde.forcing.energy_population`.
"""

from __future__ import annotations

from collections.abc import MutableMapping
from dataclasses import dataclass

import torch
from neurde.forcing.energy_population import energy_population_source
from neurde.kinetic.gauge import FixedGauge
from neurde.lattice import Lattice
from neurde.physics_schemes.compressible_fluids.physics import CompressibleFluids
from neurde.solver.finite_volume.physics.compressible_fluids import (
    ENERGY_POPULATION_FACTOR,
    FiniteVolumeCompressibleFluids,
)
from neurde.solver.finite_volume.populations.kinetics import Kinetics
from neurde.solver.finite_volume.populations.population_map import PopulationLatticeMap
from tests.support.finite_volume import finite_volume_kinetics
from tests.support.physics import physics_for
from torch import Tensor

LBM_ENERGY_IBM_POPULATION_FACTOR = 2.0
"""The factor of the Lattice Boltzmann energy immersed-boundary population source: the
one a finite-volume solver ``alpha`` must be set to for the two to inject the same energy."""


@dataclass(frozen=True, slots=True)
class UniformCellState:
    """Equilibrated populations on a uniform grid patch."""

    rho: Tensor
    u: Tensor
    temperature: Tensor
    f: Tensor
    g: Tensor
    peculiar_f: Tensor
    static_weights: Tensor


def uniform_equilibrium_cell(
    *,
    lattice: Lattice,
    spatial_shape: tuple[int, ...],
    Cv: float,
    lattice_D: float,
    rho_value: float = 1.0,
    temperature_value: float = 0.6,
    dtype: torch.dtype = torch.float64,
    device: torch.device | None = None,
) -> UniformCellState:
    dev = device or torch.device("cpu")
    spatial = spatial_shape
    rho = torch.full((1, 1, *spatial), rho_value, dtype=dtype, device=dev)
    temperature = torch.full_like(rho, temperature_value)
    u = torch.zeros(1, int(lattice.D), *spatial, dtype=dtype, device=dev)
    if u.shape[1] != lattice.D:
        raise ValueError("velocity channels must match lattice.D")
    static_weights = lattice.static_weights
    kinetics = finite_volume_kinetics(
        f_lattice=lattice,
        parameters={
            "prandtl": 0.71,
            "specific_heat_ratio": 1.0 + 1.0 / Cv,
            "dynamic_viscosity": 0.1,
            "R_specific": 1.0,
        },
    )
    equilibria = kinetics.equilibrium_populations(
        {"density": rho, "velocity": u, "temperature": temperature}
    )
    f, g = equilibria["ft"], equilibria["gt"]
    peculiar_f = lattice.peculiar_velocities(
        torch.zeros_like(u), torch.full_like(temperature, lattice.reference_temperature)
    )
    return UniformCellState(
        rho=rho,
        u=u,
        temperature=temperature,
        f=f,
        g=g,
        peculiar_f=peculiar_f,
        static_weights=static_weights,
    )


def inject_energy_source(
    g: Tensor,
    static_weights: Tensor,
    energy_source_density: Tensor,
    *,
    alpha: float = ENERGY_POPULATION_FACTOR,
) -> Tensor:
    """Apply unprefactored ``S^g`` to ``g`` populations (test helper)."""
    sg = energy_population_source(energy_source_density, static_weights, alpha=alpha)
    return g + sg


def _probe_kinetics(Cv: float) -> Kinetics:
    """The kinetics of a finite-volume solver ideal gas with ``R_specific = 1``, so ``C_v = 1 / (gamma - 1)``."""
    physics = physics_for(
        FiniteVolumeCompressibleFluids,
        {
            "prandtl": 0.71,
            "specific_heat_ratio": 1.0 + 1.0 / Cv,
            "dynamic_viscosity": 0.1,
            "R_specific": 1.0,
        },
    )
    return Kinetics(
        numeric=physics.numeric,
        physics=physics,
        lattice_map=PopulationLatticeMap.single(physics.lattice),
        gauge=FixedGauge(physics.lattice.reference_temperature),
        equilibria={},
    )


def recover_observables_from_populations(
    *,
    Cv: float,
    f: Tensor,
    g: Tensor,
    peculiar_f: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    kinetics = _probe_kinetics(Cv)
    observables = kinetics.observables_from_populations(
        kinetics.by_label(f, g), peculiar_f
    )
    return observables["density"], observables["velocity"], observables["temperature"]


def specific_energy_from_populations(
    *,
    Cv: float,
    f: Tensor,
    g: Tensor,
    peculiar_f: Tensor,
) -> Tensor:
    _, velocity, temperature = recover_observables_from_populations(
        Cv=Cv, f=f, g=g, peculiar_f=peculiar_f
    )
    return Cv * temperature + 0.5 * (velocity * velocity).sum(dim=1, keepdim=True)


def delta_specific_energy_from_g_injection(
    state: UniformCellState,
    *,
    Cv: float,
    energy_source_density: Tensor,
    alpha: float,
) -> Tensor:
    e0 = specific_energy_from_populations(
        Cv=Cv,
        f=state.f,
        g=state.g,
        peculiar_f=state.peculiar_f,
    )
    g2 = inject_energy_source(
        state.g,
        state.static_weights,
        energy_source_density,
        alpha=alpha,
    )
    e1 = specific_energy_from_populations(
        Cv=Cv,
        f=state.f,
        g=g2,
        peculiar_f=state.peculiar_f,
    )
    return e1 - e0


__all__ = [
    "ENERGY_POPULATION_FACTOR",
    "LBM_ENERGY_IBM_POPULATION_FACTOR",
    "UniformCellState",
    "delta_specific_energy_from_g_injection",
    "inject_energy_source",
    "recover_observables_from_populations",
    "specific_energy_from_populations",
    "uniform_equilibrium_cell",
]


def apply_conservative_observable_sources(
    observables: MutableMapping[str, Tensor],
    *,
    physics: CompressibleFluids,
    dt: float,
    momentum: Tensor | None = None,
    energy: Tensor | None = None,
) -> bool:
    """
    The Eulerian reference: ``u += (dt/ρ) F`` and ``e += (dt/ρ) S`` on ``observables``
    in place, which the population sources of the finite-volume step must reproduce.

    Returns whether any source was applied.
    """
    if momentum is None and energy is None:
        return False

    velocity = observables["velocity"]
    density = observables["density"]
    dt_t = torch.as_tensor(dt, device=velocity.device, dtype=velocity.dtype)
    while dt_t.ndim < velocity.ndim:
        dt_t = dt_t.unsqueeze(-1)
    rho = physics.numeric.clamp_floor(density)

    if momentum is not None:
        observables["velocity"] = velocity + (dt_t / rho) * momentum

    if energy is not None:
        velocity = observables["velocity"]
        specific_energy = observables.get("specific_energy")
        if specific_energy is None:
            temperature = observables.get("temperature")
            if temperature is None:
                raise KeyError(
                    "thermal grid sources require observables['specific_energy'] "
                    "or observables['temperature']"
                )
            specific_energy = physics.get_specific_energy(velocity, temperature)
        observables["specific_energy"] = specific_energy + (dt_t / rho) * energy
        observables["temperature"] = physics.get_temperature_from_energy(
            observables["velocity"],
            observables["specific_energy"],
        )
        if "pressure" in observables:
            observables["pressure"] = physics.get_pressure(observables)

    return True
