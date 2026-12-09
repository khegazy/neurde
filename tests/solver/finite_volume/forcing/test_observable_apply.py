# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The Eulerian observable update from force and energy source densities
(`tests.support.forcing_probe.apply_conservative_observable_sources`), on a real compressible
physics: what the population sources must reproduce."""

from __future__ import annotations

import pytest
import torch
from tests.support.finite_volume_solver import uniform_gas_cell
from tests.support.forcing_probe import (
    apply_conservative_observable_sources,
    delta_specific_energy_from_g_injection,
)
from tests.support.physics import lattice
from tests.support.solvers import compressible_physics, solver_for, solver_units


def _observables() -> dict[str, torch.Tensor]:
    shape = (1, 1, 4, 4)
    return {
        "velocity": torch.zeros(1, 2, 4, 4, dtype=torch.float64),
        "density": torch.ones(shape, dtype=torch.float64),
        "temperature": torch.full(shape, 0.5, dtype=torch.float64),
    }


def test_momentum_source_accelerates_velocity_by_dt_over_density() -> None:
    solver = solver_for("testing/minimal_compressible")
    observables = _observables()
    force = torch.ones(1, 2, 4, 4, dtype=torch.float64)

    with solver_units(solver):
        applied = apply_conservative_observable_sources(
            observables, physics=compressible_physics(solver), dt=0.1, momentum=force
        )

    assert applied
    torch.testing.assert_close(observables["velocity"], 0.1 * force)


def test_energy_source_raises_the_temperature_it_is_derived_from() -> None:
    solver = solver_for("testing/minimal_compressible")
    observables = _observables()
    energy = torch.ones(1, 1, 4, 4, dtype=torch.float64)

    with solver_units(solver):
        physics = compressible_physics(solver)
        before = physics.get_specific_energy(
            observables["velocity"], observables["temperature"]
        )
        applied = apply_conservative_observable_sources(
            observables, physics=physics, dt=0.1, energy=energy
        )

    assert applied
    torch.testing.assert_close(observables["specific_energy"], before + 0.1 * energy)
    assert bool((observables["temperature"] > 0.5).all())


def test_no_source_applies_nothing() -> None:
    solver = solver_for("testing/minimal_compressible")
    observables = _observables()

    assert not apply_conservative_observable_sources(
        observables, physics=compressible_physics(solver), dt=0.1
    )
    assert bool((observables["velocity"] == 0).all())


def test_apply_energy_requires_temperature_or_specific_energy() -> None:
    solver = solver_for("testing/minimal_compressible")
    observables = {
        "velocity": torch.zeros(1, 2, 4, 4, dtype=torch.float64),
        "density": torch.ones(1, 1, 4, 4, dtype=torch.float64),
    }

    with pytest.raises(KeyError, match="specific_energy"):
        apply_conservative_observable_sources(
            observables,
            physics=compressible_physics(solver),
            dt=0.1,
            energy=torch.ones(1, 1, 4, 4, dtype=torch.float64),
        )


def test_the_total_energy_update_matches_the_unit_alpha_g_population_injection() -> (
    None
):
    """Adding ``S`` to the observables is what injecting ``S`` into ``g`` does to ``e``."""
    solver = solver_for("testing/minimal_compressible")
    cell = uniform_gas_cell(lattice("D2Q16"), cv=1.0)
    source = torch.full((1, 1, 4, 4), 0.04, dtype=torch.float64)
    observables = {
        "velocity": cell.u.clone(),
        "density": cell.rho.clone(),
        "temperature": cell.temperature.clone(),
    }

    with solver_units(solver):
        physics = compressible_physics(solver)
        before = physics.get_specific_energy(
            observables["velocity"], observables["temperature"]
        )
        apply_conservative_observable_sources(
            observables, physics=physics, dt=1.0, energy=source
        )

    injected = delta_specific_energy_from_g_injection(
        cell, Cv=1.0, energy_source_density=source, alpha=1.0
    )
    torch.testing.assert_close(
        observables["specific_energy"] - before, injected, rtol=0.0, atol=1e-12
    )
