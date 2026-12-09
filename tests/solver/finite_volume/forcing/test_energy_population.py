# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The energy population source (`neurde/forcing/energy_population.py`) at the finite-volume
factor."""

from __future__ import annotations

import torch
from neurde.forcing.energy_population import energy_population_source
from neurde.solver.finite_volume.physics.compressible_fluids import (
    ENERGY_POPULATION_FACTOR,
)
from tests.support.forcing_audit import (
    discrete_population_moments,
    max_abs,
    node_velocities,
)
from tests.support.forcing_probe import (
    LBM_ENERGY_IBM_POPULATION_FACTOR,
    delta_specific_energy_from_g_injection,
)


def test_g_injection_alpha1_matches_total_energy_bump(uniform_cell):
    S = torch.full((1, 1, 4, 4), 0.05, dtype=torch.float64)
    de = delta_specific_energy_from_g_injection(
        uniform_cell,
        Cv=1.0,
        energy_source_density=S,
        alpha=ENERGY_POPULATION_FACTOR,
    )
    assert torch.allclose(de, S / uniform_cell.rho, rtol=0, atol=1e-12)


def test_lbm_factor2_doubles_finite_volume_delta_e(uniform_cell):
    S = torch.full((1, 1, 4, 4), 0.05, dtype=torch.float64)
    de_lbm = delta_specific_energy_from_g_injection(
        uniform_cell,
        Cv=1.0,
        energy_source_density=S,
        alpha=LBM_ENERGY_IBM_POPULATION_FACTOR,
    )
    de_finite_volume = delta_specific_energy_from_g_injection(
        uniform_cell,
        Cv=1.0,
        energy_source_density=S,
        alpha=ENERGY_POPULATION_FACTOR,
    )
    assert torch.allclose(de_lbm, 2.0 * de_finite_volume, rtol=0, atol=1e-12)


def test_energy_population_source_sum_is_alpha_times_s(uniform_cell):
    S = torch.full((1, 1, 4, 4), 0.03, dtype=torch.float64)
    sg = energy_population_source(
        S, uniform_cell.static_weights, alpha=ENERGY_POPULATION_FACTOR
    )
    assert torch.allclose(sg.sum(dim=1), S, rtol=0, atol=1e-12)


def test_energy_zeroth_moment_on_g(uniform_cell_reference_t, d2q16_lattice):
    cell = uniform_cell_reference_t
    S = torch.full_like(cell.rho, 0.03)
    sg = energy_population_source(
        S, cell.static_weights, alpha=ENERGY_POPULATION_FACTOR
    )
    xi = node_velocities(d2q16_lattice, cell.u, cell.temperature)
    moments = discrete_population_moments(sg, xi)
    assert torch.allclose(moments.zeroth, S, rtol=0, atol=1e-12)
    assert max_abs(moments.momentum) < 1e-12
