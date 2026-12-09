# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""`neurde/kinetic/equilibria.py`: the equilibria of the fixed gauge and the heat
capacity the energy population carries."""

from __future__ import annotations

import pytest
import torch
from neurde.kinetic.equilibria import nontranslational_capacity
from tests.support.finite_volume import finite_volume_kinetics

CV_DIATOMIC = 2.5
GAS = {
    "prandtl": 0.71,
    "specific_heat_ratio": 1.4,
    "dynamic_viscosity": 0.1,
    "R_specific": 1.0,
}


@pytest.mark.parametrize(
    ("Cv", "D"), [(CV_DIATOMIC, 2.0), (CV_DIATOMIC, 3.0), (1.5, 1.0)]
)
def test_the_energy_population_carries_the_capacity_the_translation_leaves(
    Cv: float, D: float
) -> None:
    """``D/2`` of ``C_v`` is already in ``sum |v|^2 f / 2``, so ``g`` carries ``C_v - D/2``."""
    assert nontranslational_capacity(Cv, D) == Cv - D / 2


def test_the_energy_equilibrium_sums_to_that_capacity_times_density_and_temperature() -> (
    None
):
    """The weights sum to one, so ``sum g^eq = (C_v - D/2) rho T``; the mass equilibrium
    sums to ``rho``. Both are the physics' own components, run on the observables."""
    kinetics = finite_volume_kinetics(parameters=GAS)
    rho = torch.tensor([[[0.7, 1.3]]], dtype=torch.float64)
    T = torch.tensor([[[2.0, 0.5]]], dtype=torch.float64)
    u = torch.tensor([[[0.1, -0.2], [0.0, 0.3]]], dtype=torch.float64)

    out = kinetics.equilibrium_populations(
        {"density": rho, "temperature": T, "velocity": u}
    )

    expected = nontranslational_capacity(kinetics.Cv, 2.0) * rho * T
    torch.testing.assert_close(
        out["gt"].sum(dim=1, keepdim=True), expected, rtol=1e-14, atol=0.0
    )
    torch.testing.assert_close(
        out["ft"].sum(dim=1, keepdim=True), rho, rtol=1e-14, atol=0.0
    )
