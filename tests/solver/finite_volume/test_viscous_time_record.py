# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
What a finite-volume run records of the relaxation it applied
(`neurde.fields.variables.spec.viscous_time`): the viscous time of each population, and
the heat flux's of a gas, in the case's units.

The lattice step records the same quantity
(`tests/physics_schemes/test_physics_contract.py`).
"""

from __future__ import annotations

import pytest
import torch
from neurde.fields.variables.names import viscous_time_key
from tests.solver.finite_volume.test_physical_units import sod_rollout
from tests.support.cases import SOD_EOS_TEMPERATURE_SCALE, compose_case
from tests.support.fields import initial_fields
from tests.support.solvers import build_finite_volume
from tests.support.unit_cases import anchor_factors

CASE = "testing/finite_volume_2d_uniform"
MU = 1e-2


@pytest.mark.parametrize("prandtl", (1.0, 0.5))
def test_each_population_records_mu_over_p_and_the_heat_flux_that_over_pr(
    prandtl: float,
) -> None:
    """A box of unit density and temperature (``R = 1``): ``t = mu / p = mu`` for the
    mass and the energy population alike, and the heat flux relaxes at ``t / Pr``."""
    run_cfg = compose_case(
        CASE,
        [
            "case.discretization.spatial.grid=[8,8]",
            f"case.physics.parameters.dynamic_viscosity={MU}",
            f"case.physics.parameters.prandtl={prandtl}",
        ],
    )
    solver = build_finite_volume(run_cfg)
    with torch.no_grad():
        fields = solver(
            initial_fields(run_cfg, solver), pred_length=2, save_results=False
        )

    for label in ("ft", "gt"):
        torch.testing.assert_close(
            fields.mesoscopic[viscous_time_key(label)],
            torch.full((1, 1, 8, 8), MU, dtype=torch.float64),
        )
    torch.testing.assert_close(
        fields.mesoscopic["thermal_time"],
        torch.full((1, 1, 8, 8), MU / prandtl, dtype=torch.float64),
    )


def test_a_physical_run_records_its_relaxation_times_in_its_units() -> None:
    """They are times: the solver takes the same steps and holds the same numbers, and the
    case's units are the lattice run's times the time factor, as the clock's are."""
    _, lattice = sod_rollout("lattice")
    solver, physical = sod_rollout("SI")
    factor = anchor_factors("SI", 1, temperature_scale=SOD_EOS_TEMPERATURE_SCALE)[
        "time"
    ]

    assert factor != 1.0
    for label in ("ft", "gt"):
        name = viscous_time_key(label)
        assert float(lattice.mesoscopic[name].max()) > 0.0
        torch.testing.assert_close(
            physical.mesoscopic[name], lattice.mesoscopic[name], rtol=1e-9, atol=0.0
        )
        torch.testing.assert_close(
            solver.value_in_case_units(name, physical.mesoscopic[name]),
            lattice.mesoscopic[name] * factor,
            rtol=1e-9,
            atol=0.0,
        )
