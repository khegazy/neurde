# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""Per-case initial conditions of the 3-D Taylor-Green vortex cases."""

from __future__ import annotations

import math

import pytest
import torch
from neurde.initialization.loader import run_initialize
from neurde.simulation.access import kinetic_solver_of
from tests.support.assertions import present
from tests.support.cases import compose_case
from tests.support.solvers import build_solver


@pytest.mark.parametrize(
    "case",
    [
        "taylor_green_vortex/Re-1600_Ma-1en1_3d",
    ],
)
def test_3d_tgv_initialize(case: str) -> None:
    run_cfg = compose_case(
        case,
        [
            "case.discretization.spatial.grid=[8,8,8]",
            "case.discretization.temporal.grid=10",
        ],
    )
    solver, discretization = build_solver(run_cfg)
    fields = run_initialize(kinetic_solver_of(solver), run_cfg, discretization).fields
    grid = tuple(present(discretization.spatial.grid))
    # The seeded entropic scale, which the entropic collision declares, is the only
    # mesoscopic leaf an observable-only IC paints.
    assert set(fields.mesoscopic) == {"entropic_scale"}
    assert len(fields.dists) == 0
    assert fields.observables["density"].shape == (1, 1, *grid)
    assert fields.observables["velocity"].shape == (1, 3, *grid)
    assert torch.max(torch.abs(fields.observables["velocity"][0, 2])).item() == 0.0
    assert fields.mesoscopic["entropic_scale"].shape == (1, 1, *grid)


@pytest.mark.parametrize("cells", [8, 16, 32])
def test_the_3d_case_has_the_reynolds_number_of_the_benchmark(cells: int) -> None:
    """Brachet's Re is ``U (N / 2 pi) / nu``, on the box over 2 pi, at every grid."""
    run_cfg = compose_case(
        "taylor_green_vortex/Re-1600_Ma-1en1_3d",
        [f"case.discretization.spatial.grid=[{cells},{cells},{cells}]"],
    )
    solver, _ = build_solver(run_cfg)
    kinetic = kinetic_solver_of(solver)
    speed = 0.1 * math.sqrt(kinetic.lattice.reference_temperature)
    nu = float(present(kinetic.physics.kinematic_viscosity_lattice))

    assert speed * (cells / (2 * math.pi)) / nu == pytest.approx(1600.0, rel=1e-12)
