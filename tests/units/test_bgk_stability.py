# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The ``bgk_stability`` row of the startup validation.

The grid derivation sizes a grid so that tau is at least ``bgk_stable_tau``
(Sterling & Chen 1996). A grid that a case states has to meet the same bound, or the
run starts with no row that says so. The reference is the walkthrough case: Re = 1000,
Ma = 0.2, where the optimizer needs 118.4 cells.
"""

from __future__ import annotations

import pytest
from neurde.api.boundaries import BoundaryConditions, PeriodicAxes
from neurde.api.closures import PolynomialClosure
from neurde.api.collisions import BGKCollision, MRTCollision
from neurde.api.config import (
    DiscretizationConfig,
    LatticeConfig,
    SimulationConfig,
    SolverRunConfig,
    SpatialDiscretizationConfig,
    TemporalDiscretizationConfig,
    UnitsConfig,
)
from neurde.api.physics import (
    WeaklyCompressibleParameters,
    WeaklyCompressiblePhysicsConfig,
)
from neurde.api.solvers import LBMSolverConfig
from neurde.units.error_models import lattice_mach
from neurde.units.validation import CheckResult
from tests.support.assertions import present
from tests.support.solvers import build_solver, startup_validation_report

REYNOLDS = 1000.0
BOUND_CELLS = 118.4


def _startup_rows(
    cells: int, mach: float = 0.2, collision: BGKCollision | MRTCollision | None = None
) -> dict[str, CheckResult]:
    case = SimulationConfig(
        id="bgk_stability",
        group=None,
        units=UnitsConfig(system="lattice", validation="warn"),
        discretization=DiscretizationConfig(
            spatial=SpatialDiscretizationConfig(grid=[cells, cells], resolution=1),
            temporal=TemporalDiscretizationConfig(grid=1, resolution=1),
        ),
        physics=WeaklyCompressiblePhysicsConfig(
            parameters=WeaklyCompressibleParameters(reynolds=REYNOLDS, mach=mach)
        ),
        lattice=LatticeConfig(type="D2Q9"),
        solver=LBMSolverConfig(),
        collision=collision or BGKCollision(),
        equilibrium_closure={"F": PolynomialClosure()},
        boundary_conditions=BoundaryConditions(Periodic=PeriodicAxes(axes=("x", "y"))),
    )
    solver, _ = build_solver(SolverRunConfig(simulation=case))
    report = present(startup_validation_report(solver))
    return {row.name: row for row in report.results}


def test_a_grid_below_the_stable_tau_warns_where_the_optimizer_would_have_refused() -> (
    None
):
    row = _startup_rows(64)["bgk_stability"]

    assert row.status == "WARN"
    assert row.value is not None and 0.5 < row.value < 0.54
    assert "119" in (row.remediation or "")


@pytest.mark.parametrize("cells", [119, 120, 200])
def test_a_grid_at_or_above_the_bound_passes(cells: int) -> None:
    assert cells >= BOUND_CELLS

    assert _startup_rows(cells)["bgk_stability"].status == "PASS"


def test_the_row_names_the_mach_number_and_the_resolution_as_the_fixes() -> None:
    fix = present(_startup_rows(64)["bgk_stability"].remediation)

    assert "raise N" in fix and "Mach number" in fix
    assert "does not set tau directly" in fix


def test_a_collision_that_is_not_single_relaxation_bgk_says_it_is_not_checked() -> None:
    row = _startup_rows(64, collision=MRTCollision(basis="hermite"))["bgk_stability"]

    assert row.status == "PASS"
    assert row.message.startswith("not applied:") and "MRT" in row.message


def test_the_stable_speed_is_the_same_mach_number_as_the_u_l_row() -> None:
    """Above ``sqrt(3) - 1`` the ``u_l`` row fails and this row does not repeat it."""
    rows = _startup_rows(145, mach=0.8)

    assert rows["u_l"].status == "FAIL"
    assert "bgk_stability" not in rows
    assert lattice_mach(present(rows["u_l"].value), 1 / 3) == pytest.approx(0.8)
