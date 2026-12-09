# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
What a built solver's report holds: the lattice numbers, the stated similarity and the
reference scales of a real case, the startup rows they feed, and the state row of a
weakly compressible rollout.

The numbers are typed from their definitions: ``u_l = Ma c_s`` with ``c_s^2 = 1/3``,
``nu_l = u_l N / Re``, ``tau = 1/2 + 3 nu_l`` on D2Q9.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from neurde.simulation.access import kinetic_solver_of
from neurde.solver.base import BaseSolver
from neurde.units import SimilarityParameters
from neurde.units.validation import ValidationReport
from tests.support.cases import (
    CASE_ACOUSTIC_MONOPOLE,
    CASE_MHD_ORSZAG,
    CASE_SWE_TEST_RUN,
    CASE_TGV_RE50K,
    compose_case,
)
from tests.support.fields import initial_fields
from tests.support.solvers import (
    build_solver,
    solver_for,
    startup_validation_report,
)

GRID = "++case.discretization.spatial.grid=[16,16]"
STEPS = "++case.discretization.temporal.grid=2"
THETA = 1.0 / 3.0
CS = math.sqrt(THETA)


def rows(solver: BaseSolver) -> dict[str, str]:
    """Each row of the solver's startup report: its status, by name."""
    report = startup_validation_report(solver)
    assert isinstance(report, ValidationReport)
    return {row.name: row.status for row in report.results}


def test_a_weakly_compressible_report_holds_the_lattice_numbers_of_its_setup() -> None:
    solver = solver_for(CASE_TGV_RE50K, GRID, STEPS)
    report = solver.scale_report
    assert report is not None

    u_l = 0.1 * CS
    nu_l = u_l * 16 / 50000.0
    assert report.lattice == pytest.approx(
        {
            "reference_temperature": THETA,
            "nu_l": nu_l,
            "nu_relax_l": nu_l,
            "tau1": 0.5 + nu_l / THETA,
            "u_l": u_l,
            # the length its Reynolds number is measured on, in cells: the domain's
            "L_l": 16.0,
        },
        rel=1e-12,
    )
    assert report.similarity.reynolds == 50000.0
    assert report.similarity.mach == pytest.approx(0.1)
    assert report.similarity.knudsen == pytest.approx(0.1 / 50000.0)


def test_the_checks_that_read_the_lattice_numbers_run_at_startup() -> None:
    statuses = rows(solver_for(CASE_TGV_RE50K, GRID, STEPS))
    assert statuses == {
        "tau1": "PASS",
        "u_l": "PASS",
        "Re round-trip": "PASS",
        "openlb_parity": "PASS",
        "grid": "PASS",
        "isothermal_consistency": "PASS",
        "bgk_stability": "PASS",
    }


@pytest.mark.parametrize(
    ("mach", "status"), [(0.3, "WARN"), (0.8, "FAIL")], ids=["compressible", "unstable"]
)
def test_a_stated_mach_past_a_limit_is_reported_at_startup(
    mach: float, status: str
) -> None:
    """Mach 0.3 is a density variation of 4.5 %, over the 0.5 % tolerance; at Mach 0.8
    the lattice speed 0.46 is past the stable speed 0.4226 of the equilibrium."""
    solver = solver_for(
        CASE_TGV_RE50K, GRID, STEPS, f"++case.physics.parameters.mach={mach}"
    )
    assert rows(solver)["u_l"] == status


def test_the_magnetic_field_of_mhd_has_a_time_scale() -> None:
    report = solver_for(CASE_MHD_ORSZAG, GRID, STEPS).scale_report
    assert report is not None
    assert report.lattice["tau_mag"] > 0.5
    assert rows(solver_for(CASE_MHD_ORSZAG, GRID, STEPS))["tau_mag"] == "PASS"


def test_an_acoustic_report_has_a_viscosity_and_no_flow() -> None:
    report = solver_for(CASE_ACOUSTIC_MONOPOLE).scale_report
    assert report is not None
    assert set(report.lattice) == {
        "reference_temperature",
        "nu_l",
        "nu_relax_l",
        "tau1",
    }
    assert report.lattice["tau1"] == pytest.approx(
        0.5 + report.lattice["nu_relax_l"] / THETA, rel=1e-12
    )
    assert report.similarity == SimilarityParameters()


def test_shallow_water_states_a_time_scale_only_where_it_is_constant() -> None:
    """In the lattice pressure split the time is ``nu / theta``; in the depth split it
    depends on the height, which the state says."""
    constant = solver_for(CASE_SWE_TEST_RUN).scale_report
    depth = solver_for("shallow_water/lbm_jet").scale_report
    assert constant is not None and depth is not None
    assert "tau1" in constant.lattice
    assert set(depth.lattice) == {"reference_temperature"}
    assert depth.similarity.froude is not None


def test_a_compressible_report_has_the_reference_scales_the_case_states() -> None:
    report = solver_for("flow_around_objects/cylinder").scale_report
    assert report is not None
    assert report.lattice == {}
    assert report.similarity.mach == pytest.approx(1.8)
    assert report.similarity.prandtl is not None
    assert {"density", "temperature"} <= set(report.physical)


@pytest.mark.parametrize(
    ("mach", "status"),
    [(0.1, "PASS"), (0.3, "WARN"), (0.8, "FAIL")],
    ids=["at the tolerance", "compressible", "unstable"],
)
def test_a_weakly_compressible_rollout_checks_its_fastest_speed(
    mach: float, status: str
) -> None:
    """
    The initial state of the case is at Mach *mach*; the row is the same one the startup
    report has, read off the state.

    Mach 0.1 is a density variation of exactly the 0.5 % tolerance, which is within it.
    """
    run_cfg = compose_case(
        CASE_TGV_RE50K, [GRID, STEPS, f"++case.physics.parameters.mach={mach}"]
    )
    solver, _ = build_solver(run_cfg)
    fields = initial_fields(run_cfg, solver)

    (row,) = kinetic_solver_of(solver).physics.rollout_checks(fields)

    assert row.name == "u_max"
    assert row.status == status
    # The vortex's peak speed is at ``mach * CS``, between cell centres: the fastest cell
    # centre of the 16 by 16 box is the state's.
    centres = (np.arange(16) + 0.5) * 2.0 * np.pi / 16
    x, y = np.meshgrid(centres, centres, indexing="ij")
    sampled = np.sqrt(np.sin(x) ** 2 * np.cos(y) ** 2 + np.cos(x) ** 2 * np.sin(y) ** 2)
    assert row.value == pytest.approx(mach * CS * sampled.max(), rel=1e-6)
