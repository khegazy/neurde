# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/units/scale_report.py`: the report is the one producer of the characteristic
scales, and carries the physics' pressure policy.

Introducing it was a pure refactor, so a report built from a scales dict returns that
dict EXACTLY (compared with ``==``, not isclose: the downstream normalization is
bit-exact-regression-guarded) and derives self-consistent conversion factors.
A solver back-fills ``pressure_policy`` from the physics, including when the physics
declares none.
"""

from __future__ import annotations

import json
import math

import pytest
from hypothesis import given, settings
from neurde.physics_schemes.base.pressure import PressureConvention
from neurde.simulation.access import kinetic_solver_of
from neurde.units import ConversionFactors, ScaleReport
from tests.support import strategies as st_k
from tests.support.assertions import present
from tests.support.cases import CASE_MHD_ORSZAG, CASE_TGV_RE50K
from tests.support.solvers import solver_for


@pytest.mark.property
@given(scales=st_k.characteristic_scales(), dim=st_k.spatial_dimensions())
@settings(max_examples=30)
def test_conversion_factors_consistent_with_scales(
    scales: dict[str, float], dim: int
) -> None:
    report = ScaleReport.from_characteristic_scales(
        characteristic_scales=scales, dim=dim, unit_system="SI"
    )

    factors: ConversionFactors = report.conversion
    assert factors.C_x == scales["length"]
    assert factors.C_t == scales["time"]
    assert factors.C_T == scales["temperature"]
    # The density reference is mass / length**dim: the density scale factor.
    assert factors.C_rho == pytest.approx(scales["mass"] / scales["length"] ** dim)
    assert report.density_reference == pytest.approx(factors.C_rho)


def test_json_roundtrip_preserves_scales() -> None:
    scales = {"mass": 8.0, "length": 2.0, "time": 0.5, "temperature": 1.0}
    report = ScaleReport.from_characteristic_scales(
        characteristic_scales=scales, dim=3, unit_system="lattice"
    )

    payload = json.loads(report.to_json())

    assert payload["characteristic_scales"] == scales
    assert payload["unit_system"] == "lattice"
    assert set(payload["conversion"]) == {
        "C_x",
        "C_t",
        "C_rho",
        "C_T",
        "C_u",
        "C_nu",
        "C_p",
    }


def test_solver_plan_carries_pressure_policy() -> None:
    """The solver back-fills the report's ``pressure_policy`` from the physics, and the
    lattice Taylor-Green case engages no p_ref."""
    solver = solver_for(
        CASE_TGV_RE50K,
        "++case.discretization.spatial.grid=[16,16]",
        "++case.discretization.temporal.grid=4",
    )

    report = solver.scale_report

    assert report is not None
    assert report.pressure_policy == "fluctuation_referenced"
    assert report.p_ref is None
    assert kinetic_solver_of(solver).physics.pressure_reference is None
    assert math.isfinite(report.density_reference)


def test_plan_declares_no_policy_for_a_pressure_free_physics() -> None:
    """
    A physics that records no pressure leaves ``pressure_policy`` None, also through
    serialization (which is what a reader sees).

    The report is built before the physics exists, so it once defaulted to
    ``"absolute"`` and kept that when the physics declared no convention: for MHD and
    shallow water, which emit no ``pressure`` observable, the metadata then claimed the
    file's pressure was absolute, indistinguishable from a genuine absolute-pressure
    run. The physics' declaration is authoritative, including when it is ``None``.
    """
    solver = solver_for(
        CASE_MHD_ORSZAG,
        "++case.discretization.spatial.grid=[16,16]",
        "++case.discretization.temporal.grid=2",
    )

    report = solver.scale_report

    assert (
        kinetic_solver_of(solver).physics.pressure_convention is PressureConvention.NONE
    )
    assert present(report).pressure_policy is None
    assert json.loads(present(report).to_json())["pressure_policy"] is None
