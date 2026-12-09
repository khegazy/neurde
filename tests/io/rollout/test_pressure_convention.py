# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`PRESSURE_CONVENTION_ATTR` (`neurde/io/rollout/attrs.py`): every recorder persists which
convention the file's ``pressure`` observable follows.

``fluctuation_referenced`` (weakly compressible, acoustic) or ``absolute`` (compressible);
a physics that records no pressure leaves it out. The convention is a property of the
physics. The removed background constant is NOT archived by either backend: it is
``cs^2 rho0`` in LATTICE units, so it moves with the grid resolution instead of
describing the physics, and persisting it would present a discretization artifact as
physical metadata.
"""

from __future__ import annotations

from typing import Any

from neurde.physics_schemes.base.pressure import PressureConvention
from neurde.simulation.access import kinetic_solver_of
from tests.support.recorders import adios2_metadata
from tests.support.solvers import solver_for


def _recorded_attrs(case: str) -> dict[str, Any]:
    solver = solver_for(case)
    return solver.file_attributes(None)


def test_a_weakly_compressible_physics_records_a_fluctuation_referenced_pressure() -> (
    None
):
    attrs = _recorded_attrs("testing/minimal_weakly")

    assert attrs["pressure_convention"] == "fluctuation_referenced"
    assert "pressure_background" not in attrs


def test_a_physics_with_no_pressure_records_no_convention() -> None:
    physics = kinetic_solver_of(solver_for("testing/minimal_mhd")).physics

    assert physics.pressure_convention is PressureConvention.NONE
    assert "pressure_convention" not in _recorded_attrs("testing/minimal_mhd")


def test_both_backends_agree_and_neither_archives_the_background() -> None:
    """Both backends stamp the convention, neither archives the background, and the
    physics no longer offers one to archive."""
    solver = solver_for("testing/minimal_weakly")

    generic_attrs = solver.file_attributes(None)
    adios_attrs = adios2_metadata(solver)

    assert generic_attrs["pressure_convention"] == "fluctuation_referenced"
    assert adios_attrs["pressure_convention"] == "fluctuation_referenced"
    assert "pressure_background" not in generic_attrs
    assert "pressure_background" not in adios_attrs
    assert "pressure_background" not in vars(kinetic_solver_of(solver).physics)
