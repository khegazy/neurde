# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""Scale reports and validation reports, built the way the planner builds them."""

from __future__ import annotations

from neurde.grid import SpatialGrid
from neurde.units import ScaleReport, SimilarityParameters
from tests.support.contexts import grid_config
from tests.support.openlb_ref import OpenLBConverter
from tests.support.units import identity_conversion

THETA_0 = 1.0 / 3.0
"""The D2Q9 reference temperature the synthetic reports are stated at."""


def scale_report(
    *,
    lattice: dict[str, float] | None = None,
    similarity: SimilarityParameters | None = None,
    nx: int = 128,
    physics: str = "test_physics",
) -> ScaleReport:
    """
    A lattice-unit report on an ``nx`` x ``nx`` grid with exactly these lattice numbers.

    For a test of the validation checks, which read the lattice block, the similarity
    parameters and the grid's counts; nothing else about the report matters to them, so
    the scales are the identity and the temperature is theta_0.
    """
    return ScaleReport(
        physics_name=physics,
        lattice_name="D2Q9",
        discretization_mode="given",
        unit_system="lattice",
        physical={},
        conversion=identity_conversion(dim=2),
        lattice=lattice or {},
        similarity=similarity or SimilarityParameters(),
        scales={"mass": 1.0, "length": 1.0, "time": 1.0, "temperature": THETA_0},
        density_reference=1.0,
        grid=SpatialGrid.from_config(grid_config((nx, nx))),
    )


def converter_report(converter: OpenLBConverter, *, physics_name: str) -> ScaleReport:
    """
    A report describing the same run as an OpenLB-style *converter*.

    The lattice block carries neurde's own tau / u_l / nu_l, and the conversion factors
    come from the characteristic scales the converter's dx_p / dt_p imply: what the
    parity check has to compare.
    """
    dim = 2
    return ScaleReport.from_characteristic_scales(
        characteristic_scales={
            "mass": converter.phys_density * converter.phys_delta_x**dim,
            "length": converter.phys_delta_x,
            "time": converter.phys_delta_t,
            "temperature": 1.0,
        },
        dim=dim,
        unit_system="SI",
        physics_name=physics_name,
        lattice={
            "u_l": converter.lattice_velocity,
            "nu_l": converter.lattice_viscosity,
            "nu_relax_l": converter.lattice_viscosity,
            "tau1": converter.tau,
            "reference_temperature": THETA_0,
        },
        similarity=SimilarityParameters(
            reynolds=converter.reynolds, mach=converter.mach
        ),
    )
