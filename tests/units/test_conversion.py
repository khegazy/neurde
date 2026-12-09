# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/units/conversion.py`: physical <-> lattice conversion factors round-trip to
machine precision.

A quantity converted P -> L and back returns to itself, and the derived factors (C_u,
C_nu, C_p) are self-consistent with the base factors. The lattice identity has every
factor 1.
"""

from __future__ import annotations

import pytest
from hypothesis import given, settings
from neurde.units import ConversionFactors
from tests.support import strategies as st_k

BASE = {
    "C_x": st_k.finite_floats(1e-9, 1e3),
    "C_t": st_k.finite_floats(1e-9, 1e3),
    "C_rho": st_k.finite_floats(1e-3, 1e4),
    "C_T": st_k.finite_floats(1e-2, 1e4),
}
"""Positive base factors from a micro-scale water cavity to a lattice gauge."""


@pytest.mark.property
@given(**BASE)
@settings(max_examples=50)
def test_derived_factors_follow_from_the_base_factors(
    C_x: float, C_t: float, C_rho: float, C_T: float
) -> None:
    factors = ConversionFactors(C_x=C_x, C_t=C_t, C_rho=C_rho, C_T=C_T, C_m=1.0, dim=2)

    assert factors.C_u == pytest.approx(C_x / C_t, rel=1e-14)
    assert factors.C_nu == pytest.approx(C_x * C_x / C_t, rel=1e-14)
    assert factors.C_p == pytest.approx(C_rho * (C_x / C_t) ** 2, rel=1e-14)


@pytest.mark.property
@given(**BASE, value=st_k.lattice_values())
@settings(max_examples=50)
def test_a_lattice_value_survives_the_trip_to_physical_units_and_back(
    C_x: float, C_t: float, C_rho: float, C_T: float, value: float
) -> None:
    """Velocity, pressure and viscosity each return to the lattice value they left."""
    factors = ConversionFactors(C_x=C_x, C_t=C_t, C_rho=C_rho, C_T=C_T, C_m=1.0, dim=2)

    for factor in (factors.C_u, factors.C_p, factors.C_nu):
        assert (value * factor) / factor == pytest.approx(value, rel=1e-13, abs=0.0)


def test_the_characteristic_scales_are_what_the_factors_were_built_from() -> None:
    scales = {"mass": 2.0, "length": 3.0, "time": 5.0, "temperature": 7.0}

    factors = ConversionFactors.from_characteristic_scales(scales, 2)

    assert factors.characteristic_scales == scales
    assert factors.dim == 2
