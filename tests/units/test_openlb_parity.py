# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`tests/support/openlb_ref.py`: neurde's shared unit formulas agree with the OpenLB
converter.

OpenLB is isothermal BGK (c_s^2 = 1/3), so these checks live in the athermal branch.
The reference is an independent re-implementation of the published relations
[@OpenLB_1_8_1_unitConverter; @Krueger2017, Ch. 7; @Latt2008], with no GPL code reuse.
It must be self-consistent (Re = u_l N / nu_l) for every input, its two constructors must
round-trip, and neurde's own helpers (``time_scale_of``, ``ConversionFactors``,
``reynolds_from_lattice``) must agree with it. A single hand-verified cylinder-2D case pins
the absolute numbers, since a family of mutually consistent formulas can all be wrong
together.
"""

from __future__ import annotations

import math

import pytest
from hypothesis import given, settings
from neurde.config.common.discretization import OptimalDerivationConfig
from neurde.context.units_resolution import resolve_units
from neurde.physics_schemes.registry import get_grid_optimizer
from neurde.units import ConversionFactors, time_scale_of
from neurde.units.flow_reference import FlowReference
from neurde.units.optimal import ObstacleSpeeds
from tests.support import strategies as st_k
from tests.support.openlb_ref import (
    INV_CS2,
    from_resolution_and_lattice_velocity,
    from_resolution_and_relaxation_time,
)
from tests.support.optimal_grid import resolved_grid
from tests.support.physics import lattice

CS2 = 1.0 / INV_CS2
REL = 1e-12


@pytest.mark.property
@given(inputs=st_k.openlb_inputs())
@settings(max_examples=200)
def test_neurde_helpers_match_the_reference(inputs: dict) -> None:
    converter = from_resolution_and_relaxation_time(**inputs)

    factors = ConversionFactors(
        C_x=converter.phys_delta_x,
        C_t=converter.phys_delta_t,
        C_rho=converter.phys_density,
        C_T=1.0,
        C_m=1.0,
        dim=2,
    )

    assert time_scale_of(converter.lattice_viscosity / CS2) == pytest.approx(
        converter.tau, rel=REL
    )
    assert factors.C_u == pytest.approx(converter.conversion_velocity, rel=REL)
    assert factors.C_nu == pytest.approx(converter.conversion_viscosity, rel=REL)
    assert factors.C_p == pytest.approx(converter.conversion_pressure, rel=REL)
    assert converter.mach == pytest.approx(
        converter.lattice_velocity * math.sqrt(INV_CS2), rel=REL
    )


def test_cylinder2d_golden_numbers() -> None:
    """
    [@OpenLB_1_8_1_unitConverter] cylinder2d-style, hand-verified:

    ``FromResolutionAndRelaxationTime(N=200, tau=0.56, charL=0.1, charU=0.2, nu=1e-4)``
    gives u_l = 0.02, omega = 1.78571, dx = 5e-4, dt = 5e-5, Re = 200, nu_l = 0.02.
    """
    converter = from_resolution_and_relaxation_time(
        resolution=200,
        relaxation_time=0.56,
        char_length_p=0.1,
        char_velocity_p=0.2,
        phys_viscosity=1e-4,
    )

    assert converter.phys_delta_x == pytest.approx(5e-4, rel=REL)
    assert converter.phys_delta_t == pytest.approx(5e-5, rel=REL)
    assert converter.lattice_viscosity == pytest.approx(0.02, rel=REL)
    assert converter.lattice_velocity == pytest.approx(0.02, rel=REL)
    assert converter.omega == pytest.approx(1.78571, abs=1e-5)
    assert converter.reynolds == pytest.approx(200.0, rel=REL)
    assert converter.conversion_velocity == pytest.approx(10.0, rel=REL)
    assert 1e-4 / converter.conversion_viscosity == pytest.approx(0.02, rel=REL)


def test_physical_pressure_is_the_scaled_lattice_pressure_plus_the_reference() -> None:
    converter = from_resolution_and_relaxation_time(
        resolution=200,
        relaxation_time=0.56,
        char_length_p=0.1,
        char_velocity_p=0.2,
        phys_viscosity=1e-4,
        phys_density=997.0,
    )

    assert converter.phys_pressure(1.0) == pytest.approx(converter.conversion_pressure)
    assert converter.phys_pressure(0.0, p_ref=101325.0) == pytest.approx(101325.0)


def test_the_weakly_compressible_optimizer_agrees_with_an_independent_converter() -> (
    None
):
    """Derive the discretization for a physical problem with the physics' grid
    optimizer, then build an INDEPENDENT OpenLB converter from the same (N, u_l, charL,
    charU, nu) and require dx, dt, C_u and tau to agree: any error in the physics' dx_p
    / dt_p / tau derivation shows up as a disagreement."""
    char_length, char_velocity, nu = 0.1, 0.2, 1e-4  # Re = 200
    result = get_grid_optimizer("weakly_compressible_isothermal_fluids").optimize(
        optimal_cfg=OptimalDerivationConfig(
            u_lattice=0.05, tau_target=0.809, scaling="acoustic"
        ),
        domain_length=None,
        obstacle_speeds=ObstacleSpeeds(),
        lattice=lattice("D2Q9"),
        dim=2,
        parameters={
            "kinematic_viscosity": nu,
            "reynolds": char_velocity * char_length / nu,
        },
        reference=FlowReference(length=char_length, velocity=char_velocity),
        units=resolve_units("SI"),
    )
    plan = result.plan

    reference = from_resolution_and_lattice_velocity(
        resolution=resolved_grid(plan).counts[0],
        lattice_velocity=plan.lattice["u_l"],
        char_length_p=char_length,
        char_velocity_p=char_velocity,
        phys_viscosity=nu,
    )

    assert resolved_grid(plan).dx == pytest.approx(reference.phys_delta_x, rel=REL)
    assert plan.conversion.C_t == pytest.approx(reference.phys_delta_t, rel=REL)
    assert plan.conversion.C_u == pytest.approx(reference.conversion_velocity, rel=REL)
    assert plan.lattice["tau1"] == pytest.approx(reference.tau, rel=1e-10)
