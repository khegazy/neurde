# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/units/anchoring.py`: the temperature anchor and the time-step scaling laws.

Acoustic scaling holds u_l fixed, so dt_p is proportional to dx_p (steps proportional to
N_x); diffusive scaling holds tau (nu_l) fixed, so dt_p is proportional to dx_p^2 (steps
proportional to N_x^2).
"""

from __future__ import annotations

import math

import pytest
from hypothesis import given, settings
from neurde.units.anchoring import acoustic_dt, anchor_temperature, diffusive_dt
from tests.support import strategies as st_k


@pytest.mark.property
@given(
    gas_constant=st_k.finite_floats(50.0, 1000.0),
    reference_temperature=st_k.finite_floats(50.0, 2000.0),
    theta=st_k.lattice_reference_temperatures(),
    dx=st_k.finite_floats(1e-7, 1e-1),
)
@settings(max_examples=50)
def test_anchor_temperature_matches_the_equation_of_state_temperature_scale(
    gas_constant: float, reference_temperature: float, theta: float, dx: float
) -> None:
    """
    ``C_u = sqrt(R T_ref / theta)``, ``dt = dx / C_u`` and ``C_T = T_ref / theta = C_u^2
    / R``, which is the compressible physics' ``T_scale = length^2 / (R time^2)`` with
    length = dx and time = dt.

    No gamma appears anywhere in the triple: it cancels between the physical and the
    lattice adiabatic sound speeds.
    """
    c_u, dt, c_t = anchor_temperature(gas_constant, reference_temperature, theta, dx)

    assert c_u == pytest.approx(math.sqrt(gas_constant * reference_temperature / theta))
    assert dt == pytest.approx(dx / c_u)
    assert c_t == pytest.approx(reference_temperature / theta)
    assert c_t == pytest.approx(c_u**2 / gas_constant)
    assert dx**2 / (gas_constant * dt**2) == pytest.approx(c_t)


@pytest.mark.property
@given(
    dx=st_k.finite_floats(1e-6, 1e-2),
    u_lattice=st_k.finite_floats(0.005, 0.2),
    u_physical=st_k.finite_floats(0.01, 100.0),
)
@settings(max_examples=50)
def test_acoustic_dt_is_proportional_to_dx(
    dx: float, u_lattice: float, u_physical: float
) -> None:
    """At fixed u_l, dt_p halves when dx_p halves."""
    assert acoustic_dt(dx / 2.0, u_lattice, u_physical) == pytest.approx(
        0.5 * acoustic_dt(dx, u_lattice, u_physical), rel=1e-13
    )


@pytest.mark.property
@given(
    dx=st_k.finite_floats(1e-6, 1e-2),
    nu_lattice=st_k.finite_floats(1e-3, 0.5),
    nu_physical=st_k.finite_floats(1e-7, 1e-2),
)
@settings(max_examples=50)
def test_diffusive_dt_is_proportional_to_dx_squared(
    dx: float, nu_lattice: float, nu_physical: float
) -> None:
    """At fixed nu_l, dt_p quarters when dx_p halves."""
    assert diffusive_dt(dx / 2.0, nu_lattice, nu_physical) == pytest.approx(
        0.25 * diffusive_dt(dx, nu_lattice, nu_physical), rel=1e-13
    )
