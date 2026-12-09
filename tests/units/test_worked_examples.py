# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Worked examples pinned as regressions.

The water lid-driven cavity example (``docs/units/normalization-coefficients.qmd``,
section 9):

    water: rho0 = 997 kg/m^3, nu = 1e-6 m^2/s; L0 = 0.1 m, U0 = 0.01 m/s
    => Re = 1000. With N = 200 and u_l = 0.02 ([@Latt2008] accuracy default):
    nu_l = u_l N / Re = 0.004,  tau = 1/2 + 3 nu_l = 0.512
    dx = 5e-4 m, C_u = U0/u_l = 0.5 m/s, dt = dx u_l/U0 = 1e-3 s,
    C_p = rho0 C_u^2 = 249.25 Pa, and the lattice background in physical
    units is cs^2 rho0^l C_p = 249.25/3 ~ 83.08 Pa — a calibration artifact
    ~1000x below the true ~1e5 Pa ambient, which is WHY p_ref must never be
    derived from lattice-side quantities (``docs/units/pressure-convention.qmd``) and why
    the fluctuation convention re-attaches the level externally.

The compressible air Ma = 0.496 example is pinned separately in
`test_optimize_grid.py`; the OpenLB cylinder-2D golden fixture
in `test_openlb_parity.py`.
"""

from __future__ import annotations

import pytest
from neurde.units.anchoring import acoustic_dt
from neurde.units.conversion import ConversionFactors
from neurde.units.relaxation import time_scale_of
from neurde.units.scale_report import ScaleReport
from tests.support.openlb_ref import from_resolution_and_lattice_velocity

# Water cavity inputs (v1.6 Sec. 3 / v2 Sec. 5).
RHO0 = 997.0  # kg/m^3
NU_P = 1e-6  # m^2/s (water)
L0 = 0.1  # m
U0 = 0.01  # m/s
N = 200
U_L = 0.02  # [@Latt2008] accuracy-priority lattice velocity
LAT_REF_TEMPERATURE = 1.0 / 3.0


def test_cavity_tau_and_conversion_factors() -> None:
    """Tau = 0.512 and C_p = 249.25 Pa, exactly as the reports compute them."""
    reynolds = U0 * L0 / NU_P
    assert reynolds == pytest.approx(1000.0, rel=1e-15)
    nu_l = U_L * N / reynolds
    assert time_scale_of(nu_l / LAT_REF_TEMPERATURE) == pytest.approx(0.512, abs=1e-15)

    dx = L0 / N
    dt = acoustic_dt(dx, U_L, U0)
    assert dx == pytest.approx(5e-4, rel=1e-15)
    assert dt == pytest.approx(1e-3, rel=1e-15)
    conv = ConversionFactors(C_x=dx, C_t=dt, C_rho=RHO0, C_T=1.0, C_m=1.0, dim=2)
    assert conv.C_u == pytest.approx(0.5, rel=1e-15)
    assert conv.C_p == pytest.approx(249.25, rel=1e-15)
    # The lattice background in physical units: a calibration
    # artifact ~83 Pa, three orders below the ~1e5 Pa true ambient.
    background = conv.C_p * LAT_REF_TEMPERATURE * 1.0  # cs^2 * rho0_l * C_p
    assert background == pytest.approx(249.25 / 3.0, rel=1e-12)
    assert background < 1e5 / 100.0  # nowhere near ambient: never add it back

    # The page of worked examples also lists Ma_l and Kn:
    mach_l = U_L / LAT_REF_TEMPERATURE**0.5  # 0.02 * sqrt(3)
    assert mach_l == pytest.approx(0.0346, abs=5e-5)
    assert mach_l / reynolds == pytest.approx(3.46e-5, rel=2e-3)  # Kn = Ma_l/Re


def test_cavity_matches_independent_openlb_converter() -> None:
    """The same inputs through the independent OpenLB-style converter."""
    converter = from_resolution_and_lattice_velocity(
        resolution=N,
        lattice_velocity=U_L,
        char_length_p=L0,
        char_velocity_p=U0,
        phys_viscosity=NU_P,
        phys_density=RHO0,
    )
    assert converter.reynolds == pytest.approx(1000.0, rel=1e-12)
    assert converter.lattice_viscosity == pytest.approx(0.004, rel=1e-12)
    assert converter.omega == pytest.approx(1.0 / 0.512, rel=1e-12)
    assert converter.conversion_pressure == pytest.approx(249.25, rel=1e-12)


def test_cavity_plan_carries_the_same_scales() -> None:
    """The ScaleReport built from the cavity scales reproduces C_p and the single
    density reference (mass = rho0 * dx^2 in 2-D)."""
    dx, dt = 5e-4, 1e-3
    plan = ScaleReport.from_characteristic_scales(
        characteristic_scales={
            "mass": RHO0 * dx**2,
            "length": dx,
            "time": dt,
            "temperature": 1.0,
        },
        dim=2,
        unit_system="SI",
    )
    assert plan.density_reference == pytest.approx(RHO0, rel=1e-15)
    assert plan.conversion.C_p == pytest.approx(249.25, rel=1e-12)
