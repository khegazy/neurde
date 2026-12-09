# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Independent re-implementation of the OpenLB UnitConverter formulas (test oracle).

Used only by the parity tests. The relations below are re-derived from the
published formulas [@OpenLB_1_8_1_unitConverter; @Krueger2017, Ch. 7; @Latt2008]
— **no code is copied from OpenLB** (GPL-2.0). This module is a
verification oracle for ``neurde.units``: the shared athermal quantities (tau,
u_l, nu_l, the conversion factors, Re, Ma, Kn) must agree with it.

OpenLB is isothermal-BGK with ``c_s^2 = 1/3`` (``invCs2 = 3``); the parity tests
therefore live in the weakly-compressible / athermal branch only. Two
constructor styles are provided, mirroring OpenLB's:
``from_resolution_and_relaxation_time`` and
``from_resolution_and_lattice_velocity``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

INV_CS2 = 3.0  # 1 / c_s^2 for the standard athermal lattice (c_s^2 = 1/3)


@dataclass(frozen=True)
class OpenLBConverter:
    """
    Conversion factors and derived lattice parameters, OpenLB-style.

    All fields are physical/lattice scalars for a single (isothermal) run.
    """

    resolution: int
    char_length_p: float  # charL [m]
    char_velocity_p: float  # charU [m/s]
    phys_viscosity: float  # physNu [m^2/s]
    tau: float  # lattice relaxation time
    lattice_velocity: float  # u_l
    phys_delta_x: float  # C_x = dx_p [m]
    phys_delta_t: float  # C_t = dt_p [s]
    phys_density: float  # C_rho = rho0_p [kg/m^3]

    # ---- derived conversion factors ------------------------------------- #
    @property
    def conversion_velocity(self) -> float:
        """C_u = C_x / C_t."""
        return self.phys_delta_x / self.phys_delta_t

    @property
    def conversion_viscosity(self) -> float:
        """C_nu = C_x^2 / C_t."""
        return self.phys_delta_x**2 / self.phys_delta_t

    @property
    def conversion_pressure(self) -> float:
        """C_p = C_rho * C_u^2."""
        return self.phys_density * self.conversion_velocity**2

    # ---- derived dimensionless groups ----------------------------------- #
    @property
    def lattice_viscosity(self) -> float:
        """nu_l = (tau - 1/2) / invCs2  (OpenLB: nu_l = (tau-0.5)*c_s^2)."""
        return (self.tau - 0.5) / INV_CS2

    @property
    def reynolds(self) -> float:
        """Re = charU * charL / physNu (== u_l * N / nu_l, self-consistent)."""
        return self.char_velocity_p * self.char_length_p / self.phys_viscosity

    @property
    def mach(self) -> float:
        """Ma = u_l * sqrt(invCs2)  (lattice Mach)."""
        return self.lattice_velocity * math.sqrt(INV_CS2)

    @property
    def knudsen(self) -> float:
        """
        Knudsen number Kn = Ma / Re.

        The relation is [@Krueger2017, Eq. 7.22].
        """
        return self.mach / self.reynolds

    @property
    def omega(self) -> float:
        """Relaxation frequency omega = 1 / tau."""
        return 1.0 / self.tau

    def phys_pressure(self, lattice_pressure: float, p_ref: float = 0.0) -> float:
        """OpenLB getPhysPressure: p_p = C_p * p_l + p_ref (with offset)."""
        return self.conversion_pressure * lattice_pressure + p_ref


def from_resolution_and_relaxation_time(
    *,
    resolution: int,
    relaxation_time: float,
    char_length_p: float,
    char_velocity_p: float,
    phys_viscosity: float,
    phys_density: float = 1.0,
) -> OpenLBConverter:
    """
    OpenLB ``FromResolutionAndRelaxationTime`` constructor.

    dx_p = charL / N; nu_l = (tau - 1/2)/invCs2; dt_p = nu_l/physNu * dx_p^2;
    u_l = charU / (dx_p/dt_p). Self-consistent: u_l * N / nu_l == Re.
    """
    phys_delta_x = char_length_p / resolution
    lattice_nu = (relaxation_time - 0.5) / INV_CS2
    phys_delta_t = lattice_nu / phys_viscosity * phys_delta_x**2
    lattice_velocity = char_velocity_p / (phys_delta_x / phys_delta_t)
    return OpenLBConverter(
        resolution=resolution,
        char_length_p=char_length_p,
        char_velocity_p=char_velocity_p,
        phys_viscosity=phys_viscosity,
        tau=relaxation_time,
        lattice_velocity=lattice_velocity,
        phys_delta_x=phys_delta_x,
        phys_delta_t=phys_delta_t,
        phys_density=phys_density,
    )


def from_resolution_and_lattice_velocity(
    *,
    resolution: int,
    lattice_velocity: float,
    char_length_p: float,
    char_velocity_p: float,
    phys_viscosity: float,
    phys_density: float = 1.0,
) -> OpenLBConverter:
    """
    OpenLB ``FromResolutionAndLatticeVelocity`` constructor.

    dx_p = charL / N; dt_p = u_l/charU * dx_p; nu_l = physNu * dt_p / dx_p^2; tau = nu_l
    * invCs2 + 1/2.
    """
    phys_delta_x = char_length_p / resolution
    phys_delta_t = lattice_velocity / char_velocity_p * phys_delta_x
    lattice_nu = phys_viscosity * phys_delta_t / phys_delta_x**2
    tau = lattice_nu * INV_CS2 + 0.5
    return OpenLBConverter(
        resolution=resolution,
        char_length_p=char_length_p,
        char_velocity_p=char_velocity_p,
        phys_viscosity=phys_viscosity,
        tau=tau,
        lattice_velocity=lattice_velocity,
        phys_delta_x=phys_delta_x,
        phys_delta_t=phys_delta_t,
        phys_density=phys_density,
    )
