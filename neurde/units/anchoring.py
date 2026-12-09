# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Temperature anchoring and time-step scaling of the physical and lattice clocks.

The module holds the compressible anchoring relation and the two time-step scalings of a
weakly compressible run. The grid optimizers of the compressible and the weakly
compressible physics import these functions. They are separate from ``conversion.py``
because they choose a scale from a physical input, while ``ConversionFactors`` only
holds the factors that follow from the scales.

Anchoring a temperature (compressible and thermal runs): the choice of the physical
temperature that sits at the lattice reference temperature ``lat_ref_temperature`` fixes
the clock. This is the single operational use of the convention ``R_l = 1``
([@Frapolli2020, Sec. 2.1], plan Eq. 10). :func:`anchor_temperature` is the source of the
relation. The grid optimizer solves that relation for the clock. The
``eos_temperature_scale`` of the compressible physics is the same relation solved for
the temperature scale. ``tests/units/test_anchoring.py`` pins that the two agree.

Scaling the time step (weakly compressible runs): acoustic scaling holds the lattice
velocity fixed (``dt_p propto dx_p``). Diffusive scaling holds tau fixed
(``dt_p propto dx_p^2``, [@Latt2008]).
"""

from __future__ import annotations

import math


def anchor_temperature(
    R_p: float, T_ref_p: float, lat_ref_temperature: float, dx_p: float
) -> tuple[float, float, float]:
    """
    Pin a physical temperature at the lattice reference temperature.

    The function returns ``(C_u, dt_p, C_T)`` ([@Frapolli2020, Sec. 2.1], convention
    ``R_l = 1``, plan Eq. 10)::

        C_u  = sqrt(R_p * T_ref_p / lat_ref_temperature)
        dt_p = dx_p / C_u
        C_T  = T_ref_p / lat_ref_temperature

    ``C_u`` is the physical velocity per lattice velocity. One cell takes one step,
    which gives ``dt_p``. ``C_T`` is the physical temperature per lattice temperature.

    The heat capacity ratio gamma does not appear. It cancels between the physical and
    the lattice adiabatic sound speeds, ``a^p = C_u * a^l`` with ``a = sqrt(gamma R T)``
    on both sides. The relation is the one of
    ``CompressibleFluidsPhysicsParameters.eos_temperature_scale``, solved in the other
    direction. That scale is::

        T_scale = length^2 / (R_p * time^2) = C_u^2 / R_p = T_ref_p / lat_ref_temperature

    Args:
        R_p: Specific gas constant of the fluid, in physical units of velocity squared
            per temperature.
        T_ref_p: Physical temperature that sits at the lattice reference temperature.
        lat_ref_temperature: Lattice reference temperature, in lattice units (velocity
            squared).
        dx_p: Cell size, in the physical length unit.

    Returns:
        The velocity factor ``C_u``, the time step ``dt_p`` in the physical time unit,
        and the temperature factor ``C_T``.
    """
    C_u = math.sqrt(R_p * T_ref_p / lat_ref_temperature)  # [@Frapolli2020, Sec. 2.1]
    dt_p = dx_p / C_u
    C_T = T_ref_p / lat_ref_temperature
    return C_u, dt_p, C_T


def acoustic_dt(dx_p: float, u_l: float, U0_p: float) -> float:
    """
    Scale the time step with the cell size at a fixed lattice velocity.

    Acoustic scaling gives ``dt_p propto dx_p``. Inverting ``u_l = U0_p * dt_p / dx_p``
    gives ``dt_p = u_l * dx_p / U0_p``. The scaling is mandatory whenever the sound
    speed is physical ([@Latt2008] and "Time-step scaling laws" in
    ``docs/units/discretization.qmd``). The number of steps for a fixed duration scales
    as ``N_x``.

    Args:
        dx_p: Cell size, in the physical length unit.
        u_l: Lattice velocity held fixed, in cells per step.
        U0_p: Physical reference velocity, in the physical velocity unit.

    Returns:
        The time step ``dt_p``, in the physical time unit.
    """
    return u_l * dx_p / U0_p


def diffusive_dt(dx_p: float, nu_l: float, nu_p: float) -> float:
    """
    Scale the time step with the squared cell size at a fixed time scale.

    Diffusive scaling gives ``dt_p propto dx_p^2`` at fixed tau (fixed ``nu_l``).
    Inverting ``nu_l = nu_p * dt_p / dx_p^2`` gives ``dt_p = nu_l * dx_p^2 / nu_p``. The
    scaling is correct for steady incompressible convergence. It holds the O(Ma_l^2)
    compressibility error at or below the O(dx^2) discretisation error [@Latt2008]. It
    silently sends the physical sound speed to infinity, so it is wrong whenever
    acoustics matter. The number of steps scales as ``N_x^2``.

    Args:
        dx_p: Cell size, in the physical length unit.
        nu_l: Lattice kinematic viscosity held fixed, in cells squared per step.
        nu_p: Physical kinematic viscosity, in the physical unit of length squared per
            time.

    Returns:
        The time step ``dt_p``, in the physical time unit.
    """
    return nu_l * dx_p * dx_p / nu_p
