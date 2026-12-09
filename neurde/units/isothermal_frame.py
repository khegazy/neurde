# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The sound speed and Mach-matched velocity of an isothermal physics.

``isothermal_cs2`` and ``isothermal_mach_matched_u_l`` give the sound speed squared and
the Mach-matched lattice velocity of an isothermal physics pinned at the lattice
variance θ₀. They are separate from ``validation.py`` because the compressible, MHD and
isothermal grid optimizers also call them, and ``neurde.units`` sits below the physics.

The ``temperature`` of an isothermal physics is the velocity variance θ₀ of the lattice,
a velocity squared. The code pins it at the quadrature value of the lattice
(``BasePhysicsParameters.lattice_variance``). The gas constant is 1. The weakly
compressible physics sets the heat capacity ratio to 1, and MHD reads it from the case.
The unit scale of the temperature is ``C_u²``, so ``temperature``, ``fluid_sound_speed``
and ``velocity_init`` convert like any other parameter.
"""

from __future__ import annotations


def isothermal_cs2(
    *,
    temperature: float,
    r_specific: float,
    specific_heat_ratio: float,
) -> float:
    """
    Compute the ideal-gas sound speed squared ``gamma * R * T``.

    The isothermal equation-of-state guard uses it.

    Args:
        temperature: Temperature, which is the lattice variance θ₀ for an isothermal
            physics.
        r_specific: Specific gas constant ``R``.
        specific_heat_ratio: Heat capacity ratio ``gamma``.

    Returns:
        The sound speed squared, in velocity squared.
    """
    return temperature * r_specific * specific_heat_ratio


def isothermal_mach_matched_u_l(
    mach: float,
    lat_ref_temperature: float,
    *,
    specific_heat_ratio: float = 1.0,
) -> float:
    """
    Compute the lattice velocity of a Mach number on the pinned isothermal lattice.

    With ``R = 1`` and ``T = lat_ref_temperature``, the velocity is
    ``Ma * sqrt(gamma * lat_ref_temperature)``. This matches the compressible optimal
    anchoring and the runtime ``velocity_init = mach * fluid_sound_speed``.

    Args:
        mach: Mach number to match.
        lat_ref_temperature: Lattice reference temperature, in lattice units.
        specific_heat_ratio: Heat capacity ratio ``gamma``. Default 1.

    Returns:
        The lattice velocity, in cells per step.
    """
    return mach * (specific_heat_ratio * lat_ref_temperature) ** 0.5


__all__ = ["isothermal_cs2", "isothermal_mach_matched_u_l"]
