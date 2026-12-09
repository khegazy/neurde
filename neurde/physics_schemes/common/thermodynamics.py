# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Resolve the specific gas constant of a fluid in the unit system of the run.

The module reads an explicit value, a molar mass or a fluid name, and holds the table of
molar masses. The specific gas constant of a fluid is ``R_specific = R_universal / M``. The
molar mass ``M`` comes from the config or from the fluid name.

The compressible and isothermal physics, the compressible grid optimizer and unit tests
share the function, so it lives in `physics/common`. Lattice units set ``R_universal = 1``
and the molar mass of every fluid to 1. A ``units: lattice`` config with the default fluid
``air`` then gives ``R_specific = 1``, the lattice convention of the LBM, with no special
case.

References:
    - ``R_universal = N_A * k_B = 8.31446261815324 J/(mol K)`` is exact under the 2019 SI
      redefinition, because ``N_A`` and ``k_B`` are defining constants.
    - [@Tiesinga2021]: the molar masses, the conventional abridged standard atomic weights
      of CODATA 2018.
    - [@USStandardAtmosphere1976; @ISO2533]: the composition of dry air, which has
      ``28.9647 g/mol``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from neurde.units.si import si_factor

if TYPE_CHECKING:
    from neurde.units.system import UnitSystem

# Universal gas constant in J/(mol K), exact under the 2019 SI redefinition. A physical
# unit system takes it through its SI factors. The lattice value is 1.
R_UNIVERSAL_SI = 8.31446261815324
R_UNIVERSAL_LATTICE = 1.0

# Molar masses in SI (kg/mol). Add a fluid here to make its name valid.
FLUID_MOLAR_MASS_SI = {
    "air": 28.9647e-3,
    "nitrogen": 28.0134e-3,
    "oxygen": 31.9988e-3,
    "helium": 4.002602e-3,
    "hydrogen": 2.01588e-3,  # H2
    "argon": 39.948e-3,
    "carbon_dioxide": 44.0095e-3,
    "water_vapor": 18.01528e-3,
}


def _table_molar_mass(fluid: str | None) -> float:
    """Return the molar mass of a named fluid in kg/mol, with air as the default."""
    fluid = "air" if fluid is None else fluid
    if fluid not in FLUID_MOLAR_MASS_SI:
        raise ValueError(
            f"Unknown fluid {fluid!r}. Known fluids: "
            f"{sorted(FLUID_MOLAR_MASS_SI)}; or provide 'molar_mass' or "
            "'R_specific' in parameters."
        )
    return FLUID_MOLAR_MASS_SI[fluid]


def resolve_specific_gas_constant(
    R_specific: float | None = None,
    molar_mass: float | None = None,
    fluid: str | None = None,
    units: UnitSystem | None = None,
) -> float:
    """
    Resolve the specific gas constant ``R_specific = R_universal / M``.

    An explicit ``R_specific`` wins. Otherwise a ``molar_mass`` from the config applies, with
    the mass per mole in the unit system of the run. Otherwise the molar mass of the named
    ``fluid`` applies, and otherwise the molar mass of the default fluid ``air``.

    A physical system (SI, CGS, custom) does the calculation in SI. It carries the result back
    through its SI factors (:meth:`~neurde.units.system.UnitSystem.si_factors`):

        R_system = R_universal_SI / M_SI / si_factor(length=2, time=-2, temperature=-1)

    For a molar mass from the config, ``M_SI = molar_mass * si_factor(mass=1)``. The mass
    cancels in the specific constant, which is per unit mass. A custom temperature factor is
    multiplicative, so a custom EOS temperature must be absolute (Kelvin, Rankine).

    Under ``lattice`` the molar mass of every named fluid is 1 and ``R_universal = 1``. The
    default then resolves to ``R_specific = 1``. An explicit ``molar_mass`` still applies, and
    ``R_specific = 1 / molar_mass``. A case with no unit system (``units: none``, or ``units``
    set to ``None``) takes the lattice convention ``R_specific = 1`` directly.

    Args:
        R_specific: The specific gas constant, in the units of the run. ``None`` resolves it
            from ``molar_mass`` or ``fluid``.
        molar_mass: The mass per mole, in the mass unit of the run. Used when ``R_specific``
            is ``None``.
        fluid: The fluid name, a key of the molar-mass table. ``None`` selects ``air``. Used
            when ``R_specific`` and ``molar_mass`` are ``None``.
        units: The unit system of the run. ``None``, or a system with no name, selects the
            lattice convention.

    Returns:
        The specific gas constant ``R_specific``, in the units of the run.
    """
    if R_specific is not None:
        return R_specific
    if units is None or units.name is None:
        return 1.0
    if units.name == "lattice":
        if molar_mass is None:
            _table_molar_mass(fluid)  # Every fluid has M = 1. An unknown fluid raises.
            molar_mass = 1.0
        return R_UNIVERSAL_LATTICE / molar_mass
    si = units.si_factors
    assert si is not None
    if molar_mass is None:
        molar_mass_si = _table_molar_mass(fluid)
    else:
        molar_mass_si = molar_mass * si_factor(si, mass=1)
    r_si = R_UNIVERSAL_SI / molar_mass_si  # J/(kg K) == m^2/(s^2 K)
    return r_si / si_factor(si, length=2, time=-2, temperature=-1)
