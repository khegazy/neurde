# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Resolve the physical density reference ``rho0_p``, the single density gauge.

The module is separate from ``si.py``, which holds only the conversion arithmetic,
because it holds the fluid tables and the policy that reads them.
``neurde.config.common.units`` and ``neurde.solver.base.solver`` import it.

The density reference is ``units.characteristic_scales.density``, the free density gauge
of neurde. It is the ``rho_ref`` and ``rho0_p`` of the report, one variable with no
duplicate. A **number** gives it directly, and config always wins. A **named fluid**
string is looked up here and converted to the run's unit system. This mirrors how a
fluid or molar-mass table gives the specific gas constant
(``neurde/physics_schemes/common/thermodynamics.py``). The mass characteristic scale is
then ``rho0_p * length**dim``.

Gas density depends on temperature and pressure, so each table entry records its
reference conditions and a source. For a gas, derive ``rho0_p`` from the equation of
state at the run's own ``(p_ref, T_ref)`` and not from the fixed value. A run
temperature that differs materially is the responsibility of the caller (plan review
M3). Liquids are effectively temperature-independent.
"""

from __future__ import annotations

from neurde.units.si import SIFactors, si_factor

# Reference densities in SI (kg/m^3) at the stated conditions, each cited.
# Gas values are strongly T/P-dependent — the reference condition is part of the
# datum (plan review M3).
FLUID_DENSITY_SI: dict[str, float] = {
    # liquids (near-incompressible; ~room temperature)
    "water": 997.0,  # 25 C, 1 atm (CRC Handbook)
    "seawater": 1025.0,  # 25 C, salinity 35 g/kg (nominal oceanographic value)
    "glycerol": 1261.0,  # 20 C (CRC Handbook)
    # gases (T/P-dependent; value at the stated reference condition)
    "air": 1.225,  # 15 C (288.15 K), 1 atm — ISA sea level
    "helium": 0.1786,  # 0 C, 1 atm (STP)
    "argon": 1.784,  # 0 C, 1 atm (STP)
    "nitrogen": 1.2506,  # 0 C, 1 atm (STP)
}

# Reference condition per fluid, for the warn-on-mismatch diagnostic (gases).
FLUID_DENSITY_REFERENCE_T_K: dict[str, float] = {
    "water": 298.15,
    "seawater": 298.15,
    "glycerol": 293.15,
    "air": 288.15,
    "helium": 273.15,
    "argon": 273.15,
    "nitrogen": 273.15,
}

# Vapor pressures in SI (Pa) at the same reference conditions as the density
# table, for the cavitation guard (it warns when the reconstructed absolute pressure
# drops below the liquid's vapor pressure: incipient cavitation, the single-phase
# validity envelope is breaking).
# LIQUIDS ONLY: ``None`` marks gases, where vapor pressure is meaningless for
# the guard (the check skips them). Values
# are guard thresholds, not high-precision thermodynamic data.
FLUID_VAPOR_PRESSURE_SI: dict[str, float | None] = {
    # liquids (at the FLUID_DENSITY_REFERENCE_T_K condition)
    "water": 3169.0,  # 25 C (CRC Handbook: 23.76 mmHg)
    "seawater": 3110.0,  # 25 C, S = 35 g/kg (~2% Raoult lowering; approximate)
    "glycerol": 0.02,  # 20 C (order of magnitude; effectively zero for the guard)
    # gases: no cavitation guard
    "air": None,
    "helium": None,
    "argon": None,
    "nitrogen": None,
}


def resolve_vapor_pressure(fluid: str | None, si: SIFactors | None) -> float | None:
    """
    Resolve the vapor pressure of a named fluid in the run's unit system.

    The result is ``None`` when no fluid is named, when the fluid is a gas (no guard),
    or when the system has no physical unit. In the last case *si* is ``None``. The
    guard needs an absolute physical pressure level to compare against, and v1.6 check
    12 requires an absolute ``p_ref``. An unknown fluid raises, as
    :func:`resolve_density_reference` does.

    Args:
        fluid: Fluid name, matched without case after stripping spaces. None for no
            fluid.
        si: SI value of one unit of each base quantity of the run's system. None for a
            system with no physical unit.

    Returns:
        The vapor pressure in the pressure unit of the run, or None.

    Raises:
        KeyError: If the fluid is not in the vapor pressure table.
    """
    if fluid is None or si is None:
        return None
    key = fluid.strip().lower()
    if key not in FLUID_VAPOR_PRESSURE_SI:
        raise KeyError(
            f"Unknown fluid '{fluid}' for the cavitation guard. Known fluids: "
            f"{sorted(FLUID_VAPOR_PRESSURE_SI)}. Add the fluid (with its "
            "reference condition and a source) to FLUID_VAPOR_PRESSURE_SI."
        )
    p_vap_si = FLUID_VAPOR_PRESSURE_SI[key]
    if p_vap_si is None:
        return None
    return p_vap_si / si_factor(si, mass=1, length=-1, time=-2)


def resolve_density_reference(
    density: float | str | None = None,
    fluid: str | None = None,
    si: SIFactors | None = None,
) -> float:
    """
    Resolve ``rho0_p`` in the run's unit system.

    The precedence is: config always wins. An explicit numeric ``density`` comes first.
    A named fluid string comes next, as ``density="water"`` or ``fluid="water"``. The
    default is ``1.0``. A system with no physical unit (*si* is ``None``) takes the
    number or ``1.0``. An unknown fluid raises. The SI value of a named fluid is
    tabulated in kg/m^3. It is carried into the run's system by
    ``rho_system = rho_SI / si_factor(mass=1, length=-3)``.

    Args:
        density: A number in the density unit of the run, a fluid name, or None.
        fluid: A fluid name that applies when ``density`` is not a name. None for no
            fluid.
        si: SI value of one unit of each base quantity of the run's system. None for a
            system with no physical unit.

    Returns:
        The density reference, in the density unit of the run.

    Raises:
        KeyError: If the named fluid is not in the density table.
    """
    if isinstance(density, (int, float)) and not isinstance(density, bool):
        return float(density)
    if si is None:
        return 1.0
    name = density if isinstance(density, str) else fluid
    if name is None:
        return 1.0

    key = name.strip().lower()
    if key not in FLUID_DENSITY_SI:
        raise KeyError(
            f"Unknown fluid '{name}' for density reference. Known fluids: "
            f"{sorted(FLUID_DENSITY_SI)}. Give a numeric density instead, or add "
            f"the fluid (with its reference T/P and a source) to FLUID_DENSITY_SI."
        )
    return FLUID_DENSITY_SI[key] / si_factor(si, mass=1, length=-3)
