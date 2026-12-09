# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The SI value of one unit of a unit system.

This is the one place where the solver's constants are carried between SI, where they
are tabulated, and the system a case is written in. A fluid's density, its vapor
pressure and a gas constant are such constants. ``neurde.units.fluids``,
``neurde.config.common.units`` and ``neurde.physics_schemes.common.thermodynamics`` import
it. The factors that take a quantity to the lattice, from the characteristic scales of a
run, are in :mod:`neurde.units.conversion`.

A physical system (``SI``, ``CGS`` or ``custom``) is described by the SI value of each
of its four base units. One centimetre is 1e-2 m and one gram is 1e-3 kg. The SI value
of one unit of a derived quantity is the product of those values to the exponents of the
quantity. A pressure (mass length^-1 time^-2) of a CGS run is 1e-3 * 1e2 = 0.1 Pa per
Ba. A density in 3-D (mass length^-3) is 1e-3 / 1e-6 = 1e3 kg/m^3 per g/cm^3.
"""

from __future__ import annotations

from collections.abc import Mapping

BASE_QUANTITIES = ("mass", "length", "time", "temperature")

_NAMED: dict[str, dict[str, float]] = {
    "SI": {"mass": 1.0, "length": 1.0, "time": 1.0, "temperature": 1.0},
    "CGS": {"mass": 1.0e-3, "length": 1.0e-2, "time": 1.0, "temperature": 1.0},
}

type SIFactors = Mapping[str, float]
"""The SI value of one unit of each base quantity of a physical system."""


def si_factors(
    system: str | None,
    conversion_to_SI: Mapping[str, float] | None = None,  # noqa: N803
) -> dict[str, float] | None:
    """
    Return the SI value of one unit of each base quantity of a system.

    The result is ``None`` for a system that has no physical unit: ``None`` and
    ``lattice``. ``custom`` states its factors in *conversion_to_SI*. Each is the SI
    value of one custom unit (0.3048 for a foot), so
    ``value_SI = value_custom * factor``. A multiplicative temperature factor can only
    be an absolute scale (Kelvin, Rankine).

    Args:
        system: ``"SI"``, ``"CGS"``, ``"custom"``, ``"lattice"`` or None.
        conversion_to_SI: The factors of a ``custom`` system, keyed ``mass``,
            ``length``, ``time`` and ``temperature``. Other systems ignore it.

    Returns:
        The factors, keyed ``mass``, ``length``, ``time`` and ``temperature``, or None.

    Raises:
        ValueError: If the system is none of the above, if ``custom`` has no table, or
            if the table omits a base quantity.
    """
    if system is None or system == "lattice":
        return None
    if system in _NAMED:
        return dict(_NAMED[system])
    if system != "custom":
        raise ValueError(
            f"Unknown unit system {system!r}: it has no SI factors. Available: "
            f"{[*_NAMED, 'custom']} (or lattice, which has none)."
        )
    if conversion_to_SI is None:
        raise ValueError(
            "The 'custom' unit system needs a 'conversion_to_SI' table with factors "
            f"{list(BASE_QUANTITIES)}, each the SI value of one custom unit (e.g. "
            "length=0.3048 for feet)."
        )
    missing = [name for name in BASE_QUANTITIES if name not in conversion_to_SI]
    if missing:
        raise ValueError(
            f"'conversion_to_SI' is missing required factor(s) {missing}. "
            f"Required: {list(BASE_QUANTITIES)}."
        )
    return {name: float(conversion_to_SI[name]) for name in BASE_QUANTITIES}


def si_factor(
    factors: SIFactors,
    *,
    mass: float = 0.0,
    length: float = 0.0,
    time: float = 0.0,
    temperature: float = 0.0,
) -> float:
    """
    Compute the SI value of one unit of ``mass^a length^b time^c temperature^d``.

    The unit is that of the system whose base factors are *factors*. The exponents are
    the raw ones of the quantity at the dimension it is stated in. A mass density of a
    3-D fluid is ``mass=1, length=-3``.

    Args:
        factors: The SI value of one unit of each base quantity of the system.
        mass: Exponent of mass.
        length: Exponent of length.
        time: Exponent of time.
        temperature: Exponent of temperature.

    Returns:
        The SI value of one unit of the quantity.
    """
    return (
        factors["mass"] ** mass
        * factors["length"] ** length
        * factors["time"] ** time
        * factors["temperature"] ** temperature
    )
