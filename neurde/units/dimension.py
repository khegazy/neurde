# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The physical dimension of a quantity, as exponents over the base units.

``labels.py``, ``quantities.py`` and the unit table all render from this one
description. So the unit label of a quantity and its conversion factor cannot disagree.

A quantity's dimension is ``m^a L^b t^c T^d``. Some exponents depend on the spatial
dimension ``D``, because a field can be per area or per volume. A density is ``m L^-D``.
Each exponent is therefore a pair ``(constant, coefficient)`` that stands for
``constant + coefficient * D``. The conventions follow [@Krueger2017, Ch. 7] and
[@Latt2008]. The magnetic family follows [@Dellar2002], where mu_0 is absorbed into B so
that ``B^2`` carries the energy density.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Literal

# ``constant + coefficient * D``.
type Exponent = tuple[Fraction, Fraction]

type ExponentArg = Exponent | tuple[int | Fraction, int | Fraction] | int | Fraction
"""
The forms of an exponent that a caller can write.

``__post_init__`` normalizes it to an ``Exponent``. A D-independent exponent is a bare
number, which is most of them. Requiring the pair everywhere would bury the two that
need it in noise.
"""

# The four base-unit exponents at a given D, in the order labels and factors use.
type Exponents = dict[str, Fraction]

ZERO: Exponent = (Fraction(0), Fraction(0))


def _exponent(value: ExponentArg) -> Exponent:
    """Accept a bare exponent for the D-independent case."""
    if isinstance(value, tuple):
        constant, coefficient = value
        return (Fraction(constant), Fraction(coefficient))
    return (Fraction(value), Fraction(0))


@dataclass(frozen=True, slots=True)
class UnitDimension:
    """
    The dimension of a physical quantity.

    It is not the spatial dimension, which the code always writes ``D``.

    Args:
        mass: Exponent of mass. A bare number, or a pair ``(constant, coefficient)`` for
            ``constant + coefficient * D``. Default 0.
        length: Exponent of length, in the same forms as ``mass``. Default 0.
        time: Exponent of time, in the same forms as ``mass``. Default 0.
        temperature: Exponent of temperature, in the same forms as ``mass``. Default 0.
        composite: ``"pressure"`` or ``"energy"`` renders the quantity with the unit
            system's own pressure or energy symbol where it has one. A pressure prints
            as ``Pa`` and not as ``kg/(m*s^2)``. It keeps that symbol at every ``D``,
            where only ``D = 3`` makes the expansion literally true. The conversion
            factor still comes from the exponents. None renders from the exponents.
    """

    mass: ExponentArg = ZERO
    length: ExponentArg = ZERO
    time: ExponentArg = ZERO
    temperature: ExponentArg = ZERO
    composite: Literal["pressure", "energy"] | None = None

    def __post_init__(self) -> None:
        for field in ("mass", "length", "time", "temperature"):
            object.__setattr__(self, field, _exponent(getattr(self, field)))

    def at(self, D: int) -> Exponents:
        """
        Evaluate the four exponents at the spatial dimension *D*.

        Args:
            D: The spatial dimension.

        Returns:
            The exponent of each base quantity, keyed ``mass``, ``length``, ``time`` and
            ``temperature``.
        """
        return {
            name: constant + coefficient * D
            for name, (constant, coefficient) in (
                ("mass", _exponent(self.mass)),
                ("length", _exponent(self.length)),
                ("time", _exponent(self.time)),
                ("temperature", _exponent(self.temperature)),
            )
        }


DIMENSIONLESS = UnitDimension()

MASS = UnitDimension(mass=1)
LENGTH = UnitDimension(length=1)
TIME = UnitDimension(time=1)
TEMPERATURE = UnitDimension(temperature=1)

VELOCITY = UnitDimension(length=1, time=-1)
ACCELERATION = UnitDimension(length=1, time=-2)
INVERSE_TIME = UnitDimension(time=-1)
INVERSE_LENGTH = UnitDimension(length=-1)

# A temperature gradient: ``dT/dn``, the temperature per length.
TEMPERATURE_GRADIENT = UnitDimension(temperature=1, length=-1)
# A flux of temperature: ``F`` in ``-D dT/dn = F`` with ``D`` a diffusivity, so the
# temperature times a speed.
TEMPERATURE_FLUX = UnitDimension(temperature=1, length=1, time=-1)

# Mass per D-volume.
DENSITY = UnitDimension(mass=1, length=(0, -1))
# Energy per D-volume, equivalently force per (D-1)-area.
PRESSURE = UnitDimension(mass=1, length=(2, -1), time=-2, composite="pressure")
ENERGY_DENSITY = UnitDimension(mass=1, length=(2, -1), time=-2, composite="energy")
SPECIFIC_ENERGY = UnitDimension(length=2, time=-2)

KINEMATIC_VISCOSITY = UnitDimension(length=2, time=-1)
DYNAMIC_VISCOSITY = UnitDimension(mass=1, length=(2, -1), time=-1)
SPECIFIC_GAS_CONSTANT = UnitDimension(length=2, time=-2, temperature=-1)

# Mass-density rate: the acoustic monopole ``q`` in ``d rho / dt = q``.
MASS_SOURCE = UnitDimension(mass=1, length=(0, -1), time=-1)
# Eulerian force density (Guo forcing, immersed boundaries, the acoustic dipole).
# The momentum per D-volume of a fluid: density times velocity.
MOMENTUM_DENSITY = UnitDimension(mass=1, length=(1, -1), time=-1)
FORCE_DENSITY = UnitDimension(mass=1, length=(1, -1), time=-2)
# The quadrupole amplitude: a force density times a length, the stress ``B`` whose
# derivative ``G = d B`` is the quadrupole's momentum source.
STRESS_SOURCE = UnitDimension(mass=1, length=(2, -1), time=-2)
# Energy-density rate delivered by an immersed boundary.
ENERGY_SOURCE = UnitDimension(mass=1, length=(2, -1), time=-3)

# mu_0 absorbed into B, so B^2 is an energy density [@Dellar2002].
MAGNETIC = UnitDimension(mass=Fraction(1, 2), length=(1, Fraction(-1, 2)), time=-1)
# The electric field of MHD units, ``E = -u x B``: the divergence-cleaning scalar psi of the
# generalized Lagrange multiplier formulation has it (``d_t B + grad psi = 0``).
ELECTRIC_FIELD = UnitDimension(
    mass=Fraction(1, 2), length=(2, Fraction(-1, 2)), time=-2
)
# A first derivative of B: the current and the divergence check.
MAGNETIC_GRADIENT = UnitDimension(
    mass=Fraction(1, 2), length=(0, Fraction(-1, 2)), time=-1
)
