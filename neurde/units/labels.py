# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Render unit-label strings from base-unit exponents.

This module builds the human-readable string that the run writes into the HDF5 metadata
beside the numbers. ``quantities.py`` and ``table.py`` import it. The numeric
counterpart is ``quantity_factor`` in :mod:`neurde.units.quantities`, which builds the
conversion factor of a variable from the same exponents.

Half of the registered quantities of neurde depend on the spatial dimension. A density is
a mass per D-volume, and a dynamic viscosity carries ``L^(2-D)``. Composing labels from
exponents keeps the metadata string and the factor beside it from disagreeing.

A label has one top-level ``/`` and ``*``-joined factors. An exponent is ``^n`` or
``^(a/b)``. A denominator of several factors is in parentheses. A label is ``-`` when
every exponent is zero.
"""

from __future__ import annotations

from collections.abc import Mapping
from fractions import Fraction

DIMENSIONLESS_LABEL = "-"

# Emission order, which is also the order the existing labels were written in
# (``kg/(m*s)``, ``m^2/(s^2*K)``): mass, length, time, temperature.
_AXES = ("mass", "length", "time", "temperature")


def _unit_power(symbol: str, exponent: Fraction | int) -> str:
    """``symbol`` raised to a positive ``exponent``, omitting a unit power."""
    exponent = Fraction(exponent)
    if exponent == 1:
        return symbol
    if exponent.denominator == 1:
        return f"{symbol}^{exponent.numerator}"
    return f"{symbol}^({exponent.numerator}/{exponent.denominator})"


def unit_label(
    symbols: Mapping[str, str],
    *,
    mass: Fraction | int = 0,
    length: Fraction | int = 0,
    time: Fraction | int = 0,
    temperature: Fraction | int = 0,
) -> str:
    """
    Compose a unit label from base-unit exponents.

    Args:
        symbols: The fundamental symbols of the unit system (``UnitSystem.symbols``).
            They render the same exponents as SI, CGS or lattice.
        mass: Exponent of mass. It can be negative, zero or fractional. A zero exponent
            drops the symbol, so a 2D dynamic viscosity loses its length term.
        length: Exponent of length, with the same rules as ``mass``.
        time: Exponent of time, with the same rules as ``mass``.
        temperature: Exponent of temperature, with the same rules as ``mass``.

    Returns:
        The label, for example ``"kg/m^3"``, ``"kg^(1/2)/(m^(1/2)*s)"`` or ``"1/s"``.
        The label is ``"-"`` when every exponent is zero.
    """
    exponents = {
        "mass": Fraction(mass),
        "length": Fraction(length),
        "time": Fraction(time),
        "temperature": Fraction(temperature),
    }
    numerator = [
        _unit_power(symbols[axis], exponents[axis])
        for axis in _AXES
        if exponents[axis] > 0
    ]
    denominator = [
        _unit_power(symbols[axis], -exponents[axis])
        for axis in _AXES
        if exponents[axis] < 0
    ]
    if not numerator and not denominator:
        return DIMENSIONLESS_LABEL
    # A bare numeric numerator is how a pure inverse reads (vorticity is "1/s").
    top = "*".join(numerator) if numerator else "1"
    if not denominator:
        return top
    bottom = denominator[0] if len(denominator) == 1 else f"({'*'.join(denominator)})"
    return f"{top}/{bottom}"


__all__ = ["DIMENSIONLESS_LABEL", "unit_label"]
