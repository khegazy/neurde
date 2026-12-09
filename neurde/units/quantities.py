# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The core quantity table of every run, and the unit label and factor of a dimension.

The module joins ``dimension.py``, ``labels.py`` and ``conversion.py``. ``Units`` in
``table.py`` calls ``quantity_label`` and ``quantity_factor`` here. The control runtime
and the calculators read ``CORE_QUANTITIES``.

Every contributor states the dimension of each quantity it introduces once. The
contributors are the core table, each physics and each component. ``Units`` renders both
the label and the factor from it. That stops a label and a factor from disagreeing,
which two hand-written tables could not.

Quantities with no dimension are listed with ``None``. A Mach number, an entropy and a
ratio are such quantities. They still need a label (``-``), and they deliberately have
no factor.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from types import MappingProxyType

from neurde.units.conversion import ConversionFactors
from neurde.units.dimension import (
    DENSITY,
    DYNAMIC_VISCOSITY,
    ENERGY_DENSITY,
    ENERGY_SOURCE,
    FORCE_DENSITY,
    INVERSE_LENGTH,
    INVERSE_TIME,
    KINEMATIC_VISCOSITY,
    PRESSURE,
    SPECIFIC_ENERGY,
    SPECIFIC_GAS_CONSTANT,
    TEMPERATURE,
    TEMPERATURE_FLUX,
    TEMPERATURE_GRADIENT,
    TIME,
    VELOCITY,
    UnitDimension,
)
from neurde.units.labels import unit_label

REDUCTIONS: tuple[str, ...] = ("abs", "L1", "L2", "trace", "deviatoric")
"""
The reductions of a calculator (``variations``), named ``<label>_<reduction>``.

An absolute value, a norm, a trace and a trace-free part are homogeneous of degree one, so
a reduction has the dimension of the field it reduces. :class:`~neurde.units.table.Units`
gives ``<label>_<reduction>`` the entry of ``<label>``, and no table lists a reduction.
"""

# Quantity -> dimension, None for a pure number. `Units` starts with this table.
CORE_QUANTITIES: Mapping[str, UnitDimension | None] = MappingProxyType(
    {
        # Macroscopic observables.
        "density": DENSITY,
        "velocity": VELOCITY,
        "temperature": TEMPERATURE,
        "pressure": PRESSURE,
        "energy_density": ENERGY_DENSITY,
        "specific_energy": SPECIFIC_ENERGY,
        # Derived observables.
        "vorticity": INVERSE_TIME,
        "dilatation": INVERSE_TIME,
        # The values an obstacle states: the spin of an immersed body (radians are pure
        # numbers), the flux of temperature a wall delivers (``-D dT/dn = F``), and the
        # temperature gradient an immersed body holds at its surface.
        "angular_velocity": INVERSE_TIME,
        "temperature_flux": TEMPERATURE_FLUX,
        "temperature_gradient": TEMPERATURE_GRADIENT,
        "momentum_flux_tensor": PRESSURE,
        # The gradient of the porosity, a pure number, is one over a length.
        "porosity_gradient": INVERSE_LENGTH,
        # Eulerian sources: Guo forcing and immersed boundaries.
        "momentum_source": FORCE_DENSITY,
        "energy_source": ENERGY_SOURCE,
        # Transport. nu = mu / rho is D-independent; mu = rho nu is not.
        "kinematic_viscosity": KINEMATIC_VISCOSITY,
        "dynamic_viscosity": DYNAMIC_VISCOSITY,
        # Second viscosity. Reserved so the family is complete; no producer yet.
        "bulk_viscosity": DYNAMIC_VISCOSITY,
        # Characteristic speeds.
        "fluid_sound_speed": VELOCITY,
        "velocity_init": VELOCITY,
        "convection_velocity_ref": VELOCITY,
        # Thermodynamics.
        "R_specific": SPECIFIC_GAS_CONSTANT,
        "Cv": SPECIFIC_GAS_CONSTANT,
        "Cp": SPECIFIC_GAS_CONSTANT,
        # Elapsed time. Its lattice value is the accepted-step count.
        "time": TIME,
        # The step the clock last advanced by. One home for it, beside `time`.
        "dt": TIME,
        # The time of each frame of a surrogate's horizon.
        "horizon_time": TIME,
        # Pure numbers: a label but no conversion factor. `h_function` takes the log of a
        # population, so it is a lattice-frame diagnostic whatever the unit system
        # (docs/notes/issues/h_function_units.md).
        "h_function": None,
        "hellinger": None,
        "mach": None,
        # The Kozeny-Carman factor ``eps^3 / (1 - eps)^2`` of the porosity.
        "permeability": None,
        # The relative departure ``(f - feq) / feq``: its size and its standardized moments.
        "departure_moments_rms": None,
        "departure_moments_m3": None,
        "departure_moments_m4": None,
        "departure_moments_m5": None,
        "specific_heat_ratio": None,
        "time_convection": None,
        "time_index": None,
        "horizon_index": None,
    }
)


def quantity_label(
    quantity: str,
    dimension: UnitDimension,
    symbols: Mapping[str, str],
    D: int,
) -> str:
    """
    Render the unit label of a quantity in a unit system.

    A pressure takes the pressure symbol of the system. An energy density is the energy
    symbol over the length unit to the power ``D``. ``specific_energy`` is the energy
    symbol over the mass symbol. Any other quantity composes its label from the
    exponents of ``dimension`` at ``D``.

    Args:
        quantity: Name of the quantity.
        dimension: Dimension of the quantity.
        symbols: The symbols of the unit system, for the base units and for pressure and
            energy.
        D: The spatial dimension.

    Returns:
        The label.
    """
    if dimension.composite == "pressure":
        return symbols["pressure"]
    if dimension.composite == "energy":
        return f"{symbols['energy']}/{unit_label(symbols, length=D)}"
    if quantity == "specific_energy":
        return f"{symbols['energy']}/{symbols['mass']}"
    return unit_label(symbols, **dimension.at(D))


def quantity_factor(
    dimension: UnitDimension, factors: ConversionFactors, D: int
) -> float:
    """
    Compute the conversion factor of a quantity with a given dimension.

    The factor is the product of the base factors, each to the power of the exponent of
    ``dimension`` at ``D``.

    Args:
        dimension: Dimension of the quantity.
        factors: The base conversion factors of the run.
        D: The spatial dimension.

    Returns:
        The factor, in the physical unit of the quantity per lattice unit.
    """
    base = {
        "mass": factors.C_m,
        "length": factors.C_x,
        "time": factors.C_t,
        "temperature": factors.C_T,
    }
    return math.prod(
        base[name] ** float(exponent)
        for name, exponent in dimension.at(D).items()
        if exponent
    )
