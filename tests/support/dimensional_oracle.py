# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Independent dimension table for every normalized variable (test-only oracle).

``build_scale_factors`` is the single point where a wrong exponent silently
corrupts one recorded channel forever, and the unit-system equivalence tests
cannot see such an error on their own: they compare two runs using **the code's
own factor table** on both sides, so a wrong factor cancels out. This module is
the second implementation those tests compare against — the exponents are
written from the physics definitions, not read from the implementation.

Writing a variable's dimensions as ``[v] = m^a L^b t^c T^d`` (with ``D`` the
spatial dimension), its conversion factor is

    C_v = mass^a * length^b * time^c * temperature^d

which is :func:`expected_factor`. Volumetric quantities carry ``D``-dependent
exponents (a 2D field is per area, a 3D field per volume), which is why the
table stores callables of ``D`` rather than constants.

Sources for the conventions encoded below: [@Krueger2017, Ch. 7] and [@Latt2008]
for lattice-Boltzmann unit conversion generally; [@Dellar2002] for the MHD
convention in which mu_0 is absorbed into B (so ``B^2`` carries the
energy-density dimension and B itself its square root); [@Saadat2019] for the
compressible dynamic-viscosity/pressure pairing; [@Xiao2025] for the acoustic
source fields (the monopole sources the density, the dipole/quadrupole vectors
the momentum density).

Kept outside any single test module because two suites need it: the dimensional
cross-check (``tests/units/test_scale_factor_dimensions.py``) and the
non-commensurate unit-system leg
(``tests/normalization/test_unit_system_conversion.py``).
"""

from __future__ import annotations

import re
from collections.abc import Callable
from fractions import Fraction

from neurde.config.common.units import UNIT_SYSTEMS
from tests.support.units import all_unit_labels, core_labels

# variable -> callable(D) -> (mass, length, time, temperature) exponents.
#
#   density          mass per D-volume                      m L^-D
#   velocity         length per time                        L/t
#   pressure         energy per D-volume = force/(D-1)area   m L^(2-D) t^-2
#   energy_density   energy per D-volume (pressure's dim,     m L^(2-D) t^-2
#                    its own name: see Rule 1)
#   specific_energy  energy per mass (D-independent)         L^2 t^-2
#   magnetic_field   B^2/2 ~ energy density (mu_0 absorbed)  m^(1/2) L^(1-D/2) t^-1
#   current, div B   first derivative of B                   m^(1/2) L^(-D/2) t^-1
#   kinematic_visc.  nu = mu/rho                             L^2 t^-1
#   dynamic_visc.    mu = rho*nu                             m L^(2-D) t^-1
#   bulk_viscosity   zeta, second viscosity (same as mu)     m L^(2-D) t^-1
#   R_specific/Cv/Cp energy/(mass * temperature)             L^2 t^-2 T^-1
#   psi              divergence-cleaning scalar, B times a speed  m^(1/2) L^(2-D/2) t^-2
#   vorticity        1/time                                  t^-1
#   porosity_gradient |grad eps| of a pure number            L^-1
#   dilatation       1/time                                  t^-1
#   q                mass-density rate (d rho / dt = q)      m L^-D t^-1
#   F_src            force density (the dipole)              m L^(1-D) t^-2
#   B_src/b_src      F_src times a length (quadrupole stress) m L^(2-D) t^-2
#   momentum_source  Eulerian force density (Guo / IBM)       m L^(1-D) t^-2
#   energy_source    energy-density rate on G (IBM W+Q)      m L^(2-D) t^-3
#   height           a length (shallow water)                L
#   time             a time                                  t
#   temperature      a temperature                           T
DIMENSIONS: dict[str, Callable[[int], tuple]] = {
    "density": lambda d: (1, -d, 0, 0),
    "velocity": lambda d: (0, 1, -1, 0),
    "temperature": lambda d: (0, 0, 0, 1),
    "pressure": lambda d: (1, 2 - d, -2, 0),
    "energy_density": lambda d: (1, 2 - d, -2, 0),
    "internal_energy": lambda d: (1, 2 - d, -2, 0),
    "specific_energy": lambda d: (0, 2, -2, 0),
    "magnetic_field": lambda d: (Fraction(1, 2), 1 - Fraction(d, 2), -1, 0),
    "psi": lambda d: (Fraction(1, 2), 2 - Fraction(d, 2), -2, 0),
    "current": lambda d: (Fraction(1, 2), -Fraction(d, 2), -1, 0),
    "divergence_b": lambda d: (Fraction(1, 2), -Fraction(d, 2), -1, 0),
    "magnetic_resistivity": lambda d: (0, 2, -1, 0),
    "momentum_flux_tensor": lambda d: (1, 2 - d, -2, 0),
    "q": lambda d: (1, -d, -1, 0),
    "F_src": lambda d: (1, 1 - d, -2, 0),
    "B_src": lambda d: (1, 2 - d, -2, 0),
    "b_src": lambda d: (1, 2 - d, -2, 0),
    # What a multipole source is authored with besides its amplitude: a place and a width.
    "source_position": lambda d: (0, 1, 0, 0),
    "source_width": lambda d: (0, 1, 0, 0),
    # Where an acoustic medium's layers meet.
    "interface_position": lambda d: (0, 1, 0, 0),
    "momentum_density": lambda d: (1, 1 - d, -1, 0),
    "momentum_source": lambda d: (1, 1 - d, -2, 0),
    "energy_source": lambda d: (1, 2 - d, -3, 0),
    "vorticity": lambda d: (0, 0, -1, 0),
    "dilatation": lambda d: (0, 0, -1, 0),
    # What an obstacle states: a spin, a flux of temperature (a temperature times a
    # speed) and a temperature gradient (a temperature per length).
    "angular_velocity": lambda d: (0, 0, -1, 0),
    "temperature_flux": lambda d: (0, 1, -1, 1),
    "temperature_gradient": lambda d: (0, -1, 0, 1),
    # The gradient of the porosity, a pure number, is one over a length.
    "porosity_gradient": lambda d: (0, -1, 0, 0),
    "kinematic_viscosity": lambda d: (0, 2, -1, 0),
    "dynamic_viscosity": lambda d: (1, 2 - d, -1, 0),
    "bulk_viscosity": lambda d: (1, 2 - d, -1, 0),
    "fluid_sound_speed": lambda d: (0, 1, -1, 0),
    "velocity_init": lambda d: (0, 1, -1, 0),
    "convection_velocity_ref": lambda d: (0, 1, -1, 0),
    "gravity": lambda d: (0, 1, -2, 0),
    "coriolis": lambda d: (0, 0, -1, 0),
    "R_specific": lambda d: (0, 2, -2, -1),
    "Cv": lambda d: (0, 2, -2, -1),
    "Cp": lambda d: (0, 2, -2, -1),
    "time": lambda d: (0, 0, 1, 0),
    # The step the clock advances by is a time like the clock it advances, and so is the
    # clock of each frame of a surrogate's horizon (below).
    "dt": lambda d: (0, 0, 1, 0),
    "horizon_time": lambda d: (0, 0, 1, 0),
    # The relaxation time of a gas's heat flux, t / Pr, is a time like the step.
    "thermal_time": lambda d: (0, 0, 1, 0),
    "height": lambda d: (0, 1, 0, 0),
    "bed_height": lambda d: (0, 1, 0, 0),
}


def expected_factor(name: str, scales: dict, dim: int) -> float:
    """
    Conversion factor for ``name`` from the four base scales, by dimensions alone.

    ``scales`` is the four-key characteristic-scales dict
    (``mass``/``length``/``time``/``temperature``). Raises ``KeyError`` for a
    variable with no entry — a deliberate failure, so a newly registered
    variable cannot be checked against an assumed exponent.
    """
    mass, length, time, temperature = (float(e) for e in DIMENSIONS[name](dim))
    return (
        scales["mass"] ** mass
        * scales["length"] ** length
        * scales["time"] ** time
        * scales["temperature"] ** temperature
    )


def is_dimensionless(name: str) -> bool:
    """True for variables the table deliberately does not cover (no factor)."""
    return name not in DIMENSIONS


LABEL_TOKEN = re.compile(r"([A-Za-z][A-Za-z0-9]*)(?:\^\(?(-?\d+(?:/\d+)?)\)?)?")
"""A unit symbol, which may carry digits after its first letter (``m0``, ``T0``), with
an optional integer or fractional exponent."""

NAMED_COMPOSITE_UNITS = frozenset(
    {
        "pressure",
        "momentum_flux_tensor",
        "momentum_flux_tensor_abs",
        "momentum_flux_tensor_L1",
        "momentum_flux_tensor_L2",
        "momentum_flux_tensor_trace",
        "momentum_flux_tensor_deviatoric",
    }
)
"""Variables whose label is the system's NAMED pressure unit (``Pa``) rather than an
expansion: ``Pa`` is kg/(m s^2), the 3D form, so at other dimensions the symbol names
"this run's pressure unit". Their factors are checked against the oracle at every D."""


def _base_exponents(system: str) -> dict[str, tuple[int, int, int, int]]:
    """Base-unit exponents (mass, length, time, temperature) of a system's symbols."""
    symbols = UNIT_SYSTEMS[system]
    return {
        symbols["mass"]: (1, 0, 0, 0),
        symbols["length"]: (0, 1, 0, 0),
        symbols["time"]: (0, 0, 1, 0),
        symbols["temperature"]: (0, 0, 0, 1),
        symbols["pressure"]: (1, -1, -2, 0),
        symbols["energy"]: (1, 2, -2, 0),
    }


def _split_at_top_level(label: str) -> tuple[str, str]:
    """(numerator, denominator) at the top-level ``/``; a fractional exponent such as
    ``kg^(1/2)`` contains a ``/`` that is not a division."""
    depth = 0
    for index, character in enumerate(label):
        if character == "(":
            depth += 1
        elif character == ")":
            depth -= 1
        elif character == "/" and depth == 0:
            return label[:index], label[index + 1 :]
    return label, ""


def parse_label(label: str, system: str) -> tuple[Fraction, ...]:
    """
    Base-unit exponents (mass, length, time, temperature) of a unit string in *system*.

    ``(0, 0, 0, 0)`` for dimensionless ``"-"``; composite symbols (``Pa``, ``J``) are
    expanded; an unknown unit raises ``ValueError`` rather than contributing nothing.
    """
    if label == "-":
        return (Fraction(0),) * 4
    known = _base_exponents(system)
    numerator, denominator = _split_at_top_level(label)
    total = [Fraction(0)] * 4

    def accumulate(part: str, sign: int) -> None:
        if part.strip().strip("()") in {"1", ""}:
            return
        matches = LABEL_TOKEN.findall(part)
        assert matches, f"no unit tokens found in {part!r} (label {label!r})"
        for name, exponent in matches:
            if name not in known:
                raise ValueError(f"unknown unit {name!r} in label {label!r}")
            power = Fraction(exponent) if exponent else Fraction(1)
            for axis, base in enumerate(known[name]):
                total[axis] += sign * power * base

    accumulate(numerator, 1)
    if denominator:
        accumulate(denominator, -1)
    return tuple(total)


def labelled_quantities(system: str, dim: int = 3) -> dict[str, str]:
    """Core plus every physics' declared unit labels, in *system* at dimension *dim*."""
    symbols = UNIT_SYSTEMS[system]
    labels = core_labels(symbols, dim)
    labels.update(all_unit_labels(symbols, dim))
    return labels
