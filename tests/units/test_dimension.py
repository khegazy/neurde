# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The units table's factors and labels against the independent dimensional oracle
(`neurde/units/dimension.py`)."""

from __future__ import annotations

import math
from fractions import Fraction

import pytest
from hypothesis import given, settings
from neurde.config.common.units import UNIT_SYSTEMS
from tests.support import strategies as st_k
from tests.support.dimensional_oracle import (
    DIMENSIONS,
    NAMED_COMPOSITE_UNITS,
    expected_factor,
    labelled_quantities,
    parse_label,
)
from tests.support.units import (
    IDENTITY_SCALES,
    LATTICE_FUNDAMENTAL_UNITS,
    all_scale_factors,
    core_factors,
    core_labels,
)

DISTINCT_SCALES = {"mass": 2.0, "length": 3.0, "time": 5.0, "temperature": 7.0}


@pytest.mark.property
@given(scales=st_k.characteristic_scales(), dim=st_k.spatial_dimensions())
@settings(max_examples=30)
def test_every_scale_factor_matches_the_independent_dimension_table(
    scales: dict[str, float], dim: int
) -> None:
    """
    For arbitrary positive scales (with all scales 1 every exponent error is invisible),
    each factor is ``prod(scale_i ** exponent_i)`` of the table written from the
    physics.

    ``build_scale_factors`` is the one point where a wrong exponent silently corrupts a
    recorded channel forever; the D-dependent entries (pressure ``m L^(2-D)/t^2``,
    magnetic field ``m^(1/2) L^(1-D/2)/t``, density ``m/L^D``) are otherwise exercised
    almost entirely in 2D. Random scales also subsume the prime-tagged device (``C_x=2,
    C_t=3, C_rho=5, C_T=7``), whose point was a wrong value's factorization.
    """
    factors = all_scale_factors(scales, dim)

    for name in DIMENSIONS:
        assert name in factors, f"{name} vanished from build_scale_factors"
        assert factors[name] == pytest.approx(
            expected_factor(name, scales, dim), rel=1e-12
        ), f"D={dim}: scale factor for {name!r} has the wrong dimensions"


@pytest.mark.property
@given(scales=st_k.power_of_two_scales(), dim=st_k.spatial_dimensions())
@settings(max_examples=30)
def test_power_of_two_scales_are_bit_exact(scales: dict[str, float], dim: int) -> None:
    """
    With every base scale a power of two all factors are exactly representable, so
    equality is bit-exact: the guard a tolerance cannot provide, since an accidental
    multiply-then-divide (the identity mathematically, not numerically) shows up here.
    Half-integer mass exponents (magnetic field, current) take a sqrt, exact only when
    the exponent is even.
    """
    factors = all_scale_factors(scales, dim)
    for name, exponents in DIMENSIONS.items():
        expected = expected_factor(name, scales, dim)
        if float(exponents(dim)[0]) % 1 == 0:
            assert factors[name] == expected, f"D={dim}: {name}"
        else:
            assert factors[name] == pytest.approx(expected, rel=1e-15)


def test_the_table_covers_every_registered_factor() -> None:
    """No factor may exist without an independent dimension statement, or a newly added
    variable could be registered with an arbitrary exponent and never be checked."""
    factors = all_scale_factors(IDENTITY_SCALES, 2)

    unchecked = sorted(set(factors) - set(DIMENSIONS))

    assert not unchecked, f"factors with no entry in the dimension table: {unchecked}"


@pytest.mark.property
@given(scales=st_k.characteristic_scales(), dim=st_k.spatial_dimensions())
@settings(max_examples=30)
def test_derived_relations_between_factors(scales: dict[str, float], dim: int) -> None:
    """The identities the conversion layer relies on hold BETWEEN factors, independent
    of the dimension table."""
    f = all_scale_factors(scales, dim)
    length, time, temperature = scales["length"], scales["time"], scales["temperature"]

    assert f["velocity"] == pytest.approx(length / time, rel=1e-12)
    assert f["pressure"] == pytest.approx(f["density"] * f["velocity"] ** 2, rel=1e-12)
    assert f["specific_energy"] == pytest.approx(f["velocity"] ** 2, rel=1e-12)
    # Energy density is pressure's dimension under its own key: the conversion is keyed
    # by variable NAME, so a quantity that is not a pressure never looks up ``pressure``.
    assert f["energy_density"] == pytest.approx(
        f["density"] * f["specific_energy"], rel=1e-12
    )
    assert f["energy_density"] == pytest.approx(f["pressure"], rel=1e-12)
    # B^2 has the dimensions of an energy density (mu_0 absorbed into B).
    assert f["magnetic_field"] ** 2 == pytest.approx(f["pressure"], rel=1e-12)
    assert f["current"] == pytest.approx(f["magnetic_field"] / length, rel=1e-12)
    assert f["R_specific"] * temperature == pytest.approx(
        f["specific_energy"], rel=1e-12
    )
    assert f["vorticity"] == pytest.approx(f["velocity"] / length, rel=1e-12)
    assert f["gravity"] == pytest.approx(f["velocity"] / time, rel=1e-12)
    for speed in ("fluid_sound_speed", "velocity_init", "convection_velocity_ref"):
        assert f[speed] == pytest.approx(f["velocity"], rel=1e-12), speed
    assert f["magnetic_resistivity"] == pytest.approx(
        f["kinematic_viscosity"], rel=1e-12
    )
    # The sources are rates (Xiao Eqs. 19-20): the monopole feeds the density, the dipole is
    # a force density, and the quadrupole amplitude is a stress, whose derivative is one.
    assert f["q"] == pytest.approx(f["density"] / time, rel=1e-12)
    assert f["F_src"] == pytest.approx(f["density"] * f["velocity"] / time, rel=1e-12)
    assert f["B_src"] == pytest.approx(f["F_src"] * length, rel=1e-12)
    assert f["b_src"] == pytest.approx(f["B_src"], rel=1e-12)


@pytest.mark.property
@given(scales=st_k.characteristic_scales(), dim=st_k.spatial_dimensions())
@settings(max_examples=30)
def test_viscosity_family_is_central_and_dimensionally_consistent(
    scales: dict[str, float], dim: int
) -> None:
    """The viscosity family is registered centrally with the relations that define it:
    ``mu = rho nu``, and the bulk (second) viscosity carries the dynamic dimension."""
    factors = core_factors(scales, dim=dim)

    assert factors["dynamic_viscosity"] == pytest.approx(
        factors["density"] * factors["kinematic_viscosity"], rel=1e-12
    )
    assert factors["bulk_viscosity"] == pytest.approx(
        factors["dynamic_viscosity"], rel=1e-12
    )


@pytest.mark.property
@pytest.mark.parametrize("system", ["SI", "lattice"])
@given(dim=st_k.spatial_dimensions())
@settings(max_examples=3)
def test_unit_labels_agree_with_the_dimensional_oracle(system: str, dim: int) -> None:
    """
    Every label whose variable has declared dimensions parses to exactly those
    dimensions, at EVERY spatial dimension and in the lattice system as much as in SI.

    Ties the three hand-maintained descriptions of a variable together (metadata
    string, scale factor, oracle exponents). Half the quantities are D-dependent
    (density is mass per D-volume, pressure force per (D-1)-area); the labels once
    were a fixed 3D form while the factors were D-aware, so a 2D run recorded
    ``kg/m^3`` over mass per unit AREA. Named composites (``Pa``) are only asserted to
    be the system's pressure symbol.
    """
    labels = labelled_quantities(system, dim)
    pressure_symbol = UNIT_SYSTEMS[system]["pressure"]
    checked = 0
    mismatches = []
    for name, label in sorted(labels.items()):
        if name not in DIMENSIONS:
            continue
        checked += 1
        if name in NAMED_COMPOSITE_UNITS:
            if label != pressure_symbol:
                mismatches.append(f"{name}: {label!r} is not {pressure_symbol!r}")
            continue
        expected = tuple(Fraction(e) for e in DIMENSIONS[name](dim))
        parsed = parse_label(label, system)
        if parsed != expected:
            mismatches.append(f"{name}: {label!r} -> {parsed}, oracle -> {expected}")

    assert checked > 20, f"only {checked} labels were cross-checked"
    assert not mismatches, "labels disagree with the dimensions:\n  " + "\n  ".join(
        mismatches
    )


def test_dimensionless_labels_have_no_scale_factor() -> None:
    """
    A variable labelled ``"-"`` has no scale factor, and every other one has one.

    The pairing the strict classifier relies on: a missing factor means "dimensionless"
    only if the label says so. A physical label with no factor would be recorded
    unconverted; a ``"-"`` label with a factor would be scaled while claiming no
    dimension. Checked statically, so a new variable cannot be half-registered.
    """
    labels = labelled_quantities("SI")
    factors = all_scale_factors(DISTINCT_SCALES, 3)

    for name, label in sorted(labels.items()):
        assert (name in factors) is (label != "-"), (
            f"{name}: label {label!r} but {'a' if name in factors else 'no'} factor"
        )
    for name in factors:
        assert name in labels, f"{name} has a scale factor but no unit label"


def test_lattice_unit_system_composes_labels_and_keeps_the_factor_table() -> None:
    """
    Under ``lattice`` the labels are COMPOSED from the lattice base symbols and the
    factors are still built from the scales: the identity comes from the scales being 1,
    not from the table changing shape (conflating the two would break physical runs that
    reuse the table).

    ``"-"`` means "this quantity has no dimension", a different claim from "this
    quantity is in lattice units": a lattice velocity is ``cell/step``; a Mach number is
    ``"-"`` in every system.
    """
    labels = core_labels("lattice")
    base = LATTICE_FUNDAMENTAL_UNITS
    assert labels["velocity"] == f"{base['length']}/{base['time']}"
    assert labels["density"] == f"{base['mass']}/{base['length']}^3"
    assert labels["kinematic_viscosity"] == f"{base['length']}^2/{base['time']}"
    assert labels["temperature"] == base["temperature"]
    for dimensionless in (
        "mach",
        "specific_heat_ratio",
        "time_index",
        "time_convection",
    ):
        assert labels[dimensionless] == "-", dimensionless
    assert set(labels.values()) != {"-"}
    unity = all_scale_factors(IDENTITY_SCALES, 2)
    assert all(value == 1.0 for value in unity.values())
    doubled = all_scale_factors({name: 2.0 for name in IDENTITY_SCALES}, 2)
    assert any(value != 1.0 for value in doubled.values())
    assert math.isclose(doubled["velocity"], 1.0)  # L/t = 2/2
