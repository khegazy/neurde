# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/physics_schemes/common/thermodynamics.py`: specific-gas-constant resolution from
molar mass / fluid name / default air.

R_specific = R_universal / M. R_universal is a constant in SI
(neurde/physics_schemes/common/thermodynamics.py) that a unit system carries through its
SI factors; the molar mass comes from the config (molar_mass, in the config's unit
system) or a named fluid, defaulting to air. Precedence: explicit R_specific >
molar_mass > fluid > default "air".

Absolute values are typed here rather than recomputed from the constants, so a corrupted
table cannot agree with itself.
"""

from __future__ import annotations

import pytest
from hypothesis import given
from neurde.physics_schemes.common.thermodynamics import (
    FLUID_MOLAR_MASS_SI,
    R_UNIVERSAL_SI,
    resolve_specific_gas_constant,
)
from tests.support import strategies as st_k
from tests.support.units import physical_units

SI_AIR = 287.05502277438535  # 8.31446261815324 / 28.9647e-3 kg/mol
FLUIDS = sorted(FLUID_MOLAR_MASS_SI)

# 1 ft = 0.3048 m, 1 min = 60 s, 1 lb = 0.4536 kg, 1 deg-Rankine = 5/9 K.
IMPERIAL = {
    "length": 0.3048,
    "time": 60.0,
    "mass": 0.4536,
    "temperature": 5.0 / 9.0,
}


def custom_frame_factor(factors: dict[str, float]) -> float:
    """``t^2 T / L^2``: what takes a specific gas constant from SI to the custom
    frame."""
    return factors["time"] ** 2 * factors["temperature"] / factors["length"] ** 2


# --------------------------- named fluids and the table --------------------------- #


@pytest.mark.parametrize(
    ("fluid", "expected_si"),
    [
        pytest.param(None, SI_AIR, id="default-is-air"),
        pytest.param("air", SI_AIR, id="air"),
        pytest.param("water_vapor", 461.52280831345604, id="water_vapor"),
    ],
)
def test_named_fluid_si(fluid: str | None, expected_si: float) -> None:
    """Typo guard on the constants table: two fluids against hand-typed values."""
    resolved = resolve_specific_gas_constant(fluid=fluid, units=physical_units("SI"))

    assert resolved == pytest.approx(expected_si, rel=1e-12)


@pytest.mark.parametrize("fluid", FLUIDS)
def test_every_fluid_gas_constant_times_molar_mass_is_the_universal_constant(
    fluid: str,
) -> None:
    resolved = resolve_specific_gas_constant(fluid=fluid, units=physical_units("SI"))

    assert resolved * FLUID_MOLAR_MASS_SI[fluid] == pytest.approx(
        R_UNIVERSAL_SI, rel=1e-14
    )


@pytest.mark.parametrize("fluid", FLUIDS)
def test_cgs_is_si_times_1e4(fluid: str) -> None:
    """Erg/(g K) = 1e7 erg / (1e-3 kg-per-g) relative to J/(kg K): a factor 1e4."""
    r_si = resolve_specific_gas_constant(fluid=fluid, units=physical_units("SI"))
    r_cgs = resolve_specific_gas_constant(fluid=fluid, units=physical_units("CGS"))

    assert r_cgs == pytest.approx(r_si * 1.0e4, rel=1e-12)


@pytest.mark.parametrize("fluid", FLUIDS)
def test_lattice_gas_constant_is_one_for_every_fluid(fluid: str) -> None:
    assert (
        resolve_specific_gas_constant(fluid=fluid, units=physical_units("lattice"))
        == 1.0
    )


# ------------------------------- explicit molar mass ------------------------------ #


@pytest.mark.parametrize(
    ("unit_system", "air_molar_mass"),
    [
        pytest.param("SI", 0.0289647, id="SI-kg-per-mol"),
        pytest.param("CGS", 28.9647, id="CGS-g-per-mol"),
    ],
)
def test_molar_mass_leg_matches_the_named_fluid(
    unit_system: str, air_molar_mass: float
) -> None:
    """Air's molar mass, in the unit system's own mass per mole, is the air fluid."""
    by_molar_mass = resolve_specific_gas_constant(
        molar_mass=air_molar_mass, units=physical_units(unit_system)
    )
    by_fluid = resolve_specific_gas_constant(
        fluid="air", units=physical_units(unit_system)
    )

    assert by_molar_mass == pytest.approx(by_fluid, rel=1e-12)


@pytest.mark.property
@given(molar_mass=st_k.molar_masses())
def test_explicit_molar_mass_is_honored_under_lattice_units(
    molar_mass: float,
) -> None:
    """R_universal = 1 in the lattice frame, so R_specific = 1 / M."""
    resolved = resolve_specific_gas_constant(
        molar_mass=molar_mass, units=physical_units("lattice")
    )

    assert resolved == pytest.approx(1.0 / molar_mass, rel=1e-14)


def test_molar_mass_beats_fluid() -> None:
    resolved = resolve_specific_gas_constant(
        molar_mass=0.004, fluid="air", units=physical_units("SI")
    )

    assert resolved == pytest.approx(R_UNIVERSAL_SI / 0.004, rel=1e-12)


# ---------------------------------- explicit R ------------------------------------ #


@pytest.mark.parametrize(
    ("unit_system", "conversion_to_si"),
    [
        pytest.param("SI", None, id="SI"),
        pytest.param(None, None, id="no-unit-system"),
        pytest.param("custom", IMPERIAL, id="custom"),
    ],
)
def test_explicit_r_specific_wins_over_molar_mass_fluid_and_the_unit_system(
    unit_system: str | None, conversion_to_si: dict[str, float] | None
) -> None:
    """An explicit value is returned verbatim, even where nothing else could resolve."""
    resolved = resolve_specific_gas_constant(
        R_specific=123.0,
        molar_mass=0.004,
        fluid="helium",
        units=physical_units(unit_system, conversion_to_si),
    )

    assert resolved == 123.0


# ---------------------------------- refusals -------------------------------------- #


@pytest.mark.parametrize("unit_system", ["SI", "lattice"])
def test_unknown_fluid_raises(unit_system: str) -> None:
    """A fluid the table lacks is refused even where the lattice would ignore it."""
    with pytest.raises(ValueError, match="Unknown fluid"):
        resolve_specific_gas_constant(fluid="xenon", units=physical_units(unit_system))


def test_unknown_unit_system_raises() -> None:
    """A system with no universal gas constant and no table to round-trip."""
    with pytest.raises(ValueError, match="Unknown unit system"):
        resolve_specific_gas_constant(fluid="air", units=physical_units("furlong"))


def test_no_unit_system_takes_the_lattice_convention() -> None:
    """`units: none` has no frame to convert to: R_specific is 1, whatever the fluid."""
    assert resolve_specific_gas_constant(fluid="helium", units=None) == 1.0


def test_custom_without_conversion_to_si_raises() -> None:
    """A custom frame resolves through its SI table; without one, the message says
    so."""
    with pytest.raises(ValueError, match="conversion_to_SI"):
        resolve_specific_gas_constant(fluid="air", units=physical_units("custom"))


def test_custom_incomplete_conversion_to_si_raises() -> None:
    with pytest.raises(ValueError, match="missing required factor"):
        resolve_specific_gas_constant(
            fluid="air", units=physical_units("custom", {"length": 0.3048})
        )


# ----------------------- custom unit system: an SI round-trip --------------------- #


def test_custom_identity_factors_match_si() -> None:
    """Every conversion factor 1 makes the custom frame numerically SI."""
    identity = {"length": 1.0, "time": 1.0, "mass": 1.0, "temperature": 1.0}

    resolved = resolve_specific_gas_constant(
        fluid="air", units=physical_units("custom", identity)
    )

    assert resolved == pytest.approx(SI_AIR, rel=1e-14)


@pytest.mark.property
@given(factors=st_k.custom_conversion_factors())
def test_custom_resolves_via_si_analytically(factors: dict[str, float]) -> None:
    """R_custom = R_SI t^2 T / L^2: the mass factor cancels."""
    resolved = resolve_specific_gas_constant(
        fluid="air", units=physical_units("custom", factors)
    )

    assert resolved == pytest.approx(SI_AIR * custom_frame_factor(factors), rel=1e-12)


@pytest.mark.property
@given(factors=st_k.custom_conversion_factors(), molar_mass=st_k.molar_masses())
def test_custom_explicit_molar_mass_is_converted_by_the_mass_factor(
    factors: dict[str, float], molar_mass: float
) -> None:
    """A custom molar mass is mass-per-mole in the frame: ``M_SI = M f_mass`` kg/mol."""
    resolved = resolve_specific_gas_constant(
        molar_mass=molar_mass, units=physical_units("custom", factors)
    )

    expected = R_UNIVERSAL_SI / (molar_mass * factors["mass"])
    assert resolved == pytest.approx(expected * custom_frame_factor(factors), rel=1e-12)
