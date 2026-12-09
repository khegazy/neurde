# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/units/fluids.py`: the density reference and the vapor-pressure table.

``resolve_density_reference``: an explicit number wins, a named fluid is looked up (and
converted to CGS), lattice runs and an absent density resolve to 1, an unknown fluid
raises. ``resolve_vapor_pressure`` is defined for the liquids only (gases have none, and
the cavitation guard skips them).
"""

from __future__ import annotations

import pytest
from neurde.units.fluids import (
    FLUID_DENSITY_REFERENCE_T_K,
    FLUID_DENSITY_SI,
    FLUID_VAPOR_PRESSURE_SI,
    resolve_density_reference,
    resolve_vapor_pressure,
)
from neurde.units.si import si_factors
from tests.support.solvers import fresh_solver_for

CASE = "testing/minimal_weakly"
RESOLUTION = (
    "++case.discretization.spatial.resolution=0.01",
    "++case.discretization.temporal.resolution=0.002",
)


def test_vapor_pressure_resolver_matrix() -> None:
    """The table covers exactly the density-table fluids (liquids have values, gases
    None); 1 Ba = 0.1 Pa, so 3169 Pa is 31690 Ba; lattice, no fluid and a gas resolve to
    None; an unknown fluid raises."""
    assert set(FLUID_VAPOR_PRESSURE_SI) == set(FLUID_DENSITY_SI)
    assert FLUID_VAPOR_PRESSURE_SI["water"] == pytest.approx(3169.0)
    assert FLUID_VAPOR_PRESSURE_SI["air"] is None
    assert resolve_vapor_pressure("water", si=si_factors("SI")) == pytest.approx(3169.0)
    assert resolve_vapor_pressure("water", si=si_factors("CGS")) == pytest.approx(
        31690.0
    )
    assert resolve_vapor_pressure("air", si=si_factors("SI")) is None
    assert resolve_vapor_pressure("water", si=si_factors("lattice")) is None
    assert resolve_vapor_pressure(None, si=si_factors("SI")) is None
    with pytest.raises(KeyError, match="Unknown fluid"):
        resolve_vapor_pressure("unobtainium", si=si_factors("SI"))


def test_density_explicit_number_wins() -> None:
    assert resolve_density_reference(density=997.0, si=si_factors("SI")) == 997.0
    assert (
        resolve_density_reference(density=1.0, fluid="water", si=si_factors("SI"))
        == 1.0
    )


def test_density_named_fluid_si() -> None:
    assert resolve_density_reference(
        density="water", si=si_factors("SI")
    ) == pytest.approx(997.0)
    assert resolve_density_reference(fluid="air", si=si_factors("SI")) == pytest.approx(
        1.225
    )


def test_density_named_fluid_cgs_conversion() -> None:
    """997 kg/m^3 = 0.997 g/cm^3."""
    assert resolve_density_reference(
        density="water", si=si_factors("CGS")
    ) == pytest.approx(0.997)


def test_density_lattice_is_one() -> None:
    assert resolve_density_reference(density="water", si=si_factors("lattice")) == 1.0
    assert resolve_density_reference(si=None) == 1.0
    # A numeric density in a lattice run is still honored.
    assert resolve_density_reference(density=2.0, si=si_factors("lattice")) == 2.0


def test_density_unknown_fluid_raises() -> None:
    with pytest.raises(KeyError, match="Unknown fluid"):
        resolve_density_reference(density="unobtainium", si=si_factors("SI"))


def test_density_default_is_one() -> None:
    assert resolve_density_reference(si=si_factors("SI")) == 1.0


def test_fluid_table_has_reference_conditions() -> None:
    """Every tabulated fluid records the temperature its density is quoted at."""
    assert set(FLUID_DENSITY_REFERENCE_T_K) == set(FLUID_DENSITY_SI)


def test_the_mass_scale_of_a_run_follows_the_named_fluid() -> None:
    """The mass scale is the density gauge times a cell's volume, so a water run's is
    997 times a unit-density run's."""
    base = ("++case.units.system=SI", *RESOLUTION)
    named = fresh_solver_for(
        CASE, *base, "++case.units.characteristic_scales.density=water"
    )
    unit = fresh_solver_for(CASE, *base)

    ratio = (
        named.context.units.conversion.characteristic_scales["mass"]
        / unit.context.units.conversion.characteristic_scales["mass"]
    )
    assert ratio == pytest.approx(FLUID_DENSITY_SI["water"], rel=1e-12)
