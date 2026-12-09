# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/units/si.py`: the SI value of one unit of a system, and of any quantity in it.

The base factors are typed here from the definitions of the units (a centimetre is 1e-2
m, a gram 1e-3 kg, a foot 0.3048 m), and the derived ones are the products a unit
analysis gives, so a wrong exponent cannot agree with itself.
"""

from __future__ import annotations

import pytest
from hypothesis import given
from neurde.units.si import si_factor, si_factors
from tests.support import strategies as st_k

IMPERIAL = {"length": 0.3048, "time": 60.0, "mass": 0.4536, "temperature": 5.0 / 9.0}


def test_si_is_the_identity_and_cgs_is_centimetre_gram_second() -> None:
    assert si_factors("SI") == {
        "mass": 1.0,
        "length": 1.0,
        "time": 1.0,
        "temperature": 1.0,
    }
    assert si_factors("CGS") == {
        "mass": 1e-3,
        "length": 1e-2,
        "time": 1.0,
        "temperature": 1.0,
    }


@pytest.mark.parametrize("system", [None, "lattice"])
def test_a_system_with_no_physical_unit_has_no_factors(system: str | None) -> None:
    assert si_factors(system) is None


def test_the_word_none_is_a_config_spelling_and_not_a_system_of_si_factors() -> None:
    """A caller maps the ``none`` of a config to None before it asks."""
    with pytest.raises(ValueError, match="Unknown unit system 'none'"):
        si_factors("none")


def test_a_custom_system_states_its_own_factors() -> None:
    assert si_factors("custom", IMPERIAL) == IMPERIAL


def test_a_custom_system_without_a_complete_table_is_refused() -> None:
    with pytest.raises(ValueError, match="conversion_to_SI"):
        si_factors("custom")
    with pytest.raises(ValueError, match="missing required factor"):
        si_factors("custom", {"length": 0.3048})


def test_an_unknown_system_is_refused() -> None:
    with pytest.raises(ValueError, match="Unknown unit system"):
        si_factors("furlong")


def test_cgs_derived_units_are_the_textbook_ones() -> None:
    """1 g/cm^3 = 1e3 kg/m^3; 1 Ba = 0.1 Pa; 1 erg/(g K) = 1e-4 J/(kg K)."""
    cgs = si_factors("CGS")
    assert cgs is not None
    assert si_factor(cgs, mass=1, length=-3) == pytest.approx(1e3, rel=1e-14)
    assert si_factor(cgs, mass=1, length=-1, time=-2) == pytest.approx(0.1, rel=1e-14)
    assert si_factor(cgs, length=2, time=-2, temperature=-1) == pytest.approx(
        1e-4, rel=1e-14
    )


@pytest.mark.property
@given(factors=st_k.custom_conversion_factors())
def test_a_quantity_factor_is_the_product_of_its_base_factors(
    factors: dict[str, float],
) -> None:
    got = si_factor(factors, mass=1, length=-3, time=2, temperature=-1)
    assert got == pytest.approx(
        factors["mass"]
        / factors["length"] ** 3
        * factors["time"] ** 2
        / factors["temperature"],
        rel=1e-12,
    )
