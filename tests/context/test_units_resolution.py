# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/context/units_resolution.py`: a unit system config resolved to its symbols.

`resolve_units` is a pure function of the config. It has to name the symbol table of
every system a case can declare, or the context would label a run's numbers with
other units than the system says.
"""

from __future__ import annotations

import pytest
from neurde.config.common.units import UnitsConfig
from neurde.context.units_resolution import (
    UNIT_SYSTEMS,
    parse_unit_system,
    resolve_units,
)
from tests.support.dimensional_oracle import LABEL_TOKEN
from tests.support.units import LATTICE_FUNDAMENTAL_UNITS, SI_FUNDAMENTAL_UNITS

NAMED = ("lattice", "SI", "CGS")

CUSTOM = {
    "system": "custom",
    "fundamental": {
        "length": "furlong",
        "time": "fortnight",
        "temperature": "K",
        "mass": "stone",
        "pressure": "Pa",
        "energy": "J",
    },
    "conversion_to_SI": {
        "length": 201.168,
        "time": 1209600.0,
        "mass": 6.35029,
        "temperature": 1.0,
    },
}


@pytest.mark.parametrize("system", NAMED)
def test_named_systems_resolve_to_their_symbol_tables(system: str) -> None:
    resolved = resolve_units(system)
    assert resolved.name == system
    assert resolved.symbols == UNIT_SYSTEMS[system]
    assert resolved.conversion_to_SI is None


@pytest.mark.parametrize("units", [None, "none", UnitsConfig(system="none")])
def test_no_system_resolves_to_none(units) -> None:
    resolved = resolve_units(units)
    assert resolved.name is None
    assert resolved.symbols == {}


DATASET_LATTICE = {
    "system": "lattice",
    "fundamental_units": {
        "length": "cell",
        "time": "step",
        "temperature": "T0",
        "mass": "m0",
        "pressure": "p0",
        "energy": "E0",
    },
    "unit_labels": {},
}


@pytest.mark.parametrize(
    ("units", "system", "symbols"),
    [
        pytest.param(
            {"system": "SI", "unit_labels": {"density": "kg/m^3"}},
            "SI",
            SI_FUNDAMENTAL_UNITS,
            id="non_empty_table",
        ),
        pytest.param(
            {"system": "SI", "unit_labels": {}},
            "SI",
            SI_FUNDAMENTAL_UNITS,
            id="empty_table",
        ),
        pytest.param(
            DATASET_LATTICE,
            "lattice",
            LATTICE_FUNDAMENTAL_UNITS,
            id="reconstructed_dataset_dict",
        ),
    ],
)
def test_a_label_table_does_not_void_the_system(
    units: dict[str, object], system: str, symbols: dict[str, str]
) -> None:
    """A round-tripped table is metadata, not an override."""
    assert parse_unit_system(units) == system
    assert resolve_units(UnitsConfig.model_validate(units)).symbols == symbols


@pytest.mark.parametrize("units", [None, "none", {"system": "none"}])
def test_a_sentinel_parses_to_no_system(units: str | dict[str, str] | None) -> None:
    assert parse_unit_system(units) is None


def test_custom_carries_its_symbols_and_conversion() -> None:
    resolved = resolve_units(
        UnitsConfig.model_validate(
            {
                "system": "custom",
                "fundamental_units": CUSTOM["fundamental"],
                "conversion_to_SI": CUSTOM["conversion_to_SI"],
            }
        )
    )
    assert resolved.name == "custom"
    assert resolved.symbols == CUSTOM["fundamental"]
    assert resolved.conversion_to_SI == CUSTOM["conversion_to_SI"]


def test_a_custom_system_without_its_tables_cannot_be_built() -> None:
    with pytest.raises(ValueError, match="custom"):
        UnitsConfig(system="custom")


def test_an_unknown_system_cannot_be_built() -> None:
    with pytest.raises(ValueError, match="Unknown unit system"):
        UnitsConfig(system="nonsense")


def test_inherit_must_be_resolved_first() -> None:
    """The reload sentinel names no system; it has to be settled against the file."""
    with pytest.raises(ValueError, match="inherit"):
        parse_unit_system("inherit")


def test_lattice_base_symbols_are_unambiguous() -> None:
    """
    The lattice symbols collide with no SI/CGS symbol and no sentinel.

    A label is parsed into base-unit exponents by symbol, so a lattice symbol that also
    names an SI unit would make one string mean two things.
    """
    lattice = set(LATTICE_FUNDAMENTAL_UNITS.values())

    for other in ("SI", "CGS"):
        clash = lattice & set(UNIT_SYSTEMS[other].values())
        assert not clash, f"lattice symbols collide with {other}: {sorted(clash)}"
    assert not (lattice & {"-", "1"}), "a lattice symbol shadows a sentinel"
    for symbol in lattice:
        assert LABEL_TOKEN.fullmatch(symbol), f"symbol {symbol!r} is unparsable"
