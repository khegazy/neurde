# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The quantities an obstacle states, and the one-number conversion that reads them.

An immersed body's spin, a wall's flux of temperature and a body's temperature gradient
are numbers a case writes in its own units. The core table gives each one a dimension, so
the factor follows from the base scales. `convert_number` applies that factor to a Python
float, so a case in lattice units reads back the number it states.
"""

from __future__ import annotations

import pytest
from neurde.normalization.units_norm import (
    UnregisteredVariableError,
    convert_number,
)
from tests.support.assertions import RTOL, present
from tests.support.units import units_table

SCALES = {"mass": 3.0, "length": 0.5, "time": 0.25, "temperature": 7.0}
"""Four distinct scales: a factor built from the wrong powers does not match by chance."""


def test_the_obstacle_quantities_take_their_factor_from_their_dimension() -> None:
    table = units_table("SI", SCALES, 2)

    assert table["angular_velocity"].factor == pytest.approx(1 / 0.25, rel=RTOL)
    assert table["temperature_flux"].factor == pytest.approx(7.0 * 0.5 / 0.25, rel=RTOL)
    assert table["temperature_gradient"].factor == pytest.approx(7.0 / 0.5, rel=RTOL)
    assert table["temperature_flux"].factor == pytest.approx(
        present(table["temperature"].factor) * present(table["velocity"].factor),
        rel=RTOL,
    )


def test_the_labels_of_the_obstacle_quantities_compose_from_their_dimension() -> None:
    table = units_table("SI", SCALES, 2)

    assert table["angular_velocity"].label == "1/s"
    assert table["temperature_flux"].label == "m*K/s"
    assert table["temperature_gradient"].label == "K/m"


@pytest.mark.parametrize(
    ("name", "divisor"),
    [
        ("temperature", 7.0),
        ("velocity", 0.5 / 0.25),
        ("angular_velocity", 1 / 0.25),
        ("temperature_flux", 7.0 * 0.5 / 0.25),
        ("temperature_gradient", 7.0 / 0.5),
    ],
)
def test_a_number_in_a_scaled_system_divides_by_the_factor_of_its_quantity(
    name: str, divisor: float
) -> None:
    table = units_table("SI", SCALES, 2)

    assert convert_number(table, name, 3.0) == pytest.approx(3.0 / divisor, rel=RTOL)


def test_a_number_in_lattice_units_comes_back_exactly_as_stated() -> None:
    table = units_table(
        "lattice", {"mass": 1.0, "length": 1.0, "time": 1.0, "temperature": 1.0}, 2
    )
    stated = 0.0053333333

    for name in ("temperature", "velocity", "angular_velocity", "temperature_flux"):
        assert convert_number(table, name, stated) == stated


def test_a_name_the_table_does_not_know_is_refused() -> None:
    table = units_table("SI", SCALES, 2)

    with pytest.raises(UnregisteredVariableError):
        convert_number(table, "not_a_quantity", 1.0)
