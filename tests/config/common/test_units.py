# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""`neurde/config/common/units.py`: the unit-system config a case authors."""

from __future__ import annotations

import pytest
from neurde.config.common.units import CharacteristicScalesConfig, UnitsConfig
from neurde.units.fluids import FLUID_DENSITY_SI
from pydantic import ValidationError


@pytest.mark.parametrize(
    ("system", "conversion", "expected"),
    [
        ("SI", None, FLUID_DENSITY_SI["water"]),
        ("CGS", None, FLUID_DENSITY_SI["water"] / 1e3),
        (
            "custom",
            {"length": 0.3048, "time": 60.0, "mass": 0.4536, "temperature": 0.5556},
            FLUID_DENSITY_SI["water"] / (0.4536 / 0.3048**3),
        ),
        ("lattice", None, 1.0),
        ("none", None, 1.0),
    ],
)
def test_a_named_fluid_is_the_density_scale_of_a_run_in_its_unit_system(
    system: str, conversion: dict[str, float] | None, expected: float
) -> None:
    """``characteristic_scales.density: water`` is the fluid's density, not a 1."""
    units = UnitsConfig(
        system=system,
        characteristic_scales={"density": "water"},
        conversion_to_SI=conversion,
        fundamental_units=(
            {
                "length": "ft",
                "time": "min",
                "mass": "lb",
                "temperature": "R",
                "pressure": "psi",
                "energy": "ft_lbf",
            }
            if system == "custom"
            else None
        ),
    )

    assert units.density_gauge == pytest.approx(expected, rel=1e-12)


def test_an_unknown_fluid_is_refused_when_the_case_is_composed() -> None:
    with pytest.raises(ValidationError, match="unknown fluid 'mercury'"):
        UnitsConfig(system="SI", characteristic_scales={"density": "mercury"})


@pytest.mark.parametrize("scale", ["density", "temperature", "length", "time"])
@pytest.mark.parametrize(
    "value", [0.0, -1.0, float("inf"), float("-inf"), float("nan")], ids=str
)
def test_a_scale_that_is_not_finite_and_positive_is_refused(
    scale: str, value: float
) -> None:
    """A scale divides the case's numbers into the solver's: zero, a negative number, an
    infinity and a NaN are each a conversion that cannot hold."""
    with pytest.raises(ValidationError, match=scale):
        UnitsConfig(system="SI", characteristic_scales={scale: value})


def test_a_finite_positive_scale_is_accepted() -> None:
    scales = CharacteristicScalesConfig(
        density=1e-3, temperature=300.0, length=2.5, time=1e-9
    )

    assert (scales.density, scales.temperature, scales.length, scales.time) == (
        1e-3,
        300.0,
        2.5,
        1e-9,
    )
