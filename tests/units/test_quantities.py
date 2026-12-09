# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""Moment-pair derivation of the units table (`neurde/units/quantities.py`)."""

from __future__ import annotations

import pytest
from neurde.fields.variables.populations import DIST_FAMILY_SUFFIXES, population_units
from neurde.kinetic.moments import summed_moments
from neurde.physics_schemes.registry import PHYSICS_REGISTRY, get_populations
from tests.support.units import (
    all_physics_table,
)

DISTINCT_SCALES = {"mass": 2.0, "length": 3.0, "time": 5.0, "temperature": 7.0}


def _derived(
    moments: dict[str, str],
) -> tuple[dict[str, str], dict[str, float | None]]:
    """The labels and factors the builder derives for *moments*, beside the core's."""
    units = all_physics_table(DISTINCT_SCALES, 3)
    entries = {**dict(units.items()), **population_units(moments, units)}
    return (
        {name: entry.label for name, entry in entries.items()},
        {name: entry.factor for name, entry in entries.items()},
    )


@pytest.mark.parametrize("name", sorted(PHYSICS_REGISTRY))
def test_every_declared_moment_resolves(name: str) -> None:
    """
    A pairing may only name a quantity that has a dimension.

    A population of a pure number would not convert, which the table would only discover
    at recording time, far from the typo.
    """
    units = all_physics_table(DISTINCT_SCALES, 3)
    for dist, moment in summed_moments(get_populations(name, "lbm").moments).items():
        entry = units.get(moment)
        assert entry is not None, f"{name}: {dist} -> unregistered {moment!r}"
        assert entry.factor is not None, f"{name}: {dist} -> {moment!r} has no factor"


def test_derivation_copies_the_moment_pair_onto_the_whole_family() -> None:
    """``Sum_q X_q ~ <quantity>`` forces ``[X_q] = [quantity]``, so the family (``Xeq``,
    ``X_collided``, ``Xneq`` ...) shares it, each under its OWN key."""
    labels, factors = _derived({"F": "density"})

    assert labels["density"] == "kg/m^3"
    for suffix in DIST_FAMILY_SUFFIXES:
        assert labels[f"F{suffix}"] == labels["density"], suffix
        assert factors[f"F{suffix}"] == factors["density"], suffix


def test_compressible_pair_gets_two_different_dimensions() -> None:
    """``F`` is a density, ``G`` an energy per volume: not one 'population' unit."""
    labels, factors = _derived(
        summed_moments(get_populations("compressible_fluids", "lbm").moments)
    )

    assert labels["F"] == "kg/m^3"
    assert labels["G"] == labels["Geq"] == "J/m^3"
    assert factors["G"] == factors["energy_density"]
    assert factors["G"] != factors["F"]


def test_shallow_water_population_is_a_length_not_a_density() -> None:
    """The divergence that makes the pairing physics-owned."""
    shallow, shallow_factors = _derived(
        summed_moments(get_populations("shallow_water", "lbm").moments)
    )
    compressible, _ = _derived({"F": "density"})

    assert shallow["F"] == "m"
    assert shallow_factors["F"] == shallow_factors["height"]
    assert shallow["F"] != compressible["F"]


def test_mhd_vector_population_follows_the_magnetic_field() -> None:
    labels, factors = _derived(summed_moments(get_populations("mhd", "lbm").moments))

    assert labels["Gmag"] == labels["magnetic_field"]
    assert factors["Gmag"] == factors["magnetic_field"]


def test_an_unregistered_moment_raises_rather_than_silently_skipping() -> None:
    with pytest.raises(ValueError, match="not_a_quantity"):
        _derived({"F": "not_a_quantity"})
