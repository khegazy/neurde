# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The names under which a population's derived copies and vector components are carried.

The file also holds the units that those names take from the moment that the population
reconstructs. The physics parameters, the lattice solver and the vector stream import
it. It is a separate file because the names are one convention for those layers, and the
file imports only the units table.
"""

from __future__ import annotations

from collections.abc import Mapping

from neurde.units.table import UnitEntry, Units

# A population and the derived copies that share its dimension: equilibrium,
# post-collision, non-equilibrium and its norms.
DIST_FAMILY_SUFFIXES: tuple[str, ...] = (
    "",
    "eq",
    "_collided",
    "neq",
    "neq_L1",
    "neq_L2",
    "neq_abs",
)

COMPONENT_SUFFIXES: tuple[str, ...] = ("", "eq", "_collided")
"""The copies of a vector population's component that a collision and a stream hold."""


def component_labels(label: str, n_components: int) -> tuple[str, ...]:
    """
    Build the keys of the scalar populations that carry a vector population.

    An operator that knows only scalar populations, such as a collision or a stream,
    works on these keys while it handles the vector population.

    Args:
        label: The key of the vector population.
        n_components: The number of components of the population.

    Returns:
        The keys ``<label>_alpha<i>``, one for each component.
    """
    return tuple(f"{label}_alpha{i}" for i in range(n_components))


def population_units(
    moment_of: Mapping[str, str],
    units: Units,
    vector_components: Mapping[str, int] | None = None,
) -> dict[str, UnitEntry]:
    """
    Build the unit entries of the populations and their derived copies.

    *moment_of* pairs each population with the moment that it sums to
    (:func:`~neurde.kinetic.moments.summed_moments`). The sum
    ``sum_q X_q ~ <moment>`` forces ``[X_q] = [moment]``. So nothing is authored here.
    Each population takes the own entry of its moment, which leaves one definition of
    that dimension. The lookup key stays the name of the population.

    *vector_components* gives the component count of each vector population. A vector
    population streams one component at a time, and the restack holds each as a scalar
    population of its own. The solver declares those. A component reconstructs the same
    moment as its parent, so it takes the same entry.

    Args:
        moment_of: The moment that each population sums to, by population name.
        units: The unit table of the run.
        vector_components: The number of components of each vector population, by name.
            ``None`` for no vector population.

    Returns:
        The unit entry of each population name, of each derived copy and of each
        component copy.

    Raises:
        ValueError: If a moment has no dimension in *units*.
    """
    family: dict[str, UnitEntry] = {}
    components = dict(vector_components or {})
    for dist, moment in moment_of.items():
        entry = units.get(moment)
        if entry is None or entry.factor is None:
            raise ValueError(
                f"population {dist!r} reconstructs {moment!r}, which has no dimension "
                "in the units. A moment must name a quantity in the core table "
                "or in the physics' own `unit_dimensions`."
            )
        names = [f"{dist}{suffix}" for suffix in DIST_FAMILY_SUFFIXES]
        for component in component_labels(dist, components.get(dist, 0)):
            names += [f"{component}{suffix}" for suffix in COMPONENT_SUFFIXES]
        family.update(dict.fromkeys(names, entry))
    return family
