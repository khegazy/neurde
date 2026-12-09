# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/solver/finite_volume/populations/population_map.py`: which lattice carries which population.

The finite-volume solver binds a stencil to each population contract: the same lattice for f and g by
default, or a separate one for g (a D2Q9 g beside a D2Q16 f).
"""

from __future__ import annotations

from neurde.kinetic.contracts import GradPopulationContract
from neurde.solver.finite_volume.populations.population_map import PopulationLatticeMap
from tests.support.physics import lattice


def test_single_map_aliases_one_lattice_for_every_population() -> None:
    d2q16 = lattice("D2Q16")
    population_map = PopulationLatticeMap.single(d2q16)
    assert population_map.is_single
    assert population_map.for_contract(GradPopulationContract.F) is d2q16
    assert population_map.for_contract(GradPopulationContract.G) is d2q16


def test_dual_map_gives_f_and_g_their_own_lattices() -> None:
    lattice_f, lattice_g = lattice("D2Q16"), lattice("D2Q9")
    population_map = PopulationLatticeMap.from_contracts(
        lattice_f,
        {GradPopulationContract.F: lattice_f, GradPopulationContract.G: lattice_g},
    )
    assert not population_map.is_single
    assert population_map.for_contract(GradPopulationContract.F) is lattice_f
    assert population_map.for_contract(GradPopulationContract.G) is lattice_g
    assert population_map.for_contract(GradPopulationContract.F).Q == 16
    assert population_map.for_contract(GradPopulationContract.G).Q == 9
