# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
A finite-volume solver `Kinetics` and `FrameMap` built by hand, with no solver behind them.

The compressible-fluid physics on the Gauss-Hermite product lattice (D2Q16 for both
populations) with the equilibria of the fixed gauge as their components: what a test of
a semi-Lagrangian or the finite-volume solver piece needs and nothing of a case.
"""

from __future__ import annotations

from collections.abc import Mapping

from neurde.equilibrium_closures import get_equilibriums
from neurde.equilibrium_closures.base_equilibrium import EquilibriumSet
from neurde.kinetic.contracts import GradPopulationContract
from neurde.kinetic.gauge import FixedGauge
from neurde.lattice import Lattice
from neurde.solver.finite_volume.physics.compressible_fluids import (
    FiniteVolumeCompressibleFluids,
)
from neurde.solver.finite_volume.populations.frames import FixedFrameMap, FrameMap
from neurde.solver.finite_volume.populations.kinetics import Kinetics
from neurde.solver.finite_volume.populations.population_map import PopulationLatticeMap
from tests.support.configs import lattice_config
from tests.support.physics import lattice, physics_for

GAS = {
    "prandtl": 1.0,
    "specific_heat_ratio": 1.4,
    "dynamic_viscosity": 0.1,
    "R_specific": 1.0,
}


def finite_volume_equilibria(
    physics: FiniteVolumeCompressibleFluids, lattices: Mapping[str, Lattice]
) -> EquilibriumSet:
    """The equilibrium components of the compressible physics' populations, built from
    the physics' own closures the way a run builds them (``ft`` and ``gt``, each on the
    lattice *lattices* gives its label)."""
    context = physics.context
    return get_equilibriums(
        equilibrium_configs=physics.populations.equilibrium_closures_under(None),
        lattice_config=lattice_config(physics.lattice.name),
        logger=physics.logger,
        context=context,
        lattices=lattices,
        equilibrium_keys={
            population.label: population.equilibrium
            for population in physics.populations.populations
        },
    )


def finite_volume_kinetics(
    dynamic_viscosity: float = GAS["dynamic_viscosity"],
    *,
    f_lattice: Lattice | None = None,
    g_lattice: Lattice | None = None,
    parameters: Mapping[str, float] | None = None,
) -> Kinetics:
    """A compressible-fluid `Kinetics` on D2Q16 (or *f_lattice*) in the fixed gauge
    (``g`` on *g_lattice* if given), with the physics' own equilibria as its
    components (the populations ``ft`` and ``gt``)."""
    f_lattice = f_lattice or lattice("D2Q16")
    g_lattice = g_lattice or f_lattice
    physics = physics_for(
        FiniteVolumeCompressibleFluids,
        parameters or {**GAS, "dynamic_viscosity": dynamic_viscosity},
        velocity_set=f_lattice,
    )
    equilibria = finite_volume_equilibria(physics, {"ft": f_lattice, "gt": g_lattice})
    gauge = FixedGauge(f_lattice.reference_temperature)
    for equilibrium in equilibria.values():
        equilibrium.use_gauge(gauge)
    return Kinetics(
        numeric=physics.numeric,
        physics=physics,
        lattice_map=PopulationLatticeMap.from_contracts(
            f_lattice,
            {GradPopulationContract.F: f_lattice, GradPopulationContract.G: g_lattice},
        ),
        gauge=gauge,
        equilibria=equilibria,
    )


def frame_map(kinetics: Kinetics, *, dim: int) -> FrameMap:
    """The frame map of *kinetics* on a mesh of *dim* axes: the lattice channels beyond
    them carry no velocity."""
    return FixedFrameMap(
        kinetics.numeric,
        kinetics,
        tuple(range(dim, kinetics.lattice_for(GradPopulationContract.F).D)),
    )
