# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define the isothermal MHD physics for the lattice Boltzmann solver.

The populations are F and Gmag.

The module is separate from the shared physics because the lattice step is the
solver's: the solver layer owns the class and ``neurde.physics_schemes.load_plugins``
imports it so that ``@register_physics_family`` runs.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar, override

from neurde.kinetic.moments import Moment, Term
from neurde.kinetic.populations import (
    LBMPopulation,
    LBMPopulationModel,
)
from neurde.physics_schemes.mhd.parameters import MhdPhysicsParameters
from neurde.physics_schemes.mhd.physics import MHD
from neurde.physics_schemes.registry import register_physics_family
from neurde.solver.lbm.physics.base import LBMPhysics

if TYPE_CHECKING:
    from neurde.fields import Fields
    from neurde.solver.lbm.collide_step import CollideStep


@register_physics_family("lbm")
class LBMMHD(LBMPhysics[MhdPhysicsParameters], MHD):
    """
    The isothermal MHD physics as the lattice Boltzmann solver steps it.

    The class declares the populations of the lattice and the hooks of the lattice step.
    The shared class holds the rest.
    """

    populations: ClassVar[LBMPopulationModel] = LBMPopulationModel(
        (
            # The magnetic stress is in the second moment of F's equilibrium and
            # the induction flux in the first of Gmag's: only these carry them.
            LBMPopulation(
                "F",
                moment="density_moment",
                numeric_closures=frozenset({"mhd_f"}),
            ),
            LBMPopulation(
                "Gmag",
                vector=True,
                signed=True,
                numeric_closures=frozenset({"mhd_g"}),
            ),
        ),
        (
            Moment("density", Term("F", 0)),
            Moment("momentum_density", Term("F", 1)),
            Moment("magnetic_field", Term("Gmag", 0, node_axis=2)),
        ),
        mass_label="F",
    )

    @override
    def collide(self, fields: Fields, step: CollideStep) -> None:
        """
        Collide ``F``, then ``Gmag``, then deliver the sources.

        ``F`` takes the stabilizer. ``Gmag`` relaxes at its own resistive time and reuses
        the scale of ``F``.

        Args:
            fields: The fields of the run.
            step: The collide step that provides the relaxation and the source delivery.
        """
        times = self.viscous_times(fields.observables, **self.lattice_step())
        step.relax("F", times["F"], stabilized=True)
        step.relax("Gmag", times["Gmag"], stabilized=False, own_time=True)
        step.deliver_sources()
