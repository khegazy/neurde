# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define the weakly compressible isothermal fluid physics of the lattice solver.

The population is the density F.

The module is separate from the shared physics because the lattice step is the
solver's: the solver layer owns the class and ``neurde.physics_schemes.load_plugins``
imports it so that ``@register_physics_family`` runs.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar, override

import torch
from torch import Tensor

from neurde.kinetic.moments import Moment, Term
from neurde.kinetic.populations import (
    LBMPopulation,
    LBMPopulationModel,
)
from neurde.physics_schemes.common.capabilities import (
    GuoBodyForceTarget,
    RiemannInvariants,
)
from neurde.physics_schemes.registry import register_physics_family
from neurde.physics_schemes.weakly_compressible_isothermal_fluids.parameters import (
    WeaklyCompressibleFluidsPhysicsParameters,
)
from neurde.physics_schemes.weakly_compressible_isothermal_fluids.physics import (
    WeaklyCompressibleIsothermalFluids,
)
from neurde.solver.lbm.physics.base import LBMPhysics

if TYPE_CHECKING:
    from neurde.fields import Fields
    from neurde.solver.lbm.collide_step import CollideStep


@register_physics_family("lbm")
class LBMWeaklyCompressibleIsothermalFluids(
    LBMPhysics[WeaklyCompressibleFluidsPhysicsParameters],
    WeaklyCompressibleIsothermalFluids,
    RiemannInvariants,
    GuoBodyForceTarget,
):
    """
    The weakly compressible isothermal fluid physics of the lattice solver.

    The class declares the populations of the lattice and the hooks of the lattice step.
    The shared class holds the rest.
    """

    populations: ClassVar[LBMPopulationModel] = LBMPopulationModel(
        (LBMPopulation("F", moment="density_moment"),),
        (Moment("density", Term("F", 0)), Moment("momentum_density", Term("F", 1))),
        mass_label="F",
    )

    @override
    def collide(self, fields: Fields, step: CollideStep) -> None:
        """
        Collide the density population, then deliver the sources.

        Args:
            fields: The fields of the run.
            step: The collide step that provides the relaxation and the source delivery.
        """
        times = self.viscous_times(fields.observables, **self.lattice_step())
        step.relax("F", times["F"], stabilized=True)
        step.deliver_sources()

    @override
    def get_wave_speed(self, mass: Tensor) -> Tensor:
        """Return the isothermal sound speed ``c_s``, whatever the density."""
        return self.physics_parameters.fluid_sound_speed * torch.ones_like(mass)

    @override
    def get_riemann_invariant(self, mass: Tensor) -> Tensor:
        """Compute the Riemann invariant ``c_s ln(rho)``, since ``p = c_s^2 rho``."""
        # In an isothermal fluid, ``u +- c_s ln(rho)`` travel at ``u +- c_s``.
        return self.physics_parameters.fluid_sound_speed * torch.log(
            self.numeric.clamp_floor(mass)
        )

    @override
    def get_mass_from_riemann_invariant(self, invariant: Tensor) -> Tensor:
        """Compute the density ``exp(Phi / c_s)`` from the invariant."""
        return torch.exp(invariant / self.physics_parameters.fluid_sound_speed)
