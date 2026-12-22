# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define the compressible MHD physics for the lattice Boltzmann solver.

The populations are F, Gmom, G and Gmag.

The module is separate from the shared physics because the lattice step is the
solver's: the solver layer owns the class and ``neurde.physics_schemes.load_plugins``
imports it so that ``@register_physics_family`` runs.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, ClassVar, override

import torch
from torch import Tensor

from neurde.fields import Fields
from neurde.fields.variables.names import viscous_time_key
from neurde.kinetic.moments import Moment, Term, spread_zeroth
from neurde.kinetic.populations import (
    LBMPopulation,
    LBMPopulationModel,
)
from neurde.physics_schemes.base.moment_source import HALF, MomentSource, SourceAt
from neurde.physics_schemes.common.capabilities import (
    SourcePopulations,
)
from neurde.physics_schemes.compressible_mhd.parameters import (
    CompressibleMhdPhysicsParameters,
)
from neurde.physics_schemes.compressible_mhd.physics import CompressibleMhd
from neurde.physics_schemes.registry import register_physics_family
from neurde.solver.lbm.physics.base import LBMPhysics
from neurde.units.relaxation import time_scale_of

if TYPE_CHECKING:
    from neurde.obstacles.case_obstacles import CaseObstacles
    from neurde.solver.lbm.boundaries.base import BaseBoundary
    from neurde.solver.lbm.collide_step import CollideStep


@register_physics_family("lbm")
class LBMCompressibleMhd(
    LBMPhysics[CompressibleMhdPhysicsParameters],
    CompressibleMhd,
    SourcePopulations,
):
    """
    The compressible MHD physics as the lattice Boltzmann solver steps it.

    The class declares the populations of the lattice and the hooks of the lattice step.
    The shared class holds the rest.
    """

    populations: ClassVar[LBMPopulationModel] = LBMPopulationModel(
        (
            LBMPopulation(
                "F",
                moment="density_moment",
                numeric_closures=frozenset({"flux_mass"}),
            ),
            LBMPopulation(
                "Gmom",
                vector=True,
                signed=True,
                numeric_closures=frozenset({"flux_momentum"}),
            ),
            LBMPopulation(
                "G",
                numeric_closures=frozenset({"flux_energy"}),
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
            Moment("momentum_density", Term("Gmom", 0, node_axis=2)),
            Moment("energy_density", Term("G", 0)),
            Moment("magnetic_field", Term("Gmag", 0, node_axis=2)),
        ),
        mass_label="F",
    )

    @override
    def collide(self, fields: Fields, step: CollideStep) -> None:
        """
        Collide ``F``, ``Gmom``, ``G`` and ``Gmag``, then deliver the sources.

        ``F`` takes the stabilizer. The others reuse the scale that ``F`` set.

        Args:
            fields: The fields of the run.
            step: The collide step that provides the relaxation and the source delivery.
        """
        times = self.viscous_times(fields.observables, **self.lattice_step())
        step.relax("F", times["F"], stabilized=True)
        step.relax("Gmom", times["Gmom"], stabilized=False)
        step.relax("G", times["G"], stabilized=False)
        step.relax("Gmag", times["Gmag"], stabilized=False, own_time=True)
        step.deliver_sources()

    @override
    def require_domain(
        self,
        *,
        periodic_axes: frozenset[int],
        obstacles: CaseObstacles,
        decomposed: bool,
        conditions: Sequence[BaseBoundary],
    ) -> None:
        """
        Accept a periodic box only.

        The equilibria of the walls and faces of the other physics are not built for populations
        that carry fluxes.

        Args:
            periodic_axes: The spatial axes that wrap. Every axis must wrap.
            obstacles: The obstacles of the case. There must be none.
            decomposed: Whether a decomposition cuts the domain. The method does not read it.
            conditions: The boundary conditions of the domain faces. The method does not read them.

        Raises:
            NotImplementedError: If the case has an obstacle, or if an axis does not wrap.
        """
        del decomposed, conditions
        if obstacles:
            raise NotImplementedError(
                "compressible_mhd has no wall for its populations yet; the domain "
                "must have no obstacle"
            )
        if periodic_axes != frozenset(range(self.lattice.D)):
            raise NotImplementedError(
                "compressible_mhd has no domain-face condition for its populations "
                "yet; every axis must be periodic"
            )

    @override
    def source_time_scale(
        self, fields: Fields, label: str, momentum_time_scale: Tensor
    ) -> Tensor:
        """
        Return the time scale that the collision left for each population.

        The collision left it in ``fields.mesoscopic``.

        Each population relaxes in its own time. The time of the field is that of its resistivity.

        Args:
            fields: The fields of the run.
            label: The population label.
            momentum_time_scale: The momentum time scale. The method does not read it.

        Returns:
            The time scale of the population ``label``.
        """
        del momentum_time_scale
        return time_scale_of(fields.mesoscopic[viscous_time_key(label)])

    @override
    def half_step_moments(
        self,
        fields: Fields,
        moments: dict[str, Tensor],
        external: SourceAt | None = None,
    ) -> dict[str, Tensor]:
        """
        Advance the moments by the half step of the Powell source.

        The moments are those that the populations hold.

        The source couples the momentum and the field through the divergence ``d`` that the
        populations keep. The updates are ``p* = p - (d/2) B*`` and ``B* = B - (d/2) p* / rho``. So

        ``p* = (p - (d/2) B) / (1 - d^2 / (4 rho))``, ``B* = B - (d / 2) p* / rho``,

        and the energy takes the work ``E* = E - (d/2) (p* . B*) / rho``. This is the trapezoid rule
        of the source at the state that it reports, solved where it stands. It is the same solve as
        :func:`~neurde.physics_schemes.base.moment_source.solve_response` for a response
        that is a multiple of the identity. The step has no forcing law.

        Args:
            fields: The fields of the run. The method does not read them.
            moments: The moments that the populations hold.
            external: The external source. It must be ``None``, because the physics takes no forcing
                law.

        Returns:
            The moments with the momentum density, the magnetic field and the energy density
            advanced.
        """
        del fields
        assert external is None, "compressible_mhd takes no forcing law"
        density = self.numeric.clamp_floor(moments["density"])
        momentum, magnetic = moments["momentum_density"], moments["magnetic_field"]
        divergence = self.stencil.divergence(magnetic)
        denominator = self.numeric.clamp_eps(
            1.0 - HALF * HALF * divergence * divergence / density
        )
        momentum_star = (momentum - HALF * divergence * magnetic) / denominator
        magnetic_star = magnetic - HALF * divergence * momentum_star / density
        work = (momentum_star * magnetic_star).sum(dim=1, keepdim=True) / density
        return {
            **moments,
            "momentum_density": momentum_star,
            "magnetic_field": magnetic_star,
            "energy_density": moments["energy_density"] - HALF * divergence * work,
        }

    @override
    def population_source(
        self, fields: Fields, source: MomentSource
    ) -> dict[str, Tensor]:
        """
        Return each source of a zeroth moment on the population that carries it.

        The source enters by the weights of the nodes, ``w_i S``, with no first moment.

        Args:
            fields: The fields of the run.
            source: The source. The method reads its zeroth-moment parts.

        Returns:
            The source population, by population label.
        """
        vectors = self.populations.vector_components(self.context.grid.components)
        terms = {}
        for name, rate in source.zeroth.items():
            label = self.populations.carrier(name)
            terms[label] = spread_zeroth(
                torch.zeros_like(fields.dists[label]),
                self.lattice.static_weights,
                rate,
                node_axis=2 if label in vectors else 1,
            )
        return terms
