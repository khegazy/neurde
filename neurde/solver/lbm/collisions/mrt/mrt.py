# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Multiple-relaxation-time (MRT) collision.

The file holds the collision, which ``plugins.py`` registers as ``MRT``. The operator on
moments is in ``modal.py``. So this file holds only the collision step, the binding of
the population rest and the domain check of the hybrid stress.

The collision takes the departure of the populations from equilibrium to moments. Each
moment relaxes at its own rate, and the result is taken back. In formula,
``f' = f - M^-1 S M (f - feq)`` with ``S`` diagonal [@Lallemand2000]. The
operator is :class:`~neurde.solver.lbm.collisions.mrt.modal.ModalRelaxation` at one step
of unit length. Its bases, rates and central moments are described there. The
hydrodynamic modes relax at ``1 / time_scale``, the rate that the physics asks for. So
the viscosity is the one BGK has, and a population source built for BGK is delivered as
it is. The Guo prefactor ``1 - 1 / (2 tau)`` is such a source. Only the ghost modes, and
for the orthogonal basis the bulk mode ``e``, take other rates.

With every rate ``1 / time_scale`` this is BGK. With the ghost modes at rate 1 it is a
regularized collision. It drops the part of the departure that no hydrodynamic moment
carries. That keeps a nearly inviscid flow (``tau`` just above 1/2) from growing
grid-scale noise.

With the central Hermite basis and ``sigma`` set, the collision relaxes a mix of two
stresses. The mix is ``sigma a + (1 - sigma) (-2 rho theta tau S)``. Here ``a`` is the
stress of the populations themselves. The strain rate ``S`` comes from a central
difference of the velocity. This is the hybrid recursive regularized collision
[@Jacob2018, Eqs. 31, 36]. The finite-difference
stress does not see the grid-scale content of the populations. So the scales of a few
cells are damped without a closure, by a k^4 term that stays finite as ``time_scale``
tends to 1/2 (``docs/lattice-boltzmann/collisions.qmd``).
"""

from __future__ import annotations

from collections.abc import Mapping
from math import prod
from typing import TYPE_CHECKING, override

import torch

from neurde.config.collisions.common.moment_bases import MRTBasis
from neurde.config.collisions.mrt.mrt import MRTCollision
from neurde.config.components.subgrid import require_periodic_stencil
from neurde.fields import Fields
from neurde.lattice import Lattice
from neurde.simulation.flop_formulas import bgk_collision_flops
from neurde.simulation.flops import add_simulation_flops
from neurde.solver.lbm.collisions.common.base_collision import BaseCollision
from neurde.solver.lbm.collisions.common.collision_registry import register_collision
from neurde.solver.lbm.collisions.mrt.modal import ModalRelaxationSet

if TYPE_CHECKING:
    from neurde.context.context import NeurdeContext
    from neurde.logging import NeurdeProcessLog
    from neurde.obstacles.case_obstacles import CaseObstacles


@register_collision("MRT")
class MRT(BaseCollision[MRTCollision]):
    """
    The MRT collision.

    Args:
        config: The ``collision:`` block.
        context: The run's context.
        logger: The process log of the run.
        lattices: The lattice of each population, by label. It must not be empty.

    Raises:
        ValueError: If ``lattices`` is missing or empty.

    Attributes:
        reads_state_equilibrium: True. The collision measures the departure that it
            relaxes mode by mode against the equilibrium of the moments of the
            populations. So the half step of a force is not relaxed at a ghost rate.
        relaxations: The :class:`~neurde.solver.lbm.collisions.mrt.modal.ModalRelaxation`
            of each population, by label. Populations on one lattice share it.
        sigma: The weight of the stress of the populations in the hybrid stress.
            ``None`` when the collision is not hybrid.
    """

    reads_state_equilibrium = True
    relaxations: ModalRelaxationSet

    def __init__(
        self,
        config: MRTCollision,
        *,
        context: NeurdeContext,
        logger: NeurdeProcessLog,
        lattices: Mapping[str, Lattice] | None = None,
    ) -> None:
        super().__init__(config, context=context, logger=logger, lattices=lattices)
        if not lattices:
            raise ValueError("The MRT collision works in moments of the lattice.")
        self.relaxations = ModalRelaxationSet(self.numeric, lattices, config)
        self.sigma = config.sigma
        if config.basis == MRTBasis.CENTRAL_HERMITE:
            # The shift of the central moments is ``sum F c / sum F``: of a field, whose
            # zeroth moment crosses zero, it is not defined.
            self.relaxes = "unsigned"

    @override
    def require_domain(
        self,
        *,
        periodic_axes: frozenset[int],
        obstacles: CaseObstacles,
        decomposed: bool,
    ) -> None:
        # Link walls are solid cells in the stencil; a continuum-IBM obstacle is not.
        if self.sigma is None:
            return
        dimension = next(iter(self.lattices.values())).D
        require_periodic_stencil(
            "collision: sigma",
            periodic=len(periodic_axes) == dimension,
            obstructed=bool(obstacles.link_walls),
            decomposed=decomposed,
        )

    def bind_population_rest(self, label: str, rest: torch.Tensor) -> None:
        """
        Bind the weights of a population that is stored as ``f - w``.

        The shift is for the low precision capability [@Lehmann2022]. The central moments are about the momentum over the whole mass, so the sum of
        the rest joins the mass.

        Args:
            label: The label of the population.
            rest: The weights ``w`` over the links.
        """
        self.relaxations[label].rest_mass = rest.sum()

    def forward(
        self,
        fields: Fields,
        *,
        dist_label: str,
        state_equilibrium: torch.Tensor | None = None,
        is_normalized: bool = False,
    ) -> None:
        """
        Collide one population with its modal relaxation.

        The result is ``f' = f - R (f - feq_state) + omega (feq - feq_state)``. ``R`` is
        the modal relaxation. On a forced step the departure is measured against the
        equilibrium of the moments of the populations (``feq_state``), which carries
        none of the force. The shift of ``feq`` by the half step relaxes at the viscous
        rate ``omega``, as a Guo source assumes. Relaxing it mode by mode would deliver
        the force at the ghost rates. Without a force, ``feq_state`` is ``feq``.

        Args:
            fields: The run's fields.
            dist_label: The population to collide.
            state_equilibrium: The equilibrium of the moments of the populations.
                ``None`` means ``feq``.
            is_normalized: Whether *fields* is already in the solver's units, as in a
                run, whose step normalized the carrier. ``False`` normalizes it on entry
                and denormalizes it on exit (:meth:`BaseCollision.normalized`).

        Raises:
            ValueError: If the collision has no lattice for ``dist_label``.
        """
        with self.normalized(fields, is_normalized=is_normalized):
            dists = fields.dists
            F = dists[dist_label]
            omega = torch.broadcast_to(
                1.0 / fields.mesoscopic["time_scale"],
                (F.shape[0], 1, *F.shape[2:]),
            )

            if dist_label not in self.relaxations:
                raise ValueError(
                    f"The MRT collision was given no lattice for the population "
                    f"{dist_label!r}; it has {sorted(self.relaxations)}."
                )
            relaxation = self.relaxations[dist_label]
            Feq = dists[dist_label + "eq"]
            reference = Feq if state_equilibrium is None else state_equilibrium
            collided = F - relaxation.relax(F, F - reference, omega, lambda rate: rate)
            if self.sigma is not None:
                collided = collided + (
                    1.0 - omega
                ) * relaxation.hybrid_stress_correction(
                    F, F - reference, 1.0 / omega, self.sigma
                )
            if state_equilibrium is not None:
                collided = collided + omega * (Feq - state_equilibrium)

            n_cells = F.shape[0] * prod(F.shape[2:])
            Q = F.shape[1]
            add_simulation_flops(
                self,
                f"collision/{dist_label}/mrt",
                bgk_collision_flops(n_spatial_points=n_cells, lattice_q=Q)
                + relaxation.flops(n_cells, Q)
                + (0 if self.sigma is None else relaxation.hybrid_flops(n_cells, Q)),
            )
            dists[f"{dist_label}_collided"] = collided
