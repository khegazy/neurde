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
from typing import TYPE_CHECKING, ClassVar, override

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
    from neurde.config.collisions.common.base_collision import CollisionConfigBase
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

    accepts_filter: ClassVar[bool] = True
    """The MRT collision accepts a filter, except with ``sigma`` set
    (:meth:`check_filter`): a cell outside the acting cells takes the BGK collide."""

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

    @classmethod
    @override
    def check_filter(cls, config: CollisionConfigBase) -> None:
        """
        Refuse a filter with ``sigma`` set, whose strain rate reads the neighbours.

        The hybrid stress takes a central difference of the velocity
        (``ModalRelaxation.hybrid_stress_correction``), which on the acting cells alone
        would be taken between unrelated cells.

        Args:
            config: The ``collision:`` block.

        Raises:
            ValueError: If *config* has a filter and ``sigma``, or for the reasons of
                :meth:`BaseCollision.check_filter`.
        """
        if (
            config.filter is not None
            and isinstance(config, MRTCollision)
            and config.sigma is not None
        ):
            raise ValueError(
                "the MRT collision with sigma set (the hrr preset) differences the "
                "velocity over the neighbours of a cell, so it computes every cell and "
                "takes no filter: remove `filter`, or unset `sigma`"
            )
        super().check_filter(config)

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

    @override
    def acting_cells(self, fields: Fields) -> torch.Tensor | None:
        """
        Return ``None`` with ``sigma``, and the cells of the base otherwise.

        The hybrid stress reads the neighbours of a cell, so with ``sigma`` every cell
        acts.

        Args:
            fields: The carrier, in the solver's units.

        Returns:
            A boolean tensor of shape ``(batch, 1, *grid)``, or ``None``.
        """
        return None if self.sigma is not None else super().acting_cells(fields)

    @override
    def collide(
        self,
        fields: Fields,
        *,
        dist_label: str | None,
        state_equilibrium: torch.Tensor | None,
        features: torch.Tensor | None,
        cells: torch.Tensor | None,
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
            features: Ignored: MRT has no network.
            cells: The acting cells, or ``None`` for every cell. The others take the BGK
                collide.

        Raises:
            ValueError: If the collision has no lattice for ``dist_label``.
        """
        del features
        assert dist_label is not None  # BaseCollision.forward refuses the call
        dists = fields.dists
        if dist_label not in self.relaxations:
            raise ValueError(
                f"The MRT collision was given no lattice for the population "
                f"{dist_label!r}; it has {sorted(self.relaxations)}."
            )
        relaxation = self.relaxations[dist_label]
        grid_F, grid_Feq = dists[dist_label], dists[dist_label + "eq"]
        grid_omega = torch.broadcast_to(
            1.0 / fields.mesoscopic["time_scale"],
            (grid_F.shape[0], 1, *grid_F.shape[2:]),
        )
        F = self.gather_acting(grid_F, cells)
        Feq = self.gather_acting(grid_Feq, cells)
        omega = self.gather_acting(grid_omega, cells)
        reference = (
            Feq
            if state_equilibrium is None
            else self.gather_acting(state_equilibrium, cells)
        )
        collided = F - relaxation.relax(F, F - reference, omega, lambda rate: rate)
        if self.sigma is not None:
            collided = collided + (1.0 - omega) * relaxation.hybrid_stress_correction(
                F, F - reference, 1.0 / omega, self.sigma
            )
        if state_equilibrium is not None:
            collided = collided + omega * (Feq - reference)

        n_cells = F.shape[0] * prod(F.shape[2:])
        Q = F.shape[1]
        add_simulation_flops(
            self,
            f"collision/{dist_label}/mrt",
            bgk_collision_flops(n_spatial_points=n_cells, lattice_q=Q)
            + relaxation.flops(n_cells, Q)
            + (0 if self.sigma is None else relaxation.hybrid_flops(n_cells, Q)),
        )
        # The cells outside the acting cells take the BGK collide, as BGK writes it.
        collided = self.scatter_acting(
            collided,
            cells,
            0.0
            if cells is None
            else grid_F + (grid_Feq - grid_F) / fields.mesoscopic["time_scale"],
        )
        dists[f"{dist_label}_collided"] = collided
