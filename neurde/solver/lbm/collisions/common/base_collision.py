# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define BaseCollision, the interface that every collision implements.

The class carries the flags that tell the solver what to hand a collision and what the
collision refuses. Every family folder under ``collisions/`` subclasses it, so it sits in
``common/``. A separate file lets ``collision_registry.py`` import it.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, ClassVar

import torch
from torch import nn

from neurde.fields import Fields
from neurde.fields.variables.reads import ReadsVariables
from neurde.fields.variables.spec import VariableSpec
from neurde.kinetic.populations import Relaxes

if TYPE_CHECKING:
    from neurde.config.collisions.common.base_collision import CollisionConfigBase
    from neurde.context.context import NeurdeContext
    from neurde.context.numeric import Numeric
    from neurde.lattice import Lattice
    from neurde.obstacles.case_obstacles import CaseObstacles
    from neurde.simulation.statistics import SimulationStatistics
    from neurde.solver.lbm.collisions.common.base_stabilizer import BaseStabilizer


class BaseCollision[ConfigT: CollisionConfigBase](ReadsVariables, nn.Module):
    """
    The interface of a collision, which relaxes populations toward their equilibrium.

    The solver builds one collision per run, binds a stabilizer to it and calls it once
    for each population that it relaxes.

    Args:
        config: The collision's configuration.
        numeric: The run's device, precision and guards.
        lattices: The velocity sets that the populations live on, by label. The
            components of a vector population appear too, because the solver collides
            them one at a time. Only a collision that works in moments of the
            populations (MRT, KBC) reads them. ``None`` means no lattice.
    """

    relaxes: Relaxes = "all"
    """
    The populations of the physics that this collision relaxes.

    :meth:`~neurde.kinetic.populations.PopulationModel.relaxed_by` reads it. A collision
    that works on a population as a mass-like one acts about the velocity the population
    carries, ``sum F c / sum F``. Such a collision leaves out a population that is not
    mass-like. The zeroth moment of a field, a magnetic component, has either sign.
    """
    reads_state_equilibrium: ClassVar[bool] = False
    """
    Whether the collision or its stabilizer measures the departure.

    The departure is that from equilibrium (the entropic collision, KBC and MRT measure
    it). On a forced step the solver then gives the collision ``state_equilibrium``, the
    equilibrium of the moments of the populations. A collision that relaxes ``Feq - F``
    at a rate that ignores the departure (BGK) needs no more than ``Feq``.
    """
    numeric: Numeric
    config: ConfigT
    simulation_statistics: SimulationStatistics | None
    stabilizer: BaseStabilizer[Any] | None
    """
    The model that sets the scale this collision relaxes with, numeric or learned.

    The solver binds it once the collision is built (:meth:`bind_stabilizer`). BGK and
    MRT never call it.
    """

    def __init__(
        self,
        config: ConfigT,
        numeric: Numeric,
        lattices: Mapping[str, Lattice] | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.numeric = numeric
        self.lattices = dict(lattices or {})
        self.simulation_statistics = None
        self.stabilizer = None

    def bind_stabilizer(self, stabilizer: BaseStabilizer[Any]) -> None:
        """
        Hand the collision the model that sets its scale.

        Args:
            stabilizer: The stabilizer, numeric or learned.
        """
        self.stabilizer = stabilizer

    def bind_periodic_axes(self, periodic_axes: frozenset[int]) -> None:
        """
        Tell the stabilizer which axes of the grid wrap.

        A stabilizer that reads the neighbours of a cell takes this. A collision without
        a stabilizer ignores the call.

        Args:
            periodic_axes: The indices of the grid axes that are periodic.
        """
        if self.stabilizer is not None:
            self.stabilizer.bind_periodic_axes(periodic_axes)

    @classmethod
    def variables(cls, D: int) -> tuple[VariableSpec, ...]:
        """
        Return no variable of its own.

        A collision writes ``{label}_collided`` and the relaxation scales. The solver and
        the stabilizer declare all of them.

        Args:
            D: The number of spatial dimensions.

        Returns:
            An empty tuple.
        """
        del D
        return ()

    def declare_units(self, ctx: NeurdeContext) -> None:
        """
        Add the variables and quantities of this collision to the table of *ctx*.

        The solver calls this right after it builds the collision.

        Args:
            ctx: The run's context, which owns the table.
        """
        ctx.declare(type(self).variables(ctx.grid.D))

    def require_domain(
        self,
        *,
        periodic_axes: frozenset[int],
        obstacles: CaseObstacles,
        decomposed: bool,
    ) -> None:
        """
        Refuse a domain that the collision cannot act on.

        The solver calls this once the boundaries are built. By default the collision
        accepts every domain. A collision that differences the velocity of its
        populations takes a periodic domain only.

        Args:
            periodic_axes: The indices of the grid axes that are periodic.
            obstacles: The obstacles of the case.
            decomposed: Whether the domain is split across ranks.
        """
        del periodic_axes, obstacles, decomposed

    def forward(
        self,
        fields: Fields,
        *,
        dist_label: str,
        state_equilibrium: torch.Tensor | None = None,
        stabilized: bool = True,
    ) -> None:
        """
        Collide one population label in ``fields``.

        The method changes ``fields.dists`` and ``fields.mesoscopic`` in place. A
        subclass implements it.

        Args:
            fields: The run's fields.
            dist_label: The label of the population to collide.
            state_equilibrium: The equilibrium of the moments of the populations, on a
                step whose force has shifted the observables that ``Feq`` is built from.
                ``None`` on any other step. A collision that sets
                :attr:`reads_state_equilibrium` measures the departure against it. It
                relaxes the shift ``Feq - state_equilibrium`` at the viscous rate. A Guo
                source, delivered at ``1 - 1/(2 tau)``, assumes that rate.
            stabilized: Whether the stabilizer sets the scale for this population. Only
                a collision with a stabilizer, the entropic BGK, reads it. A population
                that relaxes beside the one the stabilizer set the scale for reuses the
                scale on ``fields.mesoscopic``. The ``G`` of the compressible physics
                reuses the scale that ``F`` computed before it. A collision without a
                stabilizer takes no notice.

        Raises:
            NotImplementedError: Always. A subclass overrides the method.
        """
        raise NotImplementedError

    def time_scale(self, fields: Fields) -> torch.Tensor:
        """
        Return the time scale this collision applied, per cell, in the current step.

        The scale is the one after any stabilizer. It differs from
        ``fields.mesoscopic["time_scale"]``, which holds the ``tau`` that the closures and
        the floor left before the stabilizer. The two are the same when the collision has
        no stabilizer.

        A population source needs this scale for its ``1 - 1/(2 tau)`` prefactor. Take a
        collision of rate ``omega`` and a source built with ``omega_s``. The delivered
        force is ``F (1 + (omega - omega_s) / 2)``. So the source wants the rate actually
        used. A BGK collision with constant ``tau`` applied the ``time_scale``
        of the physics. The solver publishes the result as
        ``fields.mesoscopic["momentum_time_scale"]``. The Prandtl correction of the
        compressible physics reads it.

        Args:
            fields: The run's fields, in the step to read.

        Returns:
            The time scale ``tau`` of each cell, in lattice time.
        """
        return fields.mesoscopic["time_scale"]
