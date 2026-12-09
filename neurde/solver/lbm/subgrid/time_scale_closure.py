# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
A closure that settles the relaxation time of a population.

The file holds ``TimeScaleClosure``, what the two kinds of closure of an averaged equation
of the LBM have in common. A subgrid-scale closure (:mod:`neurde.solver.lbm.subgrid.eddy`),
an effective-viscosity closure (:mod:`neurde.solver.lbm.subgrid.effective_viscosity`) and
the shock viscosity subclass it. ``SubgridClosures`` calls all of them through this
one interface, so the two families need not import each other.

A subgrid-scale closure raises the relaxation time by the dissipation of the eddies the
grid does not resolve. An effective-viscosity closure scales the viscosity by what the
solid of a homogenized medium does to it. They close different averages (a filter of the
flow, a volume average over a pore space), but the solver treats them alike. Each takes the
time scale the one before it left and returns the one the collision relaxes by, in a fixed
order. The order is the medium, then the eddies, which are read against the viscosity the
medium left, then the boundary floor.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import nn

from neurde.fields import Fields
from neurde.fields.variables.reads import ReadsVariables
from neurde.fields.variables.spec import VariableSpec

if TYPE_CHECKING:
    from neurde.context.context import NeurdeContext
    from neurde.context.numeric import Numeric
    from neurde.obstacles.case_obstacles import CaseObstacles
    from neurde.simulation.statistics import SimulationStatistics


class TimeScaleClosure(ReadsVariables, nn.Module):
    """
    A closure that settles the relaxation time of a population.

    Args:
        numeric: The device and the precision of the run.
    """

    numeric: Numeric
    simulation_statistics: SimulationStatistics | None

    def __init__(self, numeric: Numeric) -> None:
        super().__init__()
        self.numeric = numeric
        self.simulation_statistics = None

    @classmethod
    def variables(cls) -> tuple[VariableSpec, ...]:
        """
        List what the closure writes on the carrier.

        Returns:
            The variable specifications. The base class writes none.
        """
        return ()

    def declare_units(self, ctx: NeurdeContext) -> None:
        """
        Add the closure's variables to the table of *ctx*, right after it is built.

        Args:
            ctx: The context of the run.
        """
        ctx.declare(type(self).variables())

    def require_domain(
        self,
        *,
        periodic_axes: frozenset[int],
        obstacles: CaseObstacles,
        decomposed: bool,
    ) -> None:
        """
        Refuse a domain that the closure cannot act on.

        The solver calls this once the boundaries are built. The base class refuses
        nothing.

        Args:
            periodic_axes: The spatial axes that wrap.
            obstacles: The obstacles of the case.
            decomposed: Whether the domain is decomposed over ranks.
        """
        del periodic_axes, obstacles, decomposed

    def forward(
        self, fields: Fields, *, dist_label: str, time_scale: torch.Tensor
    ) -> torch.Tensor:
        """
        Settle the relaxation time that the collision of ``dist_label`` applies.

        *time_scale* is the one that the physics and the closures before this one left. The
        closure settles it by its own. The solver calls this before the collision, with the
        populations and their equilibrium in ``fields.dists``.

        Args:
            fields: The carrier of the step.
            dist_label: The population that the collision relaxes.
            time_scale: The time scale before this closure.

        Returns:
            The time scale after this closure.

        Raises:
            NotImplementedError: Always. A subclass must override the method.
        """
        raise NotImplementedError
