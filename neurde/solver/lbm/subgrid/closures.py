# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The optional closures of the lattice step, held as one member of the solver.

The file holds ``SubgridClosures``. It applies the effective viscosity, the
eddy closure and the shock viscosity to the time scale of a population in a fixed
order. The LBM solver holds it as ``solver.subgrid``. The finite-volume solver has its own version
in ``finite_volume/subgrid``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch
from torch import nn

if TYPE_CHECKING:
    from neurde.context.context import NeurdeContext
    from neurde.fields import Fields
    from neurde.obstacles.case_obstacles import CaseObstacles
    from neurde.solver.lbm.subgrid.eddy.base_eddy_closure import BaseEddyClosure
    from neurde.solver.lbm.subgrid.effective_viscosity import EffectiveViscosity
    from neurde.solver.lbm.subgrid.shock import ShockViscosity
    from neurde.solver.lbm.subgrid.time_scale_closure import TimeScaleClosure


class SubgridClosures(nn.Module):
    """
    What a case may add to the relaxation time beyond the physics' own.

    The case states it in ``case.subgrid``. It can add three closures. They are an
    effective viscosity for a homogenized medium, an eddy closure for the scales the
    grid does not resolve, and a shock viscosity where a sensor sees a shock. Each is optional. A case with none
    leaves the time as the physics states it. The solver holds them together as
    ``solver.subgrid``.

    The finite-volume step reads the same three blocks and adds their times instead
    (:class:`~neurde.solver.finite_volume.subgrid.added.AddedViscosity`). What they compute is in
    :mod:`neurde.subgrid`.

    Args:
        effective: The effective viscosity of a homogenized medium. None means the case
            has none.
        eddy: The eddy closure. None means the case has none.
        shock: The shock viscosity. None means the case has none.
    """

    effective: EffectiveViscosity[Any] | None
    eddy: BaseEddyClosure | None
    shock: ShockViscosity | None

    def __init__(
        self,
        *,
        effective: EffectiveViscosity[Any] | None,
        eddy: BaseEddyClosure | None,
        shock: ShockViscosity | None,
    ) -> None:
        super().__init__()
        self.effective = effective
        self.eddy = eddy
        self.shock = shock

    @property
    def present(self) -> dict[str, TimeScaleClosure]:
        """The closures the case states, by their name in a refusal and a report."""
        named = (
            ("effective viscosity", self.effective),
            ("eddy closure", self.eddy),
            ("shock viscosity", self.shock),
        )
        return {name: closure for name, closure in named if closure is not None}

    def declare_units(self, ctx: NeurdeContext) -> None:
        """
        Add the closures' variables and quantities to the table of *ctx*.

        Args:
            ctx: The context of the run.
        """
        for closure in self.present.values():
            closure.declare_units(ctx)

    def require_domain(
        self,
        *,
        periodic_axes: frozenset[int],
        obstacles: CaseObstacles,
        decomposed: bool,
    ) -> None:
        """
        Refuse a domain that a closure cannot act on, once the boundaries are built.

        Args:
            periodic_axes: The spatial axes that wrap.
            obstacles: The obstacles of the case.
            decomposed: Whether the domain is decomposed over ranks.
        """
        for closure in (self.eddy, self.shock):
            if closure is not None:
                closure.require_domain(
                    periodic_axes=periodic_axes,
                    obstacles=obstacles,
                    decomposed=decomposed,
                )

    def time_scale(
        self,
        fields: Fields,
        *,
        label: str,
        time_scale: torch.Tensor,
        is_mass: bool,
        shares_viscous_time: bool,
    ) -> torch.Tensor:
        """
        Return the time scale of population *label* before the collision.

        The method starts from *time_scale*, the one the physics states. Each closure takes
        the one before it left, in a fixed order. The order is the medium, then the eddies,
        which are read against the viscosity the medium left, then the shock
        viscosity.

        What each applies, and to which populations:

        - ``effective``: the viscosity of a homogenized medium,
          ``tau = 1/2 + (tau - 1/2) ratio``. The mass population alone.
        - ``eddy``: the viscosity the eddies the grid does not resolve dissipate, added to
          ``tau``. Every population.
        - ``shock``: the viscosity a shock sensor asks for where it fires, ``mu* / p``
          added to ``tau``. The populations that relax at the physics' viscous time
          (*shares_viscous_time*). A population with a time of its own, such as a magnetic
          field's resistivity, is not what a shock sensor reads.

        The scale or rate of the collision is not among them. It does not change the
        viscosity. It sets the rate the collision relaxes by (``2 tau / alpha`` for the
        entropic BGK, a learned rate for the learned relaxation rate), after this, inside
        the collision.

        Args:
            fields: The carrier of the step.
            label: The population.
            time_scale: The time scale the physics states for the population.
            is_mass: Whether the population is the mass population.
            shares_viscous_time: Whether the population relaxes at the physics' viscous
                time.

        Returns:
            The time scale after the closures.
        """
        if is_mass and self.effective is not None:
            # Scales the viscous part of tau by the medium's viscosity ratio.
            time_scale = self.effective(fields, dist_label=label, time_scale=time_scale)
        if self.eddy is not None:
            # Adds the eddy viscosity, read against the viscosity left just above.
            time_scale = self.eddy(fields, dist_label=label, time_scale=time_scale)
        if self.shock is not None and shares_viscous_time:
            # Adds mu* / p where the sensor fires; the viscous time is its own.
            time_scale = self.shock(fields, dist_label=label, time_scale=time_scale)
        return time_scale
