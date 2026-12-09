# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Eddy-viscosity closures of the lattice that read the resolved velocity gradient.

The file holds ``VelocityGradientClosure``, the base of this kind, and
``GradientEddyViscosity``, one class registered under the name of each gradient operator:
WALE, Vreman, sigma and the operators that a plugin registers.

The math is in :mod:`neurde.subgrid.eddy`, shared with the finite-volume step. This file is
the lattice side. The dynamic closure imports ``VelocityGradientClosure`` from here.
Smagorinsky reads the strain from the non-equilibrium stress and not from a velocity
gradient, so it has its own file.

The velocity is the populations', the cell spacing is 1, and ``tau_sgs = nu_t / theta`` is
folded into the relaxation time. Any eddy viscosity of the filtered stress takes this form
for one isothermal population [@Malaspinas2012, Sec. 5.2]. The gradient is the
periodic central difference, so a closure of this kind takes a periodic domain,
undecomposed and without obstacles. ``nu_t`` does not depend on ``tau_eff``. There is no
quadratic to solve, unlike the strain that Smagorinsky reads from the non-equilibrium
stress.
"""

from __future__ import annotations

from math import prod
from typing import TYPE_CHECKING, ClassVar, override

import torch

from neurde.config.components.subgrid import require_periodic_stencil
from neurde.fields import Fields
from neurde.fields.variables.spec import VariableSpec, mesoscopic
from neurde.simulation.flops import add_simulation_flops
from neurde.solver.lbm.subgrid.eddy.base_eddy_closure import BaseEddyClosure
from neurde.solver.lbm.subgrid.eddy.registry import register_eddy_closure
from neurde.subgrid.eddy import (
    GRADIENT_OPERATORS,
    eddy_viscosity_of,
    require_dimension,
)

if TYPE_CHECKING:
    from neurde.config.components.subgrid import EddyConfig
    from neurde.context.numeric import Numeric
    from neurde.lattice import Lattice
    from neurde.obstacles.case_obstacles import CaseObstacles


class VelocityGradientClosure(BaseEddyClosure):
    """
    A closure that reads the populations' velocity by the periodic central difference.

    The closure holds the stencil, the domain it takes, and the time scale it records. A
    closure of this kind is the viscosity it computes from the velocity
    (:meth:`eddy_viscosity`) and what that costs (:attr:`viscosity_flops`). The rest of the
    step is here.

    Args:
        config: The closure type and its settings.
        numeric: The device and the precision of the run.
        lattice: The lattice of the solver. The closure takes its velocities, reference
            temperature and dimension.
    """

    links: torch.Tensor
    """``(Q, D)``: the velocities of the lattice, shift included."""
    spacing: tuple[float, ...]
    """The cell spacing along each axis: 1, the lattice's own unit."""
    viscosity_flops: ClassVar[int]
    """Floating-point operations of :meth:`eddy_viscosity` per cell, per ``D**2`` (the
    number of velocity gradients), on top of the gradient itself."""

    def __init__(self, config: EddyConfig, numeric: Numeric, lattice: Lattice) -> None:
        super().__init__(config, numeric, lattice)
        self.name = config.type
        self.register_buffer("links", lattice.velocities.to(self.numeric.dtype))
        self.theta = lattice.reference_temperature
        self.dimension = lattice.D
        self.spacing = (1.0,) * lattice.D

    @classmethod
    def variables(cls) -> tuple[VariableSpec, ...]:
        """
        List what the closure writes on the carrier.

        Returns:
            The subgrid time scale, recorded.
        """
        return (mesoscopic("subgrid_time_scale", owner=cls.__name__, record=True),)

    def require_domain(
        self,
        *,
        periodic_axes: frozenset[int],
        obstacles: CaseObstacles,
        decomposed: bool,
    ) -> None:
        """
        Refuse a domain that is not periodic, or that has link walls or is decomposed.

        Args:
            periodic_axes: The spatial axes that wrap.
            obstacles: The obstacles of the case. Link walls are solid cells in the
                stencil. A continuum-IBM obstacle is not.
            decomposed: Whether the domain is decomposed over ranks.
        """
        # Link walls are solid cells in the stencil; a continuum-IBM obstacle is not.
        require_periodic_stencil(
            f"eddy: {self.name}",
            periodic=len(periodic_axes) == self.dimension,
            obstructed=bool(obstacles.link_walls),
            decomposed=decomposed,
        )

    def velocity(self, F: torch.Tensor) -> torch.Tensor:
        """
        Compute the velocity of the populations *F*.

        Args:
            F: The populations, ``(B, Q, *spatial)``.

        Returns:
            The velocity, ``(B, D, *spatial)``.
        """
        density = self.numeric.clamp_floor(F.sum(dim=1, keepdim=True))
        return torch.einsum("bq...,qd->bd...", F, self.links) / density

    def eddy_viscosity(self, velocity: torch.Tensor, fields: Fields) -> torch.Tensor:
        """
        Compute the eddy viscosity ``nu_t`` of *velocity*.

        Args:
            velocity: The velocity, ``(B, D, *spatial)``.
            fields: The carrier, for a closure that records more than the time scale.

        Returns:
            The eddy viscosity, ``(B, 1, *spatial)``, in cells squared per step.

        Raises:
            NotImplementedError: Always. A subclass must override the method.
        """
        raise NotImplementedError

    def forward(
        self, fields: Fields, *, dist_label: str, time_scale: torch.Tensor
    ) -> torch.Tensor:
        """
        Add the subgrid time scale ``nu_t / theta`` to *time_scale*.

        The method records the subgrid time scale and the floating-point operations of the
        closure.

        Args:
            fields: The carrier of the step.
            dist_label: The population whose velocity the closure reads.
            time_scale: The time scale before this closure.

        Returns:
            The time scale plus the subgrid time scale.
        """
        F = fields.dists[dist_label]
        subgrid = self.eddy_viscosity(self.velocity(F), fields) / self.theta
        fields.mesoscopic["subgrid_time_scale"] = subgrid

        n_cells = F.shape[0] * prod(F.shape[2:])
        Q, D = F.shape[1], self.dimension
        add_simulation_flops(
            self,
            f"eddy/{self.name}",
            n_cells * (2 * Q * D + self.viscosity_flops * D * D),
        )
        return torch.broadcast_to(time_scale, subgrid.shape) + subgrid


class GradientEddyViscosity(VelocityGradientClosure):
    """
    The eddy viscosity ``nu_t = (C dx)^2 D(g)`` of the closure the config names.

    ``D`` is the frequency of the closure in :data:`~neurde.subgrid.eddy.GRADIENT_OPERATORS`.
    One class serves WALE, Vreman, sigma and the operators of plugins, registered under
    each name.

    Args:
        config: The closure type and its settings.
        numeric: The device and the precision of the run.
        lattice: The lattice of the solver.
    """

    viscosity_flops = 30

    def __init__(self, config: EddyConfig, numeric: Numeric, lattice: Lattice) -> None:
        super().__init__(config, numeric, lattice)
        require_dimension(self.name, lattice.D)

    @override
    def eddy_viscosity(self, velocity: torch.Tensor, fields: Fields) -> torch.Tensor:
        del fields
        return eddy_viscosity_of(self.config, velocity, self.spacing, self.numeric)


def adopt_gradient_operators() -> None:
    """
    Register the gradient closure under the name of each registered gradient operator.

    The operators of Neurde register when :mod:`neurde.subgrid.eddy` loads, and those of a
    plugin when the plugin loads. So the factory calls this function once the plugins are
    in, and a closure of a plugin that defines only the frequency is a closure of the
    lattice too.
    """
    for operator_name in GRADIENT_OPERATORS:
        register_eddy_closure(operator_name)(GradientEddyViscosity)


adopt_gradient_operators()
