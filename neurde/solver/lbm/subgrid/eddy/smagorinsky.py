# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The Smagorinsky closure: an eddy viscosity folded into the relaxation time.

The file holds ``Smagorinsky``. Its eddy viscosity is ``nu_t = (C_s dx)^2 |S|`` with
``|S| = sqrt(2 S : S)``. It registers as ``smagorinsky``.

The closure reads the strain from the non-equilibrium stress of the populations and not
from a velocity gradient. It therefore does not share ``VelocityGradientClosure`` and
has its own file.

For a single isothermal population, ``tau_eff = tau + tau_sgs`` closes the filtered BGK
equation consistently. The subgrid time is ``tau_sgs = nu_t / theta`` (Malaspinas and
Sagaut 2012, Sec. 5.2). Here ``tau`` is the lattice relaxation time (``1/2 + nu / theta``) and
``theta`` is the lattice's reference temperature. The strain is read from the stress the
populations hold off equilibrium, ``a = sum_i (f_i - feq_i) H2_i``. The Chapman-Enskog
expansion gives it as ``a = -2 rho theta tau_eff S``. Since ``tau_eff`` depends on ``|S|``,
``S`` is the root of

    2 sqrt(2) rho k s^2 + 2 rho theta tau s - |a| = 0,   s = |S|_F,  k = C_s^2.

The method takes the root in the form with no cancellation. When ``k -> 0``, it is
``|a| / (2 rho theta tau)``, the Chapman-Enskog value.
"""

from __future__ import annotations

import math
from math import prod
from typing import TYPE_CHECKING

import torch

from neurde.config.components.subgrid import EddyConfig
from neurde.fields import Fields
from neurde.fields.variables.spec import VariableSpec, mesoscopic
from neurde.simulation.flops import add_simulation_flops
from neurde.solver.lbm.subgrid.eddy.base_eddy_closure import BaseEddyClosure
from neurde.solver.lbm.subgrid.eddy.registry import register_eddy_closure
from neurde.utils.matrix_field import frobenius_norm

if TYPE_CHECKING:
    from neurde.context.numeric import Numeric
    from neurde.lattice import Lattice


def _hermite_second_order(lattice: Lattice) -> torch.Tensor:
    """
    Build the second Hermite polynomial that projects a departure on the stress.

    The result is ``(Q, D, D)`` in float64: ``c c - theta I`` over the abscissae of the
    lattice, before its shift.

    Returns:
        The polynomial, ``(Q, D, D)``.
    """
    nodes = torch.tensor(lattice.spec.nodes, dtype=torch.float64)
    return nodes[:, :, None] * nodes[:, None, :] - lattice.reference_temperature * (
        torch.eye(lattice.D, dtype=torch.float64)
    )


def _stress_norm(departure: torch.Tensor, hermite_2: torch.Tensor) -> torch.Tensor:
    """
    Compute the Frobenius norm of ``a = sum_i (f_i - feq_i) H2_i``.

    Chapman-Enskog gives ``a`` as ``-2 rho theta tau S``. A mass off equilibrium leaves no
    trace in it.

    Returns:
        The norm, ``(B, 1, *spatial)``.
    """
    return frobenius_norm(torch.einsum("zq...,qab->zab...", departure, hermite_2))


@register_eddy_closure("smagorinsky")
class Smagorinsky(BaseEddyClosure):
    """
    The Smagorinsky eddy closure, with the strain read from the non-equilibrium stress.

    Args:
        config: The closure type and its settings. ``static_constant`` is ``C_s``.
        numeric: The device and the precision of the run.
        lattice: The lattice of the solver.
    """

    hermite_2: torch.Tensor
    """``(Q, D, D)``: ``c c - theta I`` over the abscissae of the lattice."""

    def __init__(self, config: EddyConfig, numeric: Numeric, lattice: Lattice) -> None:
        super().__init__(config, numeric, lattice)
        self.register_buffer(
            "hermite_2", self.numeric.tensor(_hermite_second_order(lattice))
        )
        self.theta = lattice.reference_temperature
        self.constant_squared = config.static_constant**2

    @classmethod
    def variables(cls) -> tuple[VariableSpec, ...]:
        """
        List what the closure writes on the carrier.

        Returns:
            The subgrid time scale, recorded.
        """
        return (mesoscopic("subgrid_time_scale", owner=cls.__name__, record=True),)

    def forward(
        self, fields: Fields, *, dist_label: str, time_scale: torch.Tensor
    ) -> torch.Tensor:
        """
        Add the subgrid time scale to *time_scale*, with the strain from the stress.

        The method records the subgrid time scale and the floating-point operations of the
        closure.

        Args:
            fields: The carrier of the step.
            dist_label: The population whose stress the closure reads.
            time_scale: The time scale before this closure.

        Returns:
            The time scale plus the subgrid time scale.
        """
        dists = fields.dists
        F = dists[dist_label]
        departure = F - dists[dist_label + "eq"]
        density = self.numeric.clamp_floor(F.sum(dim=1, keepdim=True))
        norm = _stress_norm(departure, self.hermite_2)
        tau = torch.broadcast_to(time_scale, norm.shape)

        base = self.theta * tau
        strain = norm / (
            density
            * (
                base
                + (
                    base**2 + 2 * math.sqrt(2) * self.constant_squared * norm / density
                ).sqrt()
            )
        )
        subgrid = math.sqrt(2) * self.constant_squared * strain / self.theta
        fields.mesoscopic["subgrid_time_scale"] = subgrid

        n_cells = F.shape[0] * prod(F.shape[2:])
        Q, D = F.shape[1], self.hermite_2.shape[1]
        add_simulation_flops(self, "eddy/smagorinsky", n_cells * (2 * Q * D * D + 24))
        return tau + subgrid
