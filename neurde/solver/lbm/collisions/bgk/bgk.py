# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Hold the BGK collision, which relaxes each population toward its equilibrium.

The rate is ``omega = 1 / tau``, so ``F += omega (Feq - F)``
(:func:`~neurde.units.relaxation.relaxation_rate`). The file is the one file of the
``bgk`` family folder. ``collisions/plugins.py`` imports it to register the collision
as ``BGK``, and the solver and the forcing compatibility code import the class.
"""

from __future__ import annotations

from math import prod
from typing import TYPE_CHECKING

import torch

from neurde.config.collisions.bgk.bgk import BGKCollision
from neurde.fields import Fields
from neurde.simulation.flop_formulas import bgk_collision_flops
from neurde.simulation.flops import add_simulation_flops
from neurde.solver.lbm.collisions.common.base_collision import BaseCollision
from neurde.solver.lbm.collisions.common.collision_registry import register_collision
from neurde.units.relaxation import relaxation_rate

if TYPE_CHECKING:
    pass


@register_collision("BGK")
class BGK(BaseCollision[BGKCollision]):
    """
    The collision that relaxes each population toward ``Feq`` at the rate ``1 / tau``.

    The collision has no stabilizer. It reads ``fields.mesoscopic["time_scale"]``
    without change.
    """

    def forward(
        self,
        fields: Fields,
        *,
        dist_label: str,
        state_equilibrium: torch.Tensor | None = None,
        stabilized: bool = True,
    ) -> None:
        """
        Relax the population ``dist_label`` toward its equilibrium.

        The collision reads ``fields.dists[dist_label]`` and ``fields.dists[dist_label
        + "eq"]``. It writes the result to ``fields.dists[f"{dist_label}_collided"]``.

        Args:
            fields: The run's fields. Each entry of ``fields.dists`` has shape
                ``(batch, Q, *grid)``.
            dist_label: The label of the population to collide.
            state_equilibrium: Ignored. BGK needs no more than ``Feq``.
            stabilized: Ignored. BGK has no stabilizer.
        """
        del state_equilibrium, stabilized
        dists = fields.dists
        F = dists[dist_label]
        Feq = dists[dist_label + "eq"]

        F = F + relaxation_rate(fields.mesoscopic["time_scale"]) * (Feq - F)
        add_simulation_flops(
            self,
            f"collision/{dist_label}/bgk",
            bgk_collision_flops(
                n_spatial_points=F.shape[0] * prod(F.shape[2:]),
                lattice_q=F.shape[1],
            ),
        )
        fields.dists[f"{dist_label}_collided"] = F
