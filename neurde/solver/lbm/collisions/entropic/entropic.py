# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Hold EntropicBGK, the BGK collision with an entropy-based stabilizer.

The ``stabilizer`` of the collision computes a scale factor for each cell. The factor
modifies the relaxation time. It enforces the H-theorem and prevents numerical blow-up
at under-resolved resolutions. The file is the entry of the ``entropic`` family folder.
``collisions/plugins.py`` imports it to register the collision as ``entropic_BGK``. The
stabilizers that set the scale live in the sub-folders ``numeric/`` and ``learned/``.
"""

from __future__ import annotations

from math import prod
from typing import TYPE_CHECKING, override

import torch

from neurde.config.common.collision import EntropicBGKCollision
from neurde.fields import Fields
from neurde.simulation.flop_formulas import bgk_collision_flops
from neurde.simulation.flops import add_simulation_flops
from neurde.solver.lbm.collisions.common.base_collision import BaseCollision
from neurde.solver.lbm.collisions.common.collision_registry import register_collision
from neurde.units.relaxation import relaxation_rate

if TYPE_CHECKING:
    pass


@register_collision("entropic_BGK")
class EntropicBGK(BaseCollision[EntropicBGKCollision]):
    """
    The BGK collision with the stabilized rate ``alpha / (2 tau)``.

    The scale ``alpha`` comes from the stabilizer that the solver binds. A cell at
    equilibrium has ``alpha = 2``, and the collision is then plain BGK.

    Args:
        config: The configuration of the collision.
        numeric: The run's device, precision and guards.
        lattices: The velocity sets of the populations, by label. The collision does not
            read them.
    """

    reads_state_equilibrium = True
    """Its stabilizer measures the departure of ``F`` from ``Feq``."""
    reads = frozenset({"stability_scale"})
    """
    The variables that the collision reads. It reads the scale that it relaxes with.

    A stabilizer declares and writes the scale. A run with no model that declares it
    is refused at build. The stabilizer type ``none`` writes no scale.
    """

    @override
    def time_scale(self, fields: Fields) -> torch.Tensor:
        """
        Return the stabilized time scale ``2 tau / alpha`` of each cell.

        It equals ``tau`` where ``alpha = 2``. Here ``tau`` is the time before the
        stabilizer, ``fields.mesoscopic["time_scale"]``, with the closures and the floor.
        The ``alpha`` is the ``stability_scale`` of the stabilizer.

        Args:
            fields: The run's fields, after the stabilizer wrote ``stability_scale``.

        Returns:
            The time scale of each cell, in lattice time.
        """
        return (2 * fields.mesoscopic["time_scale"]) / fields.mesoscopic[
            "stability_scale"
        ]

    def forward(
        self,
        fields: Fields,
        *,
        dist_label: str,
        state_equilibrium: torch.Tensor | None = None,
        stabilized: bool = True,
    ) -> None:
        """
        Collide the population ``dist_label`` with the entropic BGK operator.

        The stabilizer sets the scale when *stabilized* is true. Otherwise the population
        reuses the ``stability_scale`` already on ``fields.mesoscopic``. The collision of
        ``G`` in the compressible physics reuses the scale that ``F`` computed before it. When
        there is a *state_equilibrium*, the stabilizer measures the scale against it. Then
        the half step of a force is not read as nonequilibrium. The population relaxes
        toward ``Feq`` at the stabilized rate. That delivers the shift at the rate that the
        source assumes.

        Args:
            fields: The run's fields. The method writes ``{dist_label}_collided`` to
                ``fields.dists``.
            dist_label: The label of the population to collide.
            state_equilibrium: The equilibrium of the moments of the populations, or
                ``None``. See :meth:`BaseCollision.forward`.
            stabilized: Whether the stabilizer sets the scale for this population.
        """
        F = fields.dists[dist_label]
        Feq = fields.dists[dist_label + "eq"]

        if self.stabilizer is not None and stabilized:
            # Sets ``stability_scale`` (alpha) from the departure of F from Feq: this is
            # where the stabilizer acts, after the closures have settled tau.
            self.stabilizer(fields, state_equilibrium=state_equilibrium)
        # Relaxes by the stabilized time 2 tau / alpha, not by tau.
        F = F + relaxation_rate(self.time_scale(fields)) * (Feq - F)

        add_simulation_flops(
            self,
            f"collision/{dist_label}/entropic_bgk",
            bgk_collision_flops(
                n_spatial_points=F.shape[0] * prod(F.shape[2:]),
                lattice_q=F.shape[1],
            ),
        )
        fields.dists[f"{dist_label}_collided"] = F
