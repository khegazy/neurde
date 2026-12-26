# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Hold LearnedRelaxationRate, the base of the collisions whose rate a network predicts.

The collision relaxes as BGK does, ``F + rate (Feq - F)``, with a rate that the
realization predicts per cell in place of BGK's ``1 / tau``. Its structure mirrors the
entropic collision: the base holds ``forward`` and a realization writes
:meth:`LearnedRelaxationRate.predict_rate`. The base is not registered; each realization
registers under ``("learned_relaxation_rate", <method>)``.
"""

from __future__ import annotations

from math import prod
from typing import ClassVar, override

import torch

from neurde.config.collisions.learned_relaxation_rate.learned_relaxation_rate import (
    LearnedRelaxationRateCollision,
)
from neurde.fields import Fields
from neurde.fields.variables.spec import VariableSpec, mesoscopic
from neurde.kinetic.populations import Relaxes
from neurde.simulation.flop_formulas import bgk_collision_flops
from neurde.simulation.flops import add_simulation_flops
from neurde.solver.lbm.collisions.common.base_collision import BaseCollision
from neurde.solver.lbm.collisions.common.learned_collision import (
    LearnedCollision,
)


class LearnedRelaxationRate[ConfigT: LearnedRelaxationRateCollision](
    LearnedCollision[ConfigT], BaseCollision[ConfigT]
):
    """
    The BGK collision with a learned rate, ``F + learned_rate (Feq - F)``.

    The features go through the feature normalization and the network of the realization,
    which writes ``learned_rate``. The collision cannot train alone: a training batch
    holds no ``time_scale``, which the rate is built from. So no pre-pass fits its feature
    normalization, and its config takes a scheme that needs no fit by default.

    Args:
        config: The configuration of the collision.
        context: The run's context.
        logger: The process log of the run.
        lattices: The velocity sets of the populations, by label.
        lattice_config: The configuration of the lattice, which the checkpoints record.
        site: Where the collision keeps its checkpoints. The default keeps none.
    """

    relaxes: Relaxes = "mass"
    """
    The collision relaxes the mass population alone.

    A physics with another population is refused when the solver builds the collision.
    """

    accepts_filter: ClassVar[bool] = True
    """
    The type accepts a filter: a cell outside the acting cells would take the physical
    rate ``1 / time_scale``. No realization acts cell by cell yet, so each refuses one.
    """

    @classmethod
    @override
    def variables(cls, D: int) -> tuple[VariableSpec, ...]:
        """
        Return the learned rate, which every realization writes.

        Args:
            D: The number of spatial dimensions.

        Returns:
            The spec of ``learned_rate``.
        """
        del D
        return (
            mesoscopic(
                "learned_rate", owner=LearnedRelaxationRate.__name__, record=True
            ),
        )

    @override
    def collision_time_scale(self, fields: Fields) -> torch.Tensor:
        """
        Return the time scale ``1 / learned_rate`` that the collision applied.

        Args:
            fields: The run's fields, after the rate was written.

        Returns:
            The time scale of each cell, in lattice time.
        """
        return 1.0 / fields.mesoscopic["learned_rate"]

    def predict_rate(self, fields: Fields, *, features: torch.Tensor) -> None:
        """
        Write ``learned_rate`` on *fields* from *features*.

        Args:
            fields: The run's fields.
            features: The learned input, normalized.

        Raises:
            NotImplementedError: Always. A realization overrides the method.
        """
        raise NotImplementedError

    @override
    def forward(
        self,
        fields: Fields,
        *,
        dist_label: str | None = None,
        state_equilibrium: torch.Tensor | None = None,
        is_normalized: bool = False,
    ) -> None:
        """
        Predict the rate and relax the population ``dist_label`` with it.

        Args:
            fields: The run's fields. The method writes ``learned_rate`` to
                ``fields.mesoscopic`` and ``{dist_label}_collided`` to ``fields.dists``.
            dist_label: The label of the population to collide, or ``None`` to predict
                the rate only.
            state_equilibrium: Ignored. The collision relaxes ``Feq - F`` at its rate,
                as BGK does, and needs no more than ``Feq``.
            is_normalized: Whether *fields* is already in the solver's units, as in a
                run, whose step normalized the carrier. ``False`` normalizes it on entry
                and denormalizes it on exit (:meth:`BaseCollision.normalized`).
        """
        del state_equilibrium
        with self.normalized(fields, is_normalized=is_normalized):
            with self.measuring(fields):
                self.predict_rate(
                    fields,
                    features=self.feature_normalize(
                        self.build_features(fields), cells=self.acting_cells(fields)
                    ),
                )
            if dist_label is None:
                return
            F = fields.dists[dist_label]
            Feq = fields.dists[dist_label + "eq"]
            F = F + fields.mesoscopic["learned_rate"] * (Feq - F)
            add_simulation_flops(
                self,
                f"collision/{dist_label}/learned_relaxation_rate",
                bgk_collision_flops(
                    n_spatial_points=F.shape[0] * prod(F.shape[2:]),
                    lattice_q=F.shape[1],
                ),
            )
            fields.dists[f"{dist_label}_collided"] = F
