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
from typing import TYPE_CHECKING, ClassVar, override

import torch

from neurde.checkpoints.component import ComponentCheckpoints
from neurde.checkpoints.interface import component_interface
from neurde.checkpoints.site import NO_CHECKPOINTS, CheckpointSite
from neurde.config.collisions.learned_relaxation_rate.learned_relaxation_rate import (
    LearnedRelaxationRateCollision,
)
from neurde.config.common.lattice import LatticeConfig
from neurde.context.precision import PrecisionPolicy
from neurde.fields import Fields
from neurde.fields.variables.spec import VariableSpec, mesoscopic
from neurde.kinetic.populations import Relaxes
from neurde.normalization.front_end import FeatureFrontEnd
from neurde.simulation.flop_formulas import bgk_collision_flops
from neurde.simulation.flops import add_simulation_flops
from neurde.solver.base.learned import LearnedComponent
from neurde.solver.lbm.collisions.common.base_collision import BaseCollision

if TYPE_CHECKING:
    from collections.abc import Mapping

    from neurde.context.context import NeurdeContext
    from neurde.lattice import Lattice
    from neurde.logging import NeurdeProcessLog


class LearnedRelaxationRate[ConfigT: LearnedRelaxationRateCollision](
    LearnedComponent, BaseCollision[ConfigT]
):
    """
    The BGK collision with a learned rate, ``F + learned_rate (Feq - F)``.

    The features go through a front end and the network of the realization, which
    writes ``learned_rate``. The collision cannot train alone: a training batch holds no
    ``time_scale``, which the rate is built from. So it has no fit of its own, and its
    front end passes the features through until a checkpoint brings a fitted one.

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
    front_end: FeatureFrontEnd
    """The frozen centre, scale and ``asinh`` of the features."""

    def __init__(
        self,
        config: ConfigT,
        *,
        context: NeurdeContext,
        logger: NeurdeProcessLog,
        lattices: Mapping[str, Lattice] | None = None,
        lattice_config: LatticeConfig,
        site: CheckpointSite = NO_CHECKPOINTS,
    ) -> None:
        super().__init__(config, context=context, logger=logger, lattices=lattices)
        self.checkpoints = ComponentCheckpoints(
            self,
            site=site,
            model_config=config,
            lattice_config=lattice_config,
            interface=component_interface(
                config, lattice_config, name="collision", exempt=config.INTERFACE_EXEMPT
            ),
        )
        self.precision = PrecisionPolicy(physics=self.numeric.dtype)
        self.front_end = FeatureFrontEnd(
            self.input_feature_channels(), config.front_end, numeric=self.numeric
        )
        self.to(self.numeric.device)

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
            features: The learned input, after the front end.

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
                    fields, features=self.front_end(self.build_features(fields))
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

    @override
    def arm_network(self, policy: PrecisionPolicy) -> None:
        """
        Cast the network to the network dtype of the policy.

        The front end stays in the physics dtype.
        """
        self.to(dtype=policy.network)
        self.front_end.to(dtype=policy.physics)
