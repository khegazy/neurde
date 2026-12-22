# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Hold EntropicBGK and LearnedEntropicBGK, the bases of the entropic BGK collision.

The collision relaxes with the time ``2 tau / alpha``. Its scale ``alpha`` is computed
per cell from the departure of ``F`` from ``Feq``. It enforces the H-theorem and prevents
numerical blow-up at under-resolved resolutions. The file is the entry of the
``entropic`` family folder. Neither class is registered: a block of ``type: entropic``
names its method, and each realization registers under ``("entropic", <method>)``. The
numeric realizations live in ``numeric/`` and the learned ones, which subclass
:class:`LearnedEntropicBGK`, in ``learned/``.
"""

from __future__ import annotations

from math import prod
from typing import override

import torch

from neurde.config.collisions.entropic.entropic import (
    EntropicBGKCollision,
    LearnedEntropicBGKCollision,
)
from neurde.fields import Fields
from neurde.fields.variables.spec import VariableSpec, mesoscopic
from neurde.simulation.flop_formulas import bgk_collision_flops
from neurde.simulation.flops import add_simulation_flops
from neurde.solver.base.input_spec import shape_reference_tensor
from neurde.solver.lbm.collisions.common.base_collision import BaseCollision
from neurde.solver.lbm.collisions.common.learned_scale import LearnedScale


class EntropicBGK[ConfigT: EntropicBGKCollision](BaseCollision[ConfigT]):
    """
    The BGK collision with the entropic rate ``alpha / (2 tau)``.

    A realization writes :meth:`entropic_scale`, which sets ``alpha`` of every cell. A
    cell at equilibrium has ``alpha = 2``, and the collision is then plain BGK.

    Args:
        config: The configuration of the collision.
        context: The run's context.
        logger: The process log of the run.
        lattices: The velocity sets of the populations, by label. The scale is measured
            on that of the mass population.
    """

    reads_state_equilibrium = True
    """The collision measures the departure of ``F`` from ``Feq``."""

    @classmethod
    @override
    def variables(cls, D: int) -> tuple[VariableSpec, ...]:
        """
        Return the scale that every entropic realization writes.

        A realization that reports more than the scale adds its names to these. A
        residual and an iteration count are two examples.

        Args:
            D: The number of spatial dimensions. The scale is one value per cell for
                every ``D``.

        Returns:
            The specs of the variables, which hold ``entropic_scale`` only.
        """
        del D  # the scale is one value per cell in every spatial dimension
        # One name, one quantity: the scale this step produced is also the warm start
        # the next step reads. The owner is the family's, so that every realization
        # declares the same variable.
        return (mesoscopic("entropic_scale", owner=EntropicBGK.__name__, record=True),)

    @override
    def collision_time_scale(self, fields: Fields) -> torch.Tensor:
        """
        Return the entropic time scale ``2 tau / alpha`` of each cell.

        It equals ``tau`` where ``alpha = 2``. Here ``tau`` is
        ``fields.mesoscopic["time_scale"]``, with the closures and the floor. The
        ``alpha`` is the ``entropic_scale`` that :meth:`entropic_scale` wrote.

        Args:
            fields: The run's fields, after the scale was written.

        Returns:
            The time scale of each cell, in lattice time.
        """
        return (2 * fields.mesoscopic["time_scale"]) / fields.mesoscopic[
            "entropic_scale"
        ]

    def entropic_scale(self, fields: Fields) -> None:
        """
        Write ``alpha`` of every cell into ``fields.mesoscopic["entropic_scale"]``.

        The method runs inside :meth:`measuring`. It may read the leaves of the last step
        as its warm start.

        Args:
            fields: The run's fields.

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
    ) -> None:
        """
        Collide the population ``dist_label`` with the entropic BGK operator.

        The collision measures the scale when *dist_label* is the mass population of the
        physics. Any other population reuses the ``entropic_scale`` already on
        ``fields.mesoscopic``, so the physics relaxes the mass population first. The
        collision of ``G`` in the compressible physics reuses the scale that ``F``
        computed before it. When there is a *state_equilibrium*, the scale is measured
        against it. Then the half step of a force is not read as nonequilibrium. The
        population relaxes toward ``Feq`` at the entropic rate. That delivers the shift
        at the rate that the source assumes.

        Called with no population, as a collision that trains alone is, the method
        measures the scale and relaxes nothing: a training batch holds no relaxation
        time.

        Args:
            fields: The run's fields. The method writes ``{dist_label}_collided`` to
                ``fields.dists``.
            dist_label: The label of the population to collide, or ``None`` to measure
                the scale only.
            state_equilibrium: The equilibrium of the moments of the populations, or
                ``None``. See :meth:`BaseCollision.forward`.
        """
        if dist_label in (None, self.mass_label):
            # Sets ``entropic_scale`` (alpha) from the departure of F from Feq, after
            # the closures have settled tau.
            with self.measuring(fields, state_equilibrium):
                self.entropic_scale(fields)
        if dist_label is None:
            return
        F = fields.dists[dist_label]
        Feq = fields.dists[dist_label + "eq"]
        # Relaxes by the entropic time 2 tau / alpha, not by tau.
        F = F + (Feq - F) / self.collision_time_scale(fields)

        add_simulation_flops(
            self,
            f"collision/{dist_label}/entropic_bgk",
            bgk_collision_flops(
                n_spatial_points=F.shape[0] * prod(F.shape[2:]),
                lattice_q=F.shape[1],
            ),
        )
        fields.dists[f"{dist_label}_collided"] = F


class LearnedEntropicBGK[ConfigT: LearnedEntropicBGKCollision](
    LearnedScale[ConfigT], EntropicBGK[ConfigT]
):
    """
    The entropic collision whose scale a network predicts from the learned features.

    The front end, the chart and their fit are those of every learned scale
    (:class:`~neurde.solver.lbm.collisions.common.learned_scale.LearnedScale`). The
    network belongs to the realization, which writes it in :meth:`predict_scale`, on the
    cells that :meth:`filter` selects.

    Args:
        config: The configuration of the learned collision.
        context: The run's context.
        logger: The process log of the run.
        lattices: The velocity sets of the populations, by label.
        lattice_config: The configuration of the lattice, which the checkpoints record.
        site: Where the collision keeps its checkpoints. The default keeps none.
    """

    @override
    def entropic_scale(self, fields: Fields) -> None:
        features = self.front_end(self.build_features(fields))
        self.predict_scale(fields, features=features, mask=self.filter(fields))

    def filter(self, fields: Fields) -> torch.Tensor:
        """
        Return the mask of the cells where the network acts.

        The mask is true in every cell. A realization with a filter in its config
        overrides the method.

        Args:
            fields: The run's fields.

        Returns:
            A boolean tensor of shape ``(batch, 1, *grid)``. It is true where the network
            predicts the scale.
        """
        # An input population may be one a calculator derives (a feature of ``F``,
        # not a name on the carrier): the grid is that of the first one stored.
        stored = [d for d in self.input_spec.input_dists if d in fields.dists]
        # A collision that reads no population acts on the grid of the populations
        # there are.
        stored = stored or list(fields.dists)
        if stored:
            shape = list(fields.dists[stored[0]].shape)
        else:
            ref = shape_reference_tensor(
                fields.observables,
                input_observables=self.input_spec.input_observables,
                input_dists=self.input_spec.input_dists,
                dists=fields.dists,
            )
            shape = list(ref.shape)
        shape[1] = 1
        return torch.ones(shape, device=self.numeric.device, dtype=torch.bool)

    def predict_scale(
        self,
        fields: Fields,
        *,
        features: torch.Tensor,
        mask: torch.Tensor,
    ) -> None:
        """
        Write the entropic scale on *fields* from *features*, where *mask* holds.

        Args:
            fields: The run's fields.
            features: The learned input, after the front end.
            mask: The cells where the network acts, from :meth:`filter`.

        Raises:
            NotImplementedError: Always. A realization overrides the method.
        """
        raise NotImplementedError
