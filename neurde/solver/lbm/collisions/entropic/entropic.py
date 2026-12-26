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
from typing import TYPE_CHECKING, ClassVar, override

import torch

from neurde.config.collisions.entropic.entropic import (
    EntropicBGKCollision,
    LearnedEntropicBGKCollision,
)
from neurde.fields import Fields
from neurde.fields.variables.spec import VariableSpec, mesoscopic
from neurde.simulation.flop_formulas import bgk_collision_flops
from neurde.simulation.flops import add_simulation_flops
from neurde.solver.lbm.collisions.common.base_collision import BaseCollision
from neurde.solver.lbm.collisions.common.learned_collision import (
    LearnedCollision,
)

if TYPE_CHECKING:
    from neurde.data.sample import PhysicsBuckets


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

    accepts_filter: ClassVar[bool] = True
    """
    The entropic collision accepts a filter: a cell outside the acting cells takes
    ``alpha = 2`` (BGK) without being measured. A realization that reads the neighbours of
    a cell refuses one.
    """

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

    def relax(self, fields: Fields, dist_label: str) -> torch.Tensor:
        """
        Relax the population *dist_label* toward its equilibrium by the entropic time.

        The one relax line of the type: :meth:`forward` collides with it, and a method's
        :meth:`repair_output` reuses it, so a repaired cell gets the same arithmetic.

        Args:
            fields: The run's fields, after the scale was written.
            dist_label: The label of the population to relax.

        Returns:
            ``F + (Feq - F) / (2 tau / alpha)``, shape of ``F``.
        """
        F = fields.dists[dist_label]
        Feq = fields.dists[dist_label + "eq"]
        # Relaxes by the entropic time 2 tau / alpha, not by tau.
        return F + (Feq - F) / self.collision_time_scale(fields)

    def entropic_scale(self, fields: Fields) -> None:
        """
        Write ``alpha`` of every cell into ``fields.mesoscopic["entropic_scale"]``.

        The method runs inside :meth:`measuring`. It may read the leaves of the last step
        as its warm start. Every realization, numeric or learned, overrides it: a learned
        one normalizes its features and runs its network here. A realization that accepts a filter
        computes the acting cells only (:meth:`acting_cells`, :meth:`gather_acting`) and
        gives the others ``alpha = 2`` (:meth:`scatter_acting`).

        Args:
            fields: The run's fields.

        Raises:
            NotImplementedError: Always. A realization overrides the method.
        """
        raise NotImplementedError

    def repair_output(
        self, fields: Fields, *, dist_label: str | None, kept: torch.Tensor | None
    ) -> None:
        """
        Repair the output of the measuring call, after the relax, in the solver's units.

        :meth:`forward` calls it last, on the call that measures the scale, before it
        denormalizes. A method that cannot compute some cells (:meth:`method_filter`)
        overrides it to give those cells what it gives them today. Here it does nothing.

        Args:
            fields: The carrier, after the relax.
            dist_label: The population that was collided, or ``None`` when the call only
                measured the scale.
            kept: The cells the method could compute, from :meth:`method_filter` under
                the measuring equilibrium, or ``None`` for every cell.
        """
        del fields, dist_label, kept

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
        time. On the call that measures, :meth:`repair_output` runs last, after the
        relax.

        Args:
            fields: The run's fields. The method writes ``{dist_label}_collided`` to
                ``fields.dists``.
            dist_label: The label of the population to collide, or ``None`` to measure
                the scale only.
            state_equilibrium: The equilibrium of the moments of the populations, or
                ``None``. See :meth:`BaseCollision.forward`.
            is_normalized: Whether *fields* is already in the solver's units, as in a
                run, whose step normalized the carrier. ``False`` normalizes it on entry
                and denormalizes it on exit (:meth:`BaseCollision.normalized`).
        """
        with self.normalized(fields, is_normalized=is_normalized):
            measures = dist_label in (None, self.mass_label)
            kept = None
            if measures:
                # Sets ``entropic_scale`` (alpha) from the departure of F from Feq, after
                # the closures have settled tau. The cells the method can compute are
                # read under the same equilibrium.
                with self.measuring(fields, state_equilibrium):
                    self.entropic_scale(fields)
                    kept = self.method_filter(fields)
            if dist_label is not None:
                F = self.relax(fields, dist_label)

                add_simulation_flops(
                    self,
                    f"collision/{dist_label}/entropic_bgk",
                    bgk_collision_flops(
                        n_spatial_points=F.shape[0] * prod(F.shape[2:]),
                        lattice_q=F.shape[1],
                    ),
                )
                fields.dists[f"{dist_label}_collided"] = F
            if measures:
                self.repair_output(fields, dist_label=dist_label, kept=kept)


class LearnedEntropicBGK[ConfigT: LearnedEntropicBGKCollision](
    LearnedCollision[ConfigT], EntropicBGK[ConfigT]
):
    """
    The entropic collision whose scale a network predicts from the learned features.

    The network belongs to the realization, which runs it in :meth:`entropic_scale`, on
    the acting cells when it accepts a filter (:meth:`acting_cells`). It writes the
    departure of ``alpha`` from ``alpha_init``, normalized
    (:meth:`~neurde.normalization.normalize.Normalize.feature_denormalize`).

    Args:
        config: The configuration of the learned collision.
        context: The run's context.
        logger: The process log of the run.
        lattices: The velocity sets of the populations, by label.
        lattice_config: The configuration of the lattice, which the checkpoints record.
        site: Where the collision keeps its checkpoints. The default keeps none.
    """

    output_channels: ClassVar[int | None] = 1

    def output_target(self, target: PhysicsBuckets) -> torch.Tensor | None:
        """
        Return the recorded quantity that the output of the network stands for.

        Args:
            target: The target of a train batch.

        Returns:
            The departure of the teacher's ``entropic_scale`` from its initial value, or
            ``None`` when the batch holds no scale.
        """
        teacher = target.mesoscopic.get("entropic_scale")
        if teacher is None:
            return None
        return teacher.to(dtype=self.numeric.dtype) - self.config.scale_bounds[1]
