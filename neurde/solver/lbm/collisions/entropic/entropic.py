# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Hold EntropicBGK, the base of the entropic BGK collision.

The collision relaxes with the time ``2 tau / alpha``. Its scale ``alpha`` is computed
per cell from the departure of ``F`` from ``Feq``. It enforces the H-theorem and prevents
numerical blow-up at under-resolved resolutions. The file is the entry of the
``entropic`` family folder. The class is not registered: a block of ``type: entropic``
names its method, and each realization registers under ``("entropic", <method>)``. The
numeric realizations live in ``numeric/``. The learned ones live in ``learned/``; each
extends :class:`~neurde.solver.lbm.collisions.common.learned_collision.LearnedCollision`
and :class:`EntropicBGK`.
"""

from __future__ import annotations

from math import prod
from typing import ClassVar, override

import torch

from neurde.config.collisions.entropic.entropic import EntropicBGKCollision
from neurde.fields import Fields
from neurde.fields.variables.spec import VariableSpec, mesoscopic
from neurde.simulation.flop_formulas import bgk_collision_flops
from neurde.simulation.flops import add_simulation_flops
from neurde.solver.lbm.collisions.common.base_collision import BaseCollision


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

    sets_scale: ClassVar[bool] = True
    """The collision sets ``alpha``, and measures it alone when it has no population."""

    measures_from_state_equilibrium: ClassVar[bool] = True
    """On a forced step the scale, the features and the filter see the state equilibrium."""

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

        The one relax line of the type: :meth:`collide` relaxes with it, and a method's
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

    def entropic_scale(
        self,
        fields: Fields,
        *,
        features: torch.Tensor | None,
        cells: torch.Tensor | None,
    ) -> None:
        """
        Write ``alpha`` of every cell into ``fields.mesoscopic["entropic_scale"]``.

        The method runs inside :meth:`measuring`. It may read the leaves of the last step
        as its warm start. Every realization, numeric or learned, overrides it: a learned
        one normalizes its features and runs its network here. A realization that
        accepts a filter computes on what :meth:`gather_acting` gives, the acting cells
        alone or every cell, keeps the result of the acting cells and gives the others
        ``alpha = 2`` (:meth:`scatter_acting`).

        Args:
            fields: The run's fields.
            features: The features of a learned realization, before any normalization,
                or ``None`` for a realization without a network.
            cells: The acting cells (:meth:`acting_cells`), or ``None`` for every cell.

        Raises:
            NotImplementedError: Always. A realization overrides the method.
        """
        raise NotImplementedError

    @override
    def measures(self, dist_label: str | None) -> bool:
        """
        Return whether the call measures the scale: the mass population, or none.

        Any other population reuses the ``entropic_scale`` already on
        ``fields.mesoscopic``, so the physics relaxes the mass population first. The
        collision of ``G`` in the compressible physics reuses the scale that ``F``
        computed before it.

        Args:
            dist_label: The population of the call, or ``None``.

        Returns:
            Whether the call measures.
        """
        return dist_label in (None, self.mass_label)

    @override
    def collide(
        self,
        fields: Fields,
        *,
        dist_label: str | None,
        state_equilibrium: torch.Tensor | None,
        features: torch.Tensor | None,
        cells: torch.Tensor | None,
    ) -> None:
        """
        Collide the population ``dist_label`` with the entropic BGK operator.

        On a call that measures (:meth:`measures`), the method sets the scale first
        (:meth:`entropic_scale`). When there is a *state_equilibrium*, the scale is
        measured against it. Then the half step of a force is not read as
        nonequilibrium. The population relaxes toward ``Feq`` at the entropic rate. That
        delivers the shift at the rate that the source assumes.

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
            features: The features of a learned realization, or ``None``.
            cells: The acting cells, or ``None`` for every cell.
        """
        if self.measures(dist_label):
            # Sets ``entropic_scale`` (alpha) from the departure of F from Feq, after
            # the closures have settled tau, under the equilibrium that the features
            # and the filter were read under.
            with self.measuring(fields, state_equilibrium):
                self.entropic_scale(fields, features=features, cells=cells)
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
