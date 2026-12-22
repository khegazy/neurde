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
from typing import TYPE_CHECKING, override

import torch

from neurde.checkpoints.component import ComponentCheckpoints
from neurde.checkpoints.interface import component_interface
from neurde.checkpoints.site import NO_CHECKPOINTS, CheckpointSite
from neurde.config.collisions.entropic.entropic import (
    EntropicBGKCollision,
    LearnedEntropicBGKCollision,
)
from neurde.config.common.lattice import LatticeConfig
from neurde.context.precision import PrecisionPolicy
from neurde.fields import Fields
from neurde.fields.variables.spec import VariableSpec, mesoscopic
from neurde.normalization.front_end import FeatureFrontEnd
from neurde.simulation.flop_formulas import bgk_collision_flops
from neurde.simulation.flops import add_simulation_flops
from neurde.solver.base.input_spec import shape_reference_tensor
from neurde.solver.base.learned import LearnedComponent
from neurde.solver.lbm.collisions.common.base_collision import BaseCollision
from neurde.solver.lbm.collisions.common.chart import AlphaChart

if TYPE_CHECKING:
    from collections.abc import Mapping

    from neurde.context.context import NeurdeContext
    from neurde.data.sample import PhysicsBuckets
    from neurde.lattice import Lattice
    from neurde.logging import NeurdeProcessLog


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
    LearnedComponent, EntropicBGK[ConfigT]
):
    """
    The entropic collision whose scale a network predicts from the learned features.

    Its input goes through a frozen front end and its output through a chart. Both are
    fitted to a train split before the first step (:meth:`observe`, :meth:`fit`). The
    network between them belongs to the realization, which writes it in
    :meth:`predict_scale`.

    Args:
        config: The configuration of the learned collision.
        context: The run's context.
        logger: The process log of the run.
        lattices: The velocity sets of the populations, by label.
        lattice_config: The configuration of the lattice, which the checkpoints record.
        site: Where the collision keeps its checkpoints. The default keeps none.
    """

    front_end: FeatureFrontEnd
    """The frozen centre, scale and ``asinh`` of the features."""
    chart: AlphaChart
    """The chart of the network's output."""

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
        self.chart = AlphaChart(
            config.alpha_min,
            config.alpha_init,
            config.alpha_max,
            numeric=self.numeric,
            cells_per_batch=config.front_end.cells_per_batch,
        )
        self.to(self.numeric.device)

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

    def observe(self, fields: Fields, target: PhysicsBuckets) -> None:
        """
        Keep cells of one train batch for the fit of what is not yet fitted.

        The method keeps the features. It also keeps the scale of the teacher, the
        ``entropic_scale`` of the target, when the dataset has one.

        Args:
            fields: The fields of the train batch.
            target: The target of the batch.
        """
        if not self.front_end.is_fitted:
            with self.measuring(fields):
                self.front_end.observe(self.build_features(fields))
        teacher_scale = target.mesoscopic.get("entropic_scale")
        if teacher_scale is not None and not self.chart.fitted:
            self.chart.observe(teacher_scale)

    def fit(self) -> str:
        """
        Fix what the observed cells fit, and say what that was.

        The method leaves a front end or a chart that is already fitted as it is. A
        resumed or pretrained collision has one. What is fitted travels with the state of
        the collision and is frozen.

        Returns:
            A one-line description of the fit. It is empty when nothing was fitted.
        """
        parts = self.front_end.fit_report()
        if self.chart.reservoir is not None:
            parts.append(f"chart scale {self.chart.fit():.3g}")
        elif not self.chart.fitted:
            parts.append("no teacher scale in the data: chart scale left at 1")
        return ", ".join(parts)

    @property
    @override
    def needs_fit(self) -> bool:
        """Whether the front end or the chart has not been fitted to a train split."""
        return not (self.front_end.is_fitted and self.chart.fitted)

    @override
    def arm_network(self, policy: PrecisionPolicy) -> None:
        """
        Cast the network to the network dtype of the policy.

        The front end and the chart are the ends of the collision on the physics side.
        They stay in the physics dtype.
        """
        self.to(dtype=policy.network)
        self.front_end.to(dtype=policy.physics)
        self.chart.to(dtype=policy.physics)
