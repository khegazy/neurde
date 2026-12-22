# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Hold EntropicNewtonRaphson, the stabilizer that solves for ``alpha`` by Newton.

The model finds the ``alpha`` of each cell by Newton iteration. It uses a series near
equilibrium, where the entropy balance cannot resolve the departure. It registers as
``entropic``. The file is the stabilizer file of the entropic family. It keeps the
iteration out of the collision file, and ``collisions/plugins.py`` imports it.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from neurde.config.collisions.entropic.numeric.newton import EntropicNewtonCollision
from neurde.config.common.lattice import LatticeConfig
from neurde.constants import ELBM_ALPHA_PRECISION, ELBM_SERIES_S2_MAX
from neurde.fields import Fields
from neurde.simulation.cell_maps import CellMapProducer
from neurde.simulation.flop_formulas import (
    entropic_nr_iteration_flops,
    entropic_nr_setup_flops,
)
from neurde.simulation.flops import add_simulation_flops
from neurde.simulation.statistics import SolverStepStats, iter_stats_on_device
from neurde.solver.lbm.collisions.common.base_stabilizer import (
    BaseStabilizer,
)
from neurde.solver.lbm.collisions.common.collision_registry import register_collision
from neurde.solver.lbm.collisions.entropic.numeric.entropy_root import (
    EntropyAlpha,
    entropy_alpha,
)

if TYPE_CHECKING:
    from neurde.context.context import NeurdeContext
    from neurde.lattice import Lattice
    from neurde.logging import NeurdeProcessLog


@register_collision("entropic", method="newton")
class EntropicNewtonRaphson(CellMapProducer, BaseStabilizer[EntropicNewtonCollision]):
    """
    The stabilizer that finds the ELBM path length ``alpha`` by Newton iteration.

    The model reads ``F`` and ``Feq`` from ``input_dists``. It needs the ``temperature``
    observable. When the config sets no tolerance, the tolerance on the Newton step is the
    square root of the machine epsilon. The constructor asserts that ``input_dists`` has
    two entries.

    Args:
        model_config: The configuration of the entropic model.
        lattice_config: The configuration of the lattice.
        lattice: The velocity set. ``None`` builds one from *lattice_config*.
        logger: The process log of the run.
        context: The run's context.

    Raises:
        ValueError: If ``input_dists`` holds no equilibrium population.
    """

    cell_map_key = "entropic_nr_iters"

    def __init__(
        self,
        model_config: EntropicNewtonCollision,
        lattice_config: LatticeConfig,
        lattice: Lattice | None = None,
        *,
        logger: NeurdeProcessLog,
        context: NeurdeContext,
    ) -> None:
        super().__init__(
            model_config=model_config,
            lattice_config=lattice_config,
            lattice=lattice,
            logger=logger,
            context=context,
        )
        cfg = self.model_config

        self.max_iterations = cfg.max_iterations
        # Tolerance on the Newton step in alpha; sqrt(machine_eps) when unset.
        self.tol = cfg.tol
        self.logger.info(
            "Entropic stability params: max_iterations=%s tol=%s "
            "(tolerance on the Newton step in alpha; sqrt(machine_eps) if unset)",
            self.max_iterations,
            self.tol,
        )

        input_dists = self.input_spec.input_dists
        assert len(input_dists) == 2, (
            "Input populations into entropic can only be the single particle "
            "population (F) and it's equilibrium (Feq)"
        )
        idx_eq = next(
            (i for i, label in enumerate(input_dists) if label.endswith("eq")), None
        )
        if idx_eq is None:
            raise ValueError(
                "For entropic collision, one must specify a population (F) "
                f"and it's equilibrium (Feq), instead {input_dists} was given."
            )
        self.eq_dist_label = input_dists[idx_eq]
        self.dist_label = input_dists[(idx_eq + 1) % 2]

    @torch.compiler.disable
    def stabilize(
        self,
        fields: Fields,
        *,
        features: torch.Tensor | None,
        mask: torch.Tensor,
    ) -> None:
        """
        Write the ELBM path length ``alpha`` of every cell to ``stability_scale``.

        The method finds the isoentropy root of each cell from its own populations. Where
        the departure from equilibrium is too small for the entropy balance to resolve, it
        uses the series ``2 - S3 / (3 S2)``. Elsewhere it runs a Newton iteration on the
        cancellation-free form of the balance
        (:func:`~neurde.solver.lbm.collisions.entropic.numeric.entropy_root.entropy_alpha`).
        A cell with a negative population, where ``H`` is not defined, relaxes straight to
        ``Feq`` with ``alpha = 2 tau``. The method carries nothing from the last step. So
        the result is a function of ``(F, Feq)`` of this step alone.

        Args:
            fields: The run's fields.
            features: Ignored. The model reads no features.
            mask: Ignored. The model acts in every cell.
        """
        del features, mask
        F = fields.dists[self.dist_label]
        Feq = fields.dists[self.eq_dist_label]
        temperature = fields.observables["temperature"]
        lattice_weights = self.lattice.weights(temperature).to(dtype=self.numeric.dtype)

        # ``failed`` cells have a population H is not defined on: they relax straight to
        # Feq below, not along an isoentropy segment.
        failed = (F < -self.numeric.eps).any(dim=1, keepdim=True) | (
            Feq < -self.numeric.eps
        ).any(dim=1, keepdim=True)
        root = entropy_alpha(
            F,
            Feq,
            lattice_weights,
            s2_series_max=min(
                self.numeric.eps / ELBM_ALPHA_PRECISION, ELBM_SERIES_S2_MAX
            ),
            max_iterations=self.max_iterations,
            tolerance=self.tol if self.tol is not None else self.numeric.eps**0.5,
            floor=self.numeric.floor,
        )
        tau = fields.mesoscopic["time_scale"].to(dtype=self.numeric.dtype)
        alpha = torch.where(failed, 2.0 * tau, root.alpha)

        self.publish_cell_map(fields, root.iterations + root.converged.to(torch.int32))
        sim_stats = self.simulation_statistics
        if sim_stats is not None:
            sim_stats.record(
                "lbm.entropic",
                SolverStepStats.pending(
                    self.step_stats(root, failed), sample_count=root.iterations.numel()
                ),
            )
        iterations_done = root.iterations_run
        n_points = F.shape[0] * math.prod(F.shape[2:])
        q = F.shape[1]
        add_simulation_flops(
            self,
            "stabilizer/entropic_nr",
            entropic_nr_setup_flops(n_spatial_points=n_points, lattice_q=q)
            + iterations_done
            * entropic_nr_iteration_flops(n_spatial_points=n_points, lattice_q=q),
        )
        fields.mesoscopic["stability_scale"] = alpha

    def step_stats(self, root: EntropyAlpha, failed: torch.Tensor) -> torch.Tensor:
        """
        Summarize a solve in eight values, which stay on the device.

        Reading them needs a sync (:class:`~neurde.simulation.metrics.PendingSample`). The
        values are ``iter_mean``, ``iter_p95``, ``iter_max``, ``converged_frac``,
        ``residual_max``, ``clamp_frac``, ``fallback_frac`` and ``hit_max_iter_frac``.

        The ``iterations`` count only increments while a cell is still working. So a
        one-shot root leaves 0, and a converged cell counts as 1 step used. The clamp and
        fallback fractions are per Newton pass, of the most passes that any cell took.

        Args:
            root: The result of the solve.
            failed: The cells with a negative population, which skip the solve. Shape
                ``(B, 1, *grid)``.

        Returns:
            The summary, shape ``(8,)``, in float64.
        """
        dtype = torch.float64
        steps_used = root.iterations + root.converged.to(torch.int32)
        passes = root.iterations.max().clamp_min(1).to(dtype)
        hit_max = (
            (root.iterations >= self.max_iterations) & ~root.converged & ~failed
        ).to(dtype)
        return torch.stack(
            [
                *iter_stats_on_device(
                    steps_used, max_steps=self.max_iterations + 1
                ).unbind(),
                root.converged.to(dtype).mean(),
                root.step.max().to(dtype),
                (root.projected.to(dtype) / passes).mean(),
                ((~root.converged).to(dtype) / passes).mean(),
                hit_max.mean(),
            ]
        )
