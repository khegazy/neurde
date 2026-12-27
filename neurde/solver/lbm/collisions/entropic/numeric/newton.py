# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Hold EntropicNewtonRaphson, the entropic collision that solves for ``alpha`` by Newton.

The model finds the ``alpha`` of each cell by Newton iteration. It uses a series near
equilibrium, where the entropy balance cannot resolve the departure. It registers as
``("entropic", "newton")``. It is one realization per file, like its numeric siblings,
and ``collisions/plugins.py`` imports it.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, override

import torch

from neurde.config.collisions.entropic.numeric.newton import EntropicNewtonCollision
from neurde.constants import (
    ELBM_ALPHA_PRECISION,
    ELBM_BGK_ALPHA,
    ELBM_SERIES_S2_MAX,
)
from neurde.fields import Fields
from neurde.simulation.cell_maps import CellMapProducer
from neurde.simulation.flop_formulas import (
    entropic_nr_iteration_flops,
    entropic_nr_setup_flops,
)
from neurde.simulation.flops import add_simulation_flops
from neurde.simulation.statistics import SolverStepStats, iter_stats_on_device
from neurde.solver.lbm.collisions.common.collision_registry import register_collision
from neurde.solver.lbm.collisions.entropic.entropic import EntropicBGK
from neurde.solver.lbm.collisions.entropic.numeric.entropy_root import (
    EntropyAlpha,
    entropy_alpha,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

    from neurde.context.context import NeurdeContext
    from neurde.lattice import Lattice
    from neurde.logging import NeurdeProcessLog


@register_collision("entropic", method="newton")
class EntropicNewtonRaphson(CellMapProducer, EntropicBGK[EntropicNewtonCollision]):
    """
    The entropic collision that finds the ELBM path length ``alpha`` by Newton's method.

    The model reads ``F`` and ``Feq`` from ``input_dists``. It needs the ``temperature``
    observable. When the config sets no tolerance, the tolerance on the Newton step is the
    square root of the machine epsilon. The constructor asserts that ``input_dists`` has
    two entries.

    Args:
        config: The configuration of the entropic model.
        context: The run's context.
        logger: The process log of the run.
        lattices: The velocity sets of the populations, by label.

    Raises:
        ValueError: If ``input_dists`` holds no equilibrium population.
    """

    cell_map_key = "entropic_nr_iters"

    def __init__(
        self,
        config: EntropicNewtonCollision,
        *,
        context: NeurdeContext,
        logger: NeurdeProcessLog,
        lattices: Mapping[str, Lattice] | None = None,
    ) -> None:
        super().__init__(config, context=context, logger=logger, lattices=lattices)
        cfg = self.config

        self.max_iterations = cfg.max_iterations
        # Tolerance on the Newton step in alpha; sqrt(machine_eps) when unset.
        self.tol = cfg.tol
        logger.info(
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
    def entropic_scale(
        self,
        fields: Fields,
        *,
        features: torch.Tensor | None,
        cells: torch.Tensor | None,
    ) -> None:
        """
        Write the ELBM path length ``alpha`` of every cell to ``entropic_scale``.

        The method finds the isoentropy root of each cell from its own populations. Where
        the departure from equilibrium is too small for the entropy balance to resolve, it
        uses the series ``2 - S3 / (3 S2)``. Elsewhere it runs a Newton iteration on the
        cancellation-free form of the balance
        (:func:`~neurde.solver.lbm.collisions.entropic.numeric.entropy_root.entropy_alpha`).
        A cell with a negative population, where ``H`` is not defined
        (:meth:`acting_cell_map`), is left to :meth:`relax_failed_cells`, which gives it
        ``alpha = 2 tau`` after the relax. With a filter or a run mask the method keeps
        the solve of the acting cells only (:meth:`acting_cells`), and the others take
        ``alpha = 2``. It solves the acting cells alone, or every cell
        (``evaluate_on_filtered``); the statistics are those of the acting cells in both. On
        a step with no acting cell, the first records nothing and the second records zeros.
        The method carries nothing from the last step. So the result is a function of
        ``(F, Feq)`` of this step alone.

        Args:
            fields: The run's fields.
            features: Ignored: the method has no network.
            cells: The acting cells, or ``None`` for every cell.
        """
        # The failed cells are not among the acting cells (:meth:`acting_cell_map`), and
        # the cells that do not act take alpha = 2 below.
        del features
        F = self.gather_acting(fields.dists[self.dist_label], cells)
        Feq = self.gather_acting(fields.dists[self.eq_dist_label], cells)
        temperature = fields.observables["temperature"]
        lattice_weights = self.gather_acting(
            self.lattice.weights(temperature).to(dtype=self.numeric.dtype), cells
        )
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
        # No iteration ran outside the acting cells.
        self.publish_cell_map(
            fields,
            self.scatter_acting(
                root.iterations + root.converged.to(torch.int32), cells, 0
            ),
        )
        sim_stats = self.simulation_statistics
        # An empty acting set solved nothing, and its statistics are not defined.
        if sim_stats is not None and root.iterations.numel() > 0:
            sim_stats.record(
                "lbm.entropic",
                SolverStepStats.pending(
                    self.step_stats(
                        root,
                        # A solve of the acting cells alone holds no failed cell.
                        self.gather_acting(~self.acting_cell_map(fields), cells),
                        self.gather_acting(cells, cells),
                    ),
                    sample_count=root.iterations.numel(),
                ),
            )
        iterations_done = root.iterations_run
        n_points = F.shape[0] * math.prod(F.shape[2:])
        q = F.shape[1]
        add_simulation_flops(
            self,
            "collision/entropic_newton",
            entropic_nr_setup_flops(n_spatial_points=n_points, lattice_q=q)
            + iterations_done
            * entropic_nr_iteration_flops(n_spatial_points=n_points, lattice_q=q),
        )
        fields.mesoscopic["entropic_scale"] = self.scatter_acting(
            root.alpha, cells, ELBM_BGK_ALPHA
        )

    @override
    def acting_cell_map(self, fields: Fields) -> torch.Tensor:
        """
        Return the cells where ``H`` is defined.

        Those are the cells with no value of ``F`` or ``Feq`` below ``-eps``. The others
        (the failed ones) have no isoentropy segment; :meth:`relax_failed_cells` gives
        them ``alpha = 2 tau``.

        Args:
            fields: The run's fields, inside :meth:`measuring`.

        Returns:
            A boolean tensor of shape ``(B, 1, *grid)``, true where the solve holds.
        """
        eps = self.numeric.eps
        F = fields.dists[self.dist_label]
        Feq = fields.dists[self.eq_dist_label]
        return ~(
            (F < -eps).any(dim=1, keepdim=True) | (Feq < -eps).any(dim=1, keepdim=True)
        )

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
        Collide as :meth:`EntropicBGK.collide`, then relax the failed cells again.

        Args:
            fields: The run's fields.
            dist_label: The population to collide, or ``None`` to measure the scale only.
            state_equilibrium: The equilibrium of the moments of the populations, or
                ``None``.
            features: Ignored: the method has no network.
            cells: The acting cells, or ``None`` for every cell.
        """
        super().collide(
            fields,
            dist_label=dist_label,
            state_equilibrium=state_equilibrium,
            features=features,
            cells=cells,
        )
        if self.measures(dist_label):
            with self.measuring(fields, state_equilibrium):
                solved = self.acting_cell_map(fields)
            self.relax_failed_cells(fields, dist_label=dist_label, solved=solved)

    def relax_failed_cells(
        self, fields: Fields, *, dist_label: str | None, solved: torch.Tensor
    ) -> None:
        """
        Give the failed cells what ``alpha = 2 tau`` gives.

        That value makes the entropic time ``2 tau / alpha`` equal to 1, so the relax
        gives ``F + (Feq - F)``, which is ``Feq`` up to rounding. The method writes
        ``entropic_scale = 2 tau``, which a later population reads, and relaxes the
        failed cells of this call again with it (:meth:`relax`). A later population is
        relaxed once, with that scale.

        Args:
            fields: The carrier, after the relax.
            dist_label: The population that was collided, or ``None``.
            solved: The cells where the solve holds (:meth:`acting_cell_map`).
        """
        tau = fields.mesoscopic["time_scale"].to(dtype=self.numeric.dtype)
        scale = fields.mesoscopic["entropic_scale"]
        fields.mesoscopic["entropic_scale"] = torch.where(solved, scale, 2.0 * tau)
        if dist_label is not None:
            collided = f"{dist_label}_collided"
            fields.dists[collided] = torch.where(
                solved, fields.dists[collided], self.relax(fields, dist_label)
            )

    def step_stats(
        self,
        root: EntropyAlpha,
        failed: torch.Tensor,
        cells: torch.Tensor | None = None,
    ) -> torch.Tensor:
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
            failed: The cells with a negative population, which skip the solve. The
                shape of the solve.
            cells: The cells of the solve that count, in its shape, or ``None`` for
                every cell. A solve of every cell under a filter or a run mask passes
                its acting cells. The eight values of no cell are 0.

        Returns:
            The summary, shape ``(8,)``, in float64.
        """
        dtype = torch.float64
        counted = torch.ones_like(root.converged) if cells is None else cells
        count = counted.sum().clamp_min(1)

        def of_counted(values: torch.Tensor) -> torch.Tensor:
            """*values* in float64, with 0 in the cells that do not count."""
            return torch.where(counted, values.to(dtype), 0.0)

        passes = of_counted(root.iterations).max().clamp_min(1)
        hit_max = (root.iterations >= self.max_iterations) & ~root.converged & ~failed
        return torch.stack(
            [
                *iter_stats_on_device(
                    root.iterations + root.converged.to(torch.int32),
                    max_steps=self.max_iterations + 1,
                    cells=cells,
                ).unbind(),
                of_counted(root.converged).sum() / count,
                of_counted(root.step).max(),
                (of_counted(root.projected) / passes).sum() / count,
                (of_counted(~root.converged) / passes).sum() / count,
                of_counted(hit_max).sum() / count,
            ]
        )
