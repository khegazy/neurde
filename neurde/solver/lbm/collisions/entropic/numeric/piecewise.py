# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Hold Piecewise, the entropic collision that picks the scale from tolerance bands.

The bands apply to the relative departure of a cell from equilibrium. The model
registers as ``piecewise``. It is one model per file, like its numeric siblings, and
``collisions/plugins.py`` imports it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, override

import torch

from neurde.config.collisions.entropic.numeric.piecewise import (
    EntropicPiecewiseCollision,
)
from neurde.constants import ELBM_BGK_ALPHA
from neurde.fields import Fields
from neurde.fields.variables.spec import VariableSpec, mesoscopic
from neurde.simulation.metrics import PendingSample
from neurde.simulation.statistics import CollisionStepStats
from neurde.solver.lbm.collisions.common.collision_registry import register_collision
from neurde.solver.lbm.collisions.entropic.entropic import EntropicBGK

if TYPE_CHECKING:
    from collections.abc import Mapping

    from neurde.context.context import NeurdeContext
    from neurde.lattice import Lattice
    from neurde.logging import NeurdeProcessLog


@register_collision("entropic", method="piecewise")
class Piecewise(EntropicBGK[EntropicPiecewiseCollision]):
    """
    The entropic collision that sets the scale from the relative departure of a cell.

    The relative departure is ``stability_eps``. It is the sum over the populations of the
    mean over the velocities of ``|(F - Feq) / Feq|``. The tolerances rise from the first
    to the last. A cell with ``stability_eps`` below ``tolerances[i]`` and not below
    ``tolerances[i - 1]`` takes ``scales[i]``. A cell at or above the last tolerance
    takes ``2 tau``, which relaxes it to equilibrium. The constructor asserts that
    ``input_dists`` lists each population with its equilibrium. It also asserts that the
    tolerances and the scales have the same length.

    Args:
        config: The configuration of the piecewise model.
        context: The run's context.
        logger: The process log of the run.
        lattices: The velocity sets of the populations, by label.
    """

    def __init__(
        self,
        config: EntropicPiecewiseCollision,
        *,
        context: NeurdeContext,
        logger: NeurdeProcessLog,
        lattices: Mapping[str, Lattice] | None = None,
    ) -> None:
        super().__init__(config, context=context, logger=logger, lattices=lattices)
        cfg = self.config

        input_dists = self.input_spec.input_dists
        error_message = (
            "Input populations into piecewise must be one or more single "
            f"particle population (F) and their equilibrium (Feq), instead got: "
            f"{input_dists}"
        )
        assert len(input_dists) >= 2, error_message

        self.measured_dists = []
        for dst in input_dists:
            if dst[-2:] != "eq":
                assert dst + "eq" in input_dists, (
                    f"Found population {dst}, but not it's equilibrium "
                    f"({dst + 'eq'}) in {input_dists}"
                )
                self.measured_dists.append((dst, dst + "eq"))

        self.tolerances = self.numeric.tensor(cfg.tolerances)
        self.scales = self.numeric.tensor(cfg.scales)
        assert len(self.tolerances.shape) == 1 and len(self.scales.shape) == 1
        assert len(self.tolerances) == len(self.scales)
        assert torch.all(self.tolerances[1:] - self.tolerances[:-1] > 0), (
            "Piecewise tolerances must be in increasing order"
        )

    @classmethod
    @override
    def variables(cls, D: int) -> tuple[VariableSpec, ...]:
        """
        Return the relative departure from equilibrium, with the scale of every model.

        The model applies its thresholds to the relative departure.

        Args:
            D: The number of spatial dimensions.

        Returns:
            The specs of ``entropic_scale`` and ``stability_eps``.
        """
        eps = mesoscopic("stability_eps", owner=cls.__name__, record=True)
        return (*super().variables(D), eps)

    @override
    def step_diagnostics(self, fields: Fields) -> PendingSample:
        """
        Summarize ``stability_eps`` of the step over the grid.

        The summary has four values. Two are the mean and the maximum of ``stability_eps``.
        One is the share of cells above the first tolerance, where the scale leaves its
        plain value. One is the share above the last tolerance, which relax to equilibrium.

        Args:
            fields: The run's fields, after the step.

        Returns:
            The pending sample of the four values.
        """
        eps = fields.mesoscopic["stability_eps"].to(torch.float64)
        return CollisionStepStats.pending(
            torch.stack(
                [
                    eps.mean(),
                    eps.max(),
                    (eps >= self.tolerances[0]).to(torch.float64).mean(),
                    (eps >= self.tolerances[-1]).to(torch.float64).mean(),
                ]
            )
        )

    def entropic_scale(
        self,
        fields: Fields,
        *,
        features: torch.Tensor | None,
        cells: torch.Tensor | None,
    ) -> None:
        """
        Write ``entropic_scale`` and ``stability_eps`` from the tolerance bands.

        With a filter or a run mask the method keeps the measure of the acting cells only
        (:meth:`acting_cells`). The others take ``alpha = 2`` and a ``stability_eps`` of 0,
        no departure measured, so :meth:`step_diagnostics` counts them in the lowest band.

        Args:
            fields: The run's fields. ``fields.mesoscopic["time_scale"]`` gives ``tau``.
            features: Ignored: the method has no network.
            cells: The acting cells, or ``None`` for every cell.
        """
        del features
        terms: list[torch.Tensor] = []
        for dst, dst_eq in self.measured_dists:
            F = self.gather_acting(fields.dists[dst], cells)
            Feq = self.gather_acting(fields.dists[dst_eq], cells)
            safe_positive = self.numeric.clamp_eps(Feq)
            safe_negative = torch.clamp(Feq, max=-self.numeric.eps)
            denom = torch.where(Feq >= 0, safe_positive, safe_negative)
            diff = torch.abs((F - Feq) / denom)
            terms.append(torch.mean(diff, dim=1, keepdim=True))
        stability_eps = torch.stack(terms).sum(dim=0)

        scale = torch.ones_like(
            stability_eps, dtype=self.numeric.dtype, device=self.numeric.device
        )
        for idx in reversed(range(len(self.scales))):
            val = self.scales[idx]
            tol = self.tolerances[idx]
            scale = torch.where(
                stability_eps < tol,
                self.numeric.tensor(val),
                scale,
            )

        final_tol = self.tolerances[-1]
        # The top tier relaxes the population to its equilibrium. The entropic collision
        # applies the time 2 tau / alpha, so a relaxation of 1 (lattice dt = 1) is
        # alpha = 2 tau. The 2 is the BGK value of the entropic ``alpha``. It is not tied
        # to a wrong collision, because only the entropic collision has the method
        # ``piecewise``. ``time_scale`` is the time before the scale.
        tau = self.numeric.clamp_eps(
            self.gather_acting(fields.mesoscopic["time_scale"], cells)
        )
        scale = torch.where(stability_eps >= final_tol, 2 * tau, scale)

        fields.mesoscopic["entropic_scale"] = self.scatter_acting(
            scale, cells, ELBM_BGK_ALPHA
        )
        fields.mesoscopic["stability_eps"] = self.scatter_acting(
            stability_eps, cells, 0.0
        )
