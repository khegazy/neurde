# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Hold EntropyLimiter, the stabilizer that limits a cell by its entropy.

The model scales the departure of a cell from equilibrium by a function of the
nonequilibrium entropy [@Brownlee2008]. It registers as
``entropy_limiter`` and stays apart from the other numeric models, which use other
formulas. ``collisions/plugins.py`` imports it.

A limiter takes the departure of a cell from equilibrium, ``f - f*``. It scales the
departure by ``phi`` before the collision, ``f -> f* + phi (f - f*)``. The limiter leaves
the equilibrium alone, so it leaves the moments alone. The factor ``phi`` depends on the
nonequilibrium entropy

    dS = S(f*) - S(f) ~ sum_i (f_i - f*_i)^2 / f*_i,

summed over the populations that the model reads. This is the quadratic form of the
Kullback entropy. The populations can be negative, and this form is always defined.

The collision then gives ``f' = f* + (1 - 1/tau) phi (f - f*)``. This is the entropic
collision ``f + (f* - f) / tau_eff`` with ``1 / tau_eff = 1 - phi (1 - 1/tau)``. The model
writes it as the ``stability_scale`` ``2 tau / tau_eff = 2 tau - 2 phi (tau - 1)``. The
value ``phi = 1`` is plain BGK. The value ``phi = 0`` equilibrates the cell, with
``tau_eff = 1``.

The model does not take everything from the paper. Some limiters of the paper set ``phi``
from the mean ``dS`` of the domain ([@Brownlee2008, Eq. 8]) or from a histogram of ``dS``
([@Brownlee2008, Eq. 10]).
They need a reduction over the domain, which a decomposed run does not have. The
choice of "the ``k`` cells with the highest ``dS``" is the threshold of the ``trim`` mode.
The median mode reads the neighbours. So none of the modes run on a decomposed domain.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, override

import torch

from neurde.config.collisions.entropic.numeric.entropy_limiter import (
    EntropicEntropyLimiterCollision,
)
from neurde.config.common.lattice import LatticeConfig
from neurde.fields import Fields
from neurde.fields.variables.spec import VariableSpec, mesoscopic
from neurde.solver.lbm.collisions.common.base_stabilizer import (
    BaseStabilizer,
)
from neurde.solver.lbm.collisions.common.collision_registry import register_collision
from neurde.subgrid.sensors import neighbourhood_median

if TYPE_CHECKING:
    from neurde.context.context import NeurdeContext
    from neurde.lattice import Lattice
    from neurde.logging import NeurdeProcessLog


@register_collision("entropic", method="entropy_limiter")
class EntropyLimiter(BaseStabilizer[EntropicEntropyLimiterCollision]):
    """
    The stabilizer that scales the departure of a cell from equilibrium.

    The factor is a function of the nonequilibrium entropy of the cell. The mode of the
    config selects the function: ``trim``, ``homothety``, ``median`` or ``smooth``. The
    model needs each population that it reads together with its equilibrium in
    ``input_dists``.

    Args:
        model_config: The configuration of the model.
        lattice_config: The configuration of the lattice.
        lattice: The velocity set. ``None`` builds one from *lattice_config*.
        logger: The process log of the run.
        context: The run's context.

    Raises:
        NotImplementedError: If the domain is decomposed across ranks.
        ValueError: If ``input_dists`` lacks the equilibrium of a population, or holds no
            population.
    """

    def __init__(
        self,
        model_config: EntropicEntropyLimiterCollision,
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
        if self.context.layout.enabled:
            raise NotImplementedError(
                "EntropyLimiter reads a cell's neighbours (median) and the domain's "
                "state, which a decomposed domain does not exchange"
            )
        input_dists = self.input_spec.input_dists
        self.stabilizer_dists: list[tuple[str, str]] = []
        for dist in input_dists:
            if not dist.endswith("eq"):
                if dist + "eq" not in input_dists:
                    raise ValueError(
                        f"entropy_limiter reads {dist} with its equilibrium "
                        f"{dist + 'eq'}; input_dists is {input_dists}"
                    )
                self.stabilizer_dists.append((dist, dist + "eq"))
        if not self.stabilizer_dists:
            raise ValueError(
                "entropy_limiter needs a population and its equilibrium in input_dists"
            )

    @classmethod
    @override
    def variables(cls, D: int) -> tuple[VariableSpec, ...]:
        """
        Return the nonequilibrium entropy, with the scale of every stabilizer.

        Args:
            D: The number of spatial dimensions.

        Returns:
            The specs of ``stability_scale`` and ``nonequilibrium_entropy``.
        """
        entropy = mesoscopic("nonequilibrium_entropy", owner=cls.__name__, record=True)
        return (*super().variables(D), entropy)

    def nonequilibrium_entropy(self, fields: Fields) -> torch.Tensor:
        """
        Compute ``sum_i (f_i - f*_i)^2 / |f*_i|`` over the populations read.

        Args:
            fields: The run's fields.

        Returns:
            The entropy of each cell, shape ``(B, 1, *spatial)``.
        """
        terms = []
        for dist, dist_eq in self.stabilizer_dists:
            departure = fields.dists[dist] - fields.dists[dist_eq]
            reference = self.numeric.clamp_eps(fields.dists[dist_eq].abs())
            terms.append((departure**2 / reference).sum(dim=1, keepdim=True))
        return torch.stack(terms).sum(dim=0)

    def limit(self, entropy: torch.Tensor) -> torch.Tensor:
        """
        Compute the factor ``phi`` on the departure of each cell from equilibrium.

        The ``trim`` mode gives 0 above the threshold. The ``homothety`` mode gives
        ``sqrt(threshold / dS)`` above it. The ``median`` mode gives ``sqrt(median / dS)``
        above the threshold where the median of the neighbours is smaller. The ``smooth``
        mode gives ``1 / (1 + steepness dS^exponent)`` in every cell. Every other cell
        gets 1.

        Args:
            entropy: The nonequilibrium entropy of each cell, shape ``(B, 1, *spatial)``.

        Returns:
            The factor ``phi``, same shape as *entropy*.
        """
        cfg = self.model_config
        ones = torch.ones_like(entropy)
        safe = self.numeric.clamp_eps(entropy)
        match cfg.mode:
            case "trim":
                return torch.where(
                    entropy > cfg.threshold, torch.zeros_like(entropy), ones
                )
            case "homothety":
                return torch.where(
                    entropy > cfg.threshold, (cfg.threshold / safe).sqrt(), ones
                )
            case "median":
                median = neighbourhood_median(entropy, self.periodic)
                return torch.where(
                    (entropy > cfg.threshold) & (median < entropy),
                    (median / safe).sqrt(),
                    ones,
                )
            case "smooth":
                return 1.0 / (1.0 + cfg.steepness * entropy**cfg.exponent)

    @override
    def stabilize(
        self,
        fields: Fields,
        *,
        features: torch.Tensor | None,
        mask: torch.Tensor,
    ) -> None:
        """
        Write ``stability_scale`` as ``2 tau - 2 phi (tau - 1)`` and the entropy.

        Args:
            fields: The run's fields. ``fields.mesoscopic["time_scale"]`` gives ``tau``.
            features: Ignored. The model reads no features.
            mask: Ignored. The model acts in every cell.
        """
        del features, mask
        entropy = self.nonequilibrium_entropy(fields)
        tau = self.numeric.clamp_eps(fields.mesoscopic["time_scale"])
        fields.mesoscopic["nonequilibrium_entropy"] = entropy
        fields.mesoscopic["stability_scale"] = 2.0 * tau - 2.0 * self.limit(entropy) * (
            tau - 1.0
        )
