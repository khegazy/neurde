# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Hold EntropyLimiter, the entropic collision that limits a cell by its entropy.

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
writes it as the ``entropic_scale`` ``2 tau / tau_eff = 2 tau - 2 phi (tau - 1)``. The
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
from neurde.constants import ELBM_BGK_ALPHA
from neurde.fields import Fields
from neurde.fields.variables.spec import VariableSpec, mesoscopic
from neurde.solver.lbm.collisions.common.collision_registry import register_collision
from neurde.solver.lbm.collisions.entropic.entropic import EntropicBGK
from neurde.subgrid.sensors import neighbourhood_median

if TYPE_CHECKING:
    from collections.abc import Mapping

    from neurde.config.collisions.common.base_collision import CollisionConfigBase
    from neurde.context.context import NeurdeContext
    from neurde.lattice import Lattice
    from neurde.logging import NeurdeProcessLog


@register_collision("entropic", method="entropy_limiter")
class EntropyLimiter(EntropicBGK[EntropicEntropyLimiterCollision]):
    """
    The entropic collision that scales the departure of a cell from equilibrium.

    The factor is a function of the nonequilibrium entropy of the cell. The mode of the
    config selects the function: ``trim``, ``homothety``, ``median`` or ``smooth``. The
    model needs each population that it reads together with its equilibrium in
    ``input_dists``.

    Args:
        config: The configuration of the model.
        context: The run's context.
        logger: The process log of the run.
        lattices: The velocity sets of the populations, by label.

    Raises:
        NotImplementedError: If the domain is decomposed across ranks.
        ValueError: If ``input_dists`` lacks the equilibrium of a population, or holds no
            population.
    """

    def __init__(
        self,
        config: EntropicEntropyLimiterCollision,
        *,
        context: NeurdeContext,
        logger: NeurdeProcessLog,
        lattices: Mapping[str, Lattice] | None = None,
    ) -> None:
        super().__init__(config, context=context, logger=logger, lattices=lattices)
        # Every axis wraps until the solver binds the axes of the domain; a collision
        # built alone is never bound.
        self.periodic = (True,) * self.lattice.D
        if self.context.layout.enabled:
            raise NotImplementedError(
                "EntropyLimiter reads a cell's neighbours (median) and the domain's "
                "state, which a decomposed domain does not exchange"
            )
        input_dists = self.input_spec.input_dists
        self.measured_dists: list[tuple[str, str]] = []
        for dist in input_dists:
            if not dist.endswith("eq"):
                if dist + "eq" not in input_dists:
                    raise ValueError(
                        f"entropy_limiter reads {dist} with its equilibrium "
                        f"{dist + 'eq'}; input_dists is {input_dists}"
                    )
                self.measured_dists.append((dist, dist + "eq"))
        if not self.measured_dists:
            raise ValueError(
                "entropy_limiter needs a population and its equilibrium in input_dists"
            )

    @classmethod
    @override
    def check_filter(cls, config: CollisionConfigBase) -> None:
        """
        Refuse a filter in the ``median`` mode, which reads the neighbours of a cell.

        Args:
            config: The ``collision:`` block.

        Raises:
            ValueError: If *config* has a filter and its mode is ``median``, or for the
                reasons of :meth:`BaseCollision.check_filter`.
        """
        if (
            config.filter is not None
            and isinstance(config, EntropicEntropyLimiterCollision)
            and config.mode == "median"
        ):
            raise ValueError(
                "entropy_limiter with mode: median takes the median over the neighbours "
                "of a cell, so it computes every cell and takes no filter: remove "
                "`filter`, or take the mode trim, homothety or smooth"
            )
        super().check_filter(config)

    @override
    def bind_periodic_axes(self, periodic_axes: frozenset[int]) -> None:
        """
        Keep which axes of the grid wrap, for the median over the neighbours of a cell.

        Args:
            periodic_axes: The indices of the grid axes that are periodic.
        """
        self.periodic = tuple(axis in periodic_axes for axis in range(self.lattice.D))

    @classmethod
    @override
    def variables(cls, D: int) -> tuple[VariableSpec, ...]:
        """
        Return the nonequilibrium entropy, with the scale of the entropic collision.

        Args:
            D: The number of spatial dimensions.

        Returns:
            The specs of ``entropic_scale`` and ``nonequilibrium_entropy``.
        """
        entropy = mesoscopic("nonequilibrium_entropy", owner=cls.__name__, record=True)
        return (*super().variables(D), entropy)

    def nonequilibrium_entropy(self, fields: Fields) -> torch.Tensor:
        """
        Compute ``sum_i (f_i - f*_i)^2 / |f*_i|`` over the populations read.

        Args:
            fields: The run's fields.

        Returns:
            The entropy of every cell, shape ``(B, 1, *spatial)``.
        """
        terms = []
        for dist, dist_eq in self.measured_dists:
            population, equilibrium = fields.dists[dist], fields.dists[dist_eq]
            reference = self.numeric.clamp_eps(equilibrium.abs())
            terms.append(((population - equilibrium) ** 2 / reference).sum(1, True))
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
        cfg = self.config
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
    def acting_cells(self, fields: Fields) -> torch.Tensor | None:
        """
        Return ``None`` in the ``median`` mode, and the cells of the base otherwise.

        The median reads the neighbours of a cell, so that mode computes every cell.

        Args:
            fields: The carrier, in the solver's units.

        Returns:
            A boolean tensor of shape ``(batch, 1, *grid)``, or ``None``.
        """
        if self.config.mode == "median":
            return None
        return super().acting_cells(fields)

    @override
    def entropic_scale(
        self,
        fields: Fields,
        *,
        features: torch.Tensor | None,
        cells: torch.Tensor | None,
    ) -> None:
        """
        Write ``entropic_scale`` as ``2 tau - 2 phi (tau - 1)`` and the entropy.

        With a filter or a run mask the method keeps the measure of the acting cells only
        (:meth:`acting_cells`), except in the ``median`` mode. The others take
        ``alpha = 2`` and an entropy of 0.

        Args:
            fields: The run's fields. ``fields.mesoscopic["time_scale"]`` gives ``tau``.
            features: Ignored: the method has no network.
            cells: The acting cells, or ``None`` for every cell.
        """
        del features
        # A solid cell at equilibrium has an entropy of 0, where the gradient of the
        # smooth limit is not finite for an exponent below 1. The 0 that a cell outside
        # the acting cells reads stops that gradient.
        entropy = self.gather_acting(self.nonequilibrium_entropy(fields), cells, 0.0)
        tau = self.numeric.clamp_eps(
            self.gather_acting(fields.mesoscopic["time_scale"], cells)
        )
        # The cells outside the acting cells hold no entropy measured.
        fields.mesoscopic["nonequilibrium_entropy"] = self.scatter_acting(
            entropy, cells, 0.0
        )
        fields.mesoscopic["entropic_scale"] = self.scatter_acting(
            2.0 * tau - 2.0 * self.limit(entropy) * (tau - 1.0), cells, ELBM_BGK_ALPHA
        )
