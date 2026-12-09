# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Calculate fields from a population and its equilibrium.

The calculators read the ``dists`` partition and the equilibrium of each population, and
not only the flow observables. They are a separate family from the macroscopic one for
that reason. The package ``__init__`` imports this module so that the decorators
register the classes.
"""

from __future__ import annotations

import math
from typing import ClassVar, override

import torch

from neurde.calculators.base import (
    BaseCalculator,
    CalculatorContext,
    Input,
    Kind,
    Output,
    SingleFieldCalculator,
    host_lattice,
)
from neurde.calculators.registry import register_calculator
from neurde.config.components.calculators import (
    DepartureMomentsConfig,
    HellingerConfig,
    HfunctionConfig,
    MomentumFluxTensorConfig,
    NeqConfig,
)
from neurde.fields import Fields
from neurde.kinetic.entropy import boltzmann_h
from neurde.lattice import Lattice
from neurde.utils.tensor import dtype_eps

type Tensor = torch.Tensor


@register_calculator("neq")
class NonEquilibrium(SingleFieldCalculator[NeqConfig]):
    """The departure of a population from its equilibrium, ``F - Feq``."""

    Config = NeqConfig
    kind = Kind.POPULATION

    @property
    @override
    def output_label(self) -> str:
        return f"{self.config.dist_label}neq"

    @override
    def requires(self) -> tuple[Input, ...]:
        dist = self.config.dist_label
        return Input("dists", dist), Input("dists", dist + "eq")

    def forward(self, F: Tensor, Feq: Tensor) -> Tensor:
        """
        Subtract the equilibrium from a population.

        Args:
            F: The population, shape ``(B, Q, *spatial)``.
            Feq: The equilibrium of the population, same shape.

        Returns:
            ``F - Feq``, same shape.
        """
        return F - Feq

    @override
    def evaluate(self, fields: Fields, solver: CalculatorContext) -> Tensor:
        del solver
        dist = self.config.dist_label
        return self.forward(fields.dists[dist], fields.dists[dist + "eq"])


@register_calculator("departure_moments")
class DepartureMoments(BaseCalculator[DepartureMomentsConfig]):
    """
    The standardized moments of a cell's departure from equilibrium.

    These moments are cancellation-free statistics. The expansion of the entropy balance
    near equilibrium is made of them. Let ``f_i`` be the population and ``feq_i`` its
    equilibrium. Then ``z_i = (f_i - feq_i) / feq_i``, the weights are
    ``w_i = feq_i / sum(feq)``, and the moments are ``M_n = sum_i w_i z_i^n``.

    The entropy balance ``H(f + alpha(feq - f)) = H(f)`` expands in the sums
    ``S_n = sum_i (f_i - feq_i)^n / feq_i^(n-1) = rho M_n``, where ``rho`` is the
    density [@Hosseini2023b, Eqs. 59-60]. Its root is
    ``alpha = 2 - S_3 / (3 S_2) + ... = 2 - M_3 / (3 M_2) + ...``. The leading term is a
    ratio of third and second invariants of the strain rate [@Malaspinas2008].
    The ``S_3`` of ``neurde.solver.lbm.collisions.entropic.numeric.entropy_root`` is
    built from ``d = feq - f`` and carries the opposite sign.

    Each output has one channel per cell. ``rms`` is ``sqrt(M_2)``, the size of the
    departure. ``m3``, ``m4`` and ``m5`` are ``M_n / M_2^(n/2)``, the shape of the
    departure, such as its skewness and kurtosis. They are O(1) whatever the size. A
    cell at equilibrium to roundoff has no shape, because ``M_2`` is floored at the
    squared roundoff. The calculator forms ``M_2`` and the weights once for all outputs.

    Attributes:
        ORDERS: The order ``n`` of each shape output.
    """

    Config = DepartureMomentsConfig
    ORDERS: ClassVar[dict[str, int]] = {"m3": 3, "m4": 4, "m5": 5}

    @override
    def outputs(self) -> tuple[Output, ...]:
        return tuple(
            Output(f"{self.label}_{name}", Kind.SCALAR)
            for name in self.config.variations
        )

    @override
    def requires(self) -> tuple[Input, ...]:
        dist = self.config.dist_label
        return Input("dists", dist), Input("dists", dist + "eq")

    def forward(self, F: Tensor, Feq: Tensor) -> dict[str, Tensor]:
        """
        Compute the requested outputs of a population and its equilibrium.

        Args:
            F: The population, shape ``(B, Q, *spatial)``.
            Feq: The equilibrium of the population, same shape.

        Returns:
            The requested outputs by label ``<label>_<name>``. Each has shape
            ``(B, 1, *spatial)``.
        """
        z = (F - Feq) / Feq
        weights = Feq / Feq.sum(dim=1, keepdim=True)

        def moment(order: int) -> Tensor:
            return (weights * z**order).sum(dim=1, keepdim=True)

        second = moment(2)
        variance = second.clamp_min(dtype_eps(F) ** 2)
        out: dict[str, Tensor] = {}
        for name in self.config.variations:
            if name == "rms":
                value = second.sqrt()
            else:
                order = self.ORDERS[name]
                value = moment(order) / variance ** (order / 2)
            out[f"{self.label}_{name}"] = value
        return out

    @override
    def compute(self, fields: Fields, solver: CalculatorContext) -> dict[str, Tensor]:
        del solver
        dist = self.config.dist_label
        return self.forward(fields.dists[dist], fields.dists[dist + "eq"])


@register_calculator("h_function")
class Hfunction(SingleFieldCalculator[HfunctionConfig]):
    """The Boltzmann H, ``sum_q F_q (log F_q - log w_q)``, of a population."""

    Config = HfunctionConfig
    kind = Kind.SCALAR

    @override
    def requires(self) -> tuple[Input, ...]:
        return Input("dists", self.config.dist_label), Input(
            "observables", "temperature"
        )

    @override
    def evaluate(self, fields: Fields, solver: CalculatorContext) -> Tensor:
        return boltzmann_h(
            fields.dists[self.config.dist_label],
            host_lattice(solver),
            fields.observables["temperature"],
        )


@register_calculator("hellinger")
class HellingerDistance(SingleFieldCalculator[HellingerConfig]):
    """The Hellinger distance between a population and its equilibrium."""

    Config = HellingerConfig
    kind = Kind.SCALAR

    @override
    def requires(self) -> tuple[Input, ...]:
        dist = self.config.dist_label
        return Input("dists", dist), Input("dists", dist + "eq")

    def forward(self, F: Tensor, Feq: Tensor) -> Tensor:
        """
        Compute the Hellinger distance between two populations over the population axis.

        A negative value, from roundoff or a learned correction, has no square root. The
        function clamps it to zero.

        Args:
            F: The population, shape ``(batch, channel, *spatial)``.
            Feq: The equilibrium of the population, same shape.

        Returns:
            The distance, shape ``(batch, 1, *spatial)``.
        """
        # Negative values (roundoff, a learned correction) have no square root.
        sqrt_F = torch.sqrt(torch.clamp(F, min=0.0))
        sqrt_Feq = torch.sqrt(torch.clamp(Feq, min=0.0))
        return torch.norm(sqrt_F - sqrt_Feq, p=2, dim=1, keepdim=True) / math.sqrt(2)

    @override
    def evaluate(self, fields: Fields, solver: CalculatorContext) -> Tensor:
        del solver
        dist = self.config.dist_label
        return self.forward(fields.dists[dist], fields.dists[dist + "eq"])


@register_calculator("momentum_flux_tensor")
class MomentumFluxTensor(SingleFieldCalculator[MomentumFluxTensorConfig]):
    """
    The momentum flux of the non-equilibrium part.

    The flux is ``Π_αβ = Σ_i f_neq,i c_iα c_iβ``.
    """

    Config = MomentumFluxTensorConfig
    kind = Kind.SYMMETRIC_MATRIX

    @override
    def requires(self) -> tuple[Input, ...]:
        dist = self.config.dist_label
        return Input("dists", dist), Input("dists", dist + "eq")

    def forward(self, F: Tensor, Feq: Tensor, lattice: Lattice) -> Tensor:
        """
        Compute the momentum flux of ``F - Feq`` with ``lattice.outer_product``.

        Args:
            F: The population, shape ``(B, Q, *spatial)``.
            Feq: The equilibrium of the population, same shape.
            lattice: The velocity set.

        Returns:
            The flux, shape ``(B, D, D, *spatial)``.
        """
        return torch.einsum("bc...,cde->bde...", F - Feq, lattice.outer_product)

    @override
    def evaluate(self, fields: Fields, solver: CalculatorContext) -> Tensor:
        dist = self.config.dist_label
        return self.forward(
            fields.dists[dist], fields.dists[dist + "eq"], host_lattice(solver)
        )
