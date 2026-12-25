# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Calculate the geometry of a homogenized porous medium from its porosity.

The calculators read the ``porosity`` observable and no flow field. They are a separate
family from the macroscopic one for that reason. The package ``__init__`` imports this
module so that the decorators register the classes.
"""

from __future__ import annotations

from typing import override

import torch

from neurde.calculators.base import (
    CalculatorContext,
    Input,
    Kind,
    SingleFieldCalculator,
)
from neurde.calculators.registry import register_calculator
from neurde.calculators.stencil import host_partials
from neurde.config.components.calculators import (
    PermeabilityConfig,
    PorosityGradientConfig,
)
from neurde.fields import Fields

type Tensor = torch.Tensor


@register_calculator("porosity_gradient")
class PorosityGradient(SingleFieldCalculator[PorosityGradientConfig]):
    """
    The size of the porosity gradient, ``|grad eps|``, in each cell.

    The host's spatial derivative computes it. A pointwise model cannot tell a cell
    inside a packing from one at its edge by the porosity alone. The gradient says how
    fast the medium changes.
    """

    Config = PorosityGradientConfig
    kind = Kind.SCALAR
    pointwise = False

    @override
    def requires(self) -> tuple[Input, ...]:
        return (Input("observables", "porosity"),)

    @override
    def evaluate(self, fields: Fields, solver: CalculatorContext) -> Tensor:
        porosity = fields.observables["porosity"]
        partial = host_partials(solver, porosity)
        slopes = torch.stack([partial(axis, 0) for axis in range(porosity.ndim - 2)])
        return slopes.square().sum(dim=0).sqrt()


@register_calculator("permeability")
class Permeability(SingleFieldCalculator[PermeabilityConfig]):
    """
    The Kozeny-Carman shape factor ``eps^3 / (1 - eps)^2`` of the permeability.

    It is the permeability of a packed bed up to the grain size squared and a constant
    (Carman 1937). Here ``eps`` is the porosity. The factor is zero in solid and large
    in open fluid, where ``1 - eps`` is floored at ``open_cutoff``.
    """

    Config = PermeabilityConfig
    kind = Kind.SCALAR

    @override
    def requires(self) -> tuple[Input, ...]:
        return (Input("observables", "porosity"),)

    @override
    def evaluate(self, fields: Fields, solver: CalculatorContext) -> Tensor:
        del solver
        porosity = fields.observables["porosity"]
        solid = (1.0 - porosity).clamp_min(self.config.open_cutoff)
        return porosity.clamp_min(0.0).pow(3) / solid.square()
