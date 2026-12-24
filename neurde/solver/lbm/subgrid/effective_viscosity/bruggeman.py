# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The Bruggeman effective viscosity: ``nu_e = nu eps^-exponent`` [@Bruggeman1935].

The file holds ``Bruggeman``, the closure that scales the viscosity of a homogenized cell
by its porosity to a power. It registers as ``bruggeman``. Each closure has its own file.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from neurde.config.components.subgrid import BruggemanEffectiveViscosity
from neurde.fields import Fields
from neurde.solver.lbm.subgrid.effective_viscosity.base_effective_viscosity import (
    EffectiveViscosity,
    tau_of_viscosity_ratio,
)
from neurde.solver.lbm.subgrid.effective_viscosity.registry import (
    register_effective_viscosity,
)
from neurde.subgrid.effective import bruggeman_ratio

if TYPE_CHECKING:
    from neurde.context.numeric import Numeric


@register_effective_viscosity("bruggeman")
class Bruggeman(EffectiveViscosity[BruggemanEffectiveViscosity]):
    """
    The viscosity of a homogenized cell: the fluid's over the porosity to a power.

    The relaxation time is ``tau = 1/2 + (tau_0 - 1/2) eps^-exponent``, with the porosity
    ``eps``. The porosity is an observable on the carrier (``porosity_observable``). The
    closure floors it at ``porosity_floor``, so a blocked cell has a large finite viscosity
    and not an infinite one.

    Args:
        config: The exponent, the porosity observable and the porosity floor.
        numeric: The device and the precision of the run.
    """

    def __init__(self, config: BruggemanEffectiveViscosity, numeric: Numeric) -> None:
        super().__init__(config, numeric)
        self.reads = frozenset({config.porosity_observable})

    def forward(
        self, fields: Fields, *, dist_label: str, time_scale: torch.Tensor
    ) -> torch.Tensor:
        """
        Scale the viscous part of *time_scale* by the Bruggeman ratio of the porosity.

        Args:
            fields: The carrier, with the porosity observable.
            dist_label: The population. The closure ignores it.
            time_scale: The relaxation time before this closure.

        Returns:
            The relaxation time after the closure.
        """
        del dist_label
        cfg = self.config
        return tau_of_viscosity_ratio(
            time_scale,
            bruggeman_ratio(fields.observables[cfg.porosity_observable], cfg),
        )
