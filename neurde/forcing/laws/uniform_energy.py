# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The ``uniform_energy`` forcing law: a constant energy source in every cell.

The finite-volume step applies the law on ``compressible_fluids``. One law to a
file is the convention of ``forcing/laws/``. The LBM refuses the law because
``lbm_source_application`` is ``None``.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, ClassVar, Literal

import torch

from neurde.config.components.forcing import UniformEnergyForcingTermConfig
from neurde.forcing.law import ForcingLaw, ForcingState
from neurde.forcing.registry import register_forcing

if TYPE_CHECKING:
    from neurde.context.context import NeurdeContext
    from neurde.physics_schemes.base.physics import BasePhysics


@register_forcing("uniform_energy")
class UniformEnergyForcing(ForcingLaw[UniformEnergyForcingTermConfig]):
    """
    A constant energy-equation source ``rate`` in every cell.

    ``calculate_sources`` returns ``{energy: rate * ones_like(density)}`` of shape
    ``(B, 1, *spatial)``. The value is the full ``energy`` entry of the source dict.

    Args:
        context: The context of the run.
        physics: The physics of the run.
        config: The ``uniform_energy`` config. Its ``rate`` is the energy source of one
            cell.

    Attributes:
        lbm_source_application: ``None``, because the LBM has no application for an
            energy source.
        channels: ``{"energy"}``.
        rate: The energy source of one cell. It is a buffer that a checkpoint leaves
            out.
    """

    lbm_source_application: ClassVar[Literal["body_force", "multipole"] | None] = None
    channels: ClassVar[frozenset[str]] = frozenset({"energy"})
    rate: torch.Tensor

    def __init__(
        self,
        context: NeurdeContext,
        physics: BasePhysics[Any],
        config: UniformEnergyForcingTermConfig,
    ) -> None:
        super().__init__(context, physics, config)
        self.register_buffer("rate", self.numeric.tensor(config.rate), persistent=False)

    def calculate_sources(
        self,
        observables: Mapping[str, torch.Tensor],
        *,
        dt: float | torch.Tensor,
        step: int | torch.Tensor,
        state: ForcingState | None,
    ) -> tuple[dict[str, torch.Tensor], ForcingState | None]:
        """
        Return the energy source of every cell.

        Args:
            observables: The observables of the state by name. The law reads the momentum
                carrier from it.
            dt: The step size. The law ignores it.
            step: The index of the accepted step. The law ignores it.
            state: The carry of the previous step. The law has none and returns it as it
                is.

        Returns:
            The ``energy`` source of shape ``(B, 1, *spatial)``, and ``state``
            unchanged.
        """
        del dt, step
        density = self.momentum_carrier(observables)
        energy = self.rate * torch.ones_like(density)
        return {"energy": energy}, state


__all__ = ["UniformEnergyForcing"]
