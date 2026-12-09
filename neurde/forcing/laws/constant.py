# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The ``constant`` forcing law: a body force that is uniform in space and in time.

The module registers the law. One law to a file is the convention of ``forcing/laws/``,
and ``plugins.py`` imports each file so that the registry knows its ``forcing_term``
type.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, ClassVar

import torch

from neurde.config.components.forcing import ConstantForcingTermConfig
from neurde.forcing.law import ForcingLaw, ForcingState
from neurde.forcing.registry import register_forcing

if TYPE_CHECKING:
    from neurde.context.context import NeurdeContext
    from neurde.physics_schemes.base.physics import BasePhysics


@register_forcing("constant")
class ConstantForcing(ForcingLaw[ConstantForcingTermConfig]):
    """
    A constant acceleration ``force`` applied in every cell.

    ``calculate_sources`` returns ``{momentum: carrier * force}`` of shape
    ``(B, D, *spatial)``. That is the force density of a uniform body force per unit
    mass. A quiescent periodic fluid under it gains ``force`` of velocity per unit time.

    Args:
        context: The context of the run.
        physics: The physics of the run.
        config: The ``constant`` config. Its ``force`` has one component for each
            spatial axis, in the active solver time frame.

    Raises:
        ValueError: If ``config.force`` does not have one component for each spatial
            axis.

    Attributes:
        preserves_isotropy: ``False``, because a force along one axis is not isotropic.
        force: The acceleration, of shape ``(1, D, 1, ...)`` with one ``1`` for each
            spatial axis. It is a buffer that a checkpoint leaves out.

    References:
        - [@Guo2002a]: the Guo forcing.
    """

    preserves_isotropy: ClassVar[bool] = False
    force: torch.Tensor

    def __init__(
        self,
        context: NeurdeContext,
        physics: BasePhysics[Any],
        config: ConstantForcingTermConfig,
    ) -> None:
        super().__init__(context, physics, config)
        force = self.numeric.tensor(config.force)
        dimension = self.context.grid.D
        if force.numel() != dimension:
            raise ValueError(
                f"constant forcing needs {dimension} force components, "
                f"got {force.numel()}."
            )
        self.register_buffer(
            "force", force.reshape(1, dimension, *([1] * dimension)), persistent=False
        )

    def calculate_sources(
        self,
        observables: Mapping[str, torch.Tensor],
        *,
        dt: float | torch.Tensor,
        step: int | torch.Tensor,
        state: ForcingState | None,
    ) -> tuple[dict[str, torch.Tensor], ForcingState | None]:
        """
        Return the force density of the uniform acceleration.

        Args:
            observables: The observables of the state by name. The law reads the momentum
                carrier from it.
            dt: The step size. The law ignores it.
            step: The index of the accepted step. The law ignores it.
            state: The carry of the previous step. The law has none and returns it as it
                is.

        Returns:
            The ``momentum`` source of shape ``(B, D, *spatial)``, and ``state``
            unchanged.
        """
        del dt, step
        carrier = self.momentum_carrier(observables)
        return {"momentum": carrier * self.force}, state


__all__ = ["ConstantForcing"]
