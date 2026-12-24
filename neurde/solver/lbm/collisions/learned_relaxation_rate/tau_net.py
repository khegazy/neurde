# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
TauNet: a learned viscosity ratio, whose relaxation time gives the rate ``1 / tau``.

The relaxation time is ``tau = 1/2 + (tau_0 - 1/2) exp(net)``.

The file holds ``TauNet``, registered as ``("learned_relaxation_rate", "tau_net")``. Each
realization of the learned relaxation rate has its own file.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar, override

import torch

from neurde.checkpoints.site import NO_CHECKPOINTS, CheckpointSite
from neurde.config.collisions.learned_relaxation_rate.tau_net import TauNetCollision
from neurde.config.common.lattice import LatticeConfig
from neurde.fields import Fields
from neurde.solver.lbm.collisions.common.collision_registry import register_collision
from neurde.solver.lbm.collisions.learned_relaxation_rate.learned_relaxation_rate import (
    LearnedRelaxationRate,
)
from neurde.solver.lbm.subgrid.effective_viscosity.base_effective_viscosity import (
    tau_of_viscosity_ratio,
)
from neurde.utils.ml.layers import ConvNet

if TYPE_CHECKING:
    from collections.abc import Mapping

    from neurde.context.context import NeurdeContext
    from neurde.lattice import Lattice
    from neurde.logging import NeurdeProcessLog


@register_collision("learned_relaxation_rate", method="tau_net")
class TauNet(LearnedRelaxationRate[TauNetCollision]):
    """
    The rate of each cell from a viscosity ratio that a convolution predicts.

    The convolution is over the cell's features (the porosity of a homogenized medium, a
    flow state, and others). The collision starts at the physical rate ``1 / tau``,
    because the last layer is zero. It keeps the effective ``tau > 1/2``, so the rate in
    ``(0, 2)``, by construction.

    A ``kernel_size`` above 1 reads the features of neighbouring cells, which a decomposed
    domain does not exchange. Use 1 there.

    Args:
        config: The network's settings.
        context: The context of the run.
        logger: The process log of the run.
        lattices: The velocity sets of the populations, by label.
        lattice_config: The configuration of the lattice, which the checkpoints record.
        site: Where the collision keeps its checkpoints. The default keeps none.
    """

    accepts_filter: ClassVar[bool] = False
    """The convolution reads the neighbours of a cell, so it refuses a filter."""

    compile_targets: ClassVar[tuple[str, ...]] = ("conv_model",)

    supports_autocast = True

    def __init__(
        self,
        config: TauNetCollision,
        *,
        context: NeurdeContext,
        logger: NeurdeProcessLog,
        lattices: Mapping[str, Lattice] | None = None,
        lattice_config: LatticeConfig,
        site: CheckpointSite = NO_CHECKPOINTS,
    ) -> None:
        super().__init__(
            config,
            context=context,
            logger=logger,
            lattices=lattices,
            lattice_config=lattice_config,
            site=site,
        )
        self.conv_model = ConvNet(
            config.layer_widths,
            config.kernel_size,
            config.activation,
            N_dims=self.context.grid.D,
            dtype=self.numeric.dtype,
            device=self.numeric.device,
            input_dim=self.input_feature_channels(),
        )
        # net == 0 is tau_0: the collision learns a departure from the physics.
        last = next(
            m
            for m in reversed(self.conv_model.layers)
            if isinstance(m, (torch.nn.Conv1d, torch.nn.Conv2d, torch.nn.Conv3d))
        )
        for parameter in last.parameters():
            torch.nn.init.zeros_(parameter)

    @override
    def predict_rate(self, fields: Fields, *, features: torch.Tensor) -> None:
        """
        Write ``learned_rate = 1 / tau_of_viscosity_ratio(time_scale, ratio)``.

        ``ratio`` is ``exp(clamp(net))``, the net's output clamped at ``log_clamp``.
        ``time_scale`` is the ``tau`` that the closures and the floor left, and stays as
        it is.

        Args:
            fields: The run's fields.
            features: The learned input, after the front end.
        """
        features = features.to(dtype=self.precision.network)
        with self.network_autocast():
            raw = self.conv_model(features)
        clamp = self.config.log_clamp
        ratio = raw.to(dtype=self.numeric.dtype).clamp(-clamp, clamp).exp()
        fields.mesoscopic["learned_rate"] = 1.0 / tau_of_viscosity_ratio(
            fields.mesoscopic["time_scale"], ratio
        )
