# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
A learned viscosity ratio: ``tau = 1/2 + (tau_0 - 1/2) exp(net(features))``.

The file holds ``TauNetNetwork``, the network, and ``TauNet``, the closure that holds it.
``TauNet`` registers as ``tau_net``. Each closure has its own file, like ``bruggeman``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar, override

import torch

from neurde.checkpoints.site import NO_CHECKPOINTS, CheckpointSite
from neurde.config.common.lattice import LatticeConfig
from neurde.config.components.subgrid import TauNetEffectiveViscosity
from neurde.fields import Fields
from neurde.fields.variables.spec import VariableSpec
from neurde.solver.base.input_spec import with_resolved_observables
from neurde.solver.lbm.collisions.common.base_stabilizer import (
    LearnedStabilizer,
)
from neurde.solver.lbm.subgrid.effective_viscosity.base_effective_viscosity import (
    ClosureContext,
    EffectiveViscosity,
    tau_of_viscosity_ratio,
)
from neurde.solver.lbm.subgrid.effective_viscosity.registry import (
    register_effective_viscosity,
)
from neurde.utils.ml.layers import ConvNet

if TYPE_CHECKING:
    from neurde.context.context import NeurdeContext
    from neurde.lattice import Lattice
    from neurde.logging import NeurdeProcessLog


class TauNetNetwork(LearnedStabilizer[TauNetEffectiveViscosity]):
    """
    The network of :class:`TauNet`: the viscosity ratio of each cell from a convolution.

    The convolution is over the cell's features (the porosity of a homogenized medium, a
    flow state, and others). The closure starts at the physical relaxation time, because
    the last layer is zero. It keeps ``tau > 1/2`` by construction.

    The network is built on the machinery of a learned stabilizer (the input spec, the
    feature front end, the checkpoints). It writes the relaxation time and no scale. It is a
    model of the effective viscosity that nothing yet trains, whose own base is open.

    A ``kernel_size`` above 1 reads the features of neighbouring cells, which a decomposed
    domain does not exchange. Use 1 there.

    Args:
        model_config: The network's settings.
        lattice_config: The lattice configuration of the case.
        lattice: The lattice of the solver. None means the network builds one from
            *lattice_config*.
        site: Where the network keeps its checkpoints. The default keeps none.
        logger: The process log of the run.
        context: The context of the run.
    """

    compile_targets: ClassVar[tuple[str, ...]] = ("conv_model",)

    supports_autocast = True

    def __init__(
        self,
        model_config: TauNetEffectiveViscosity,
        lattice_config: LatticeConfig,
        lattice: Lattice | None = None,
        site: CheckpointSite = NO_CHECKPOINTS,
        *,
        logger: NeurdeProcessLog,
        context: NeurdeContext,
    ) -> None:
        super().__init__(
            model_config=model_config,
            lattice_config=lattice_config,
            lattice=lattice,
            site=site,
            logger=logger,
            context=context,
        )
        cfg = self.model_config
        self.conv_model = ConvNet(
            cfg.layer_widths,
            cfg.kernel_size,
            cfg.activation,
            N_dims=self.context.grid.D,
            dtype=self.numeric.dtype,
            device=self.numeric.device,
            input_dim=self.input_feature_channels(),
        )
        # net == 0 is tau_0: the closure learns a departure from the physics.
        last = next(
            m
            for m in reversed(self.conv_model.layers)
            if isinstance(m, (torch.nn.Conv1d, torch.nn.Conv2d, torch.nn.Conv3d))
        )
        for parameter in last.parameters():
            torch.nn.init.zeros_(parameter)

    @classmethod
    @override
    def variables(cls, D: int) -> tuple[VariableSpec, ...]:
        """Declare no variable: the network rewrites the solver's ``time_scale``."""
        del D
        return ()

    @override
    def predict_scale(
        self,
        fields: Fields,
        *,
        features: torch.Tensor,
        mask: torch.Tensor,
        **kwargs: object,
    ) -> None:
        del mask, kwargs
        features = features.to(dtype=self.precision.network)
        with self.network_autocast():
            raw = self.conv_model(features)
        clamp = self.model_config.log_clamp
        ratio = raw.to(dtype=self.numeric.dtype).clamp(-clamp, clamp).exp()
        fields.mesoscopic["time_scale"] = tau_of_viscosity_ratio(
            fields.mesoscopic["time_scale"], ratio
        )


@register_effective_viscosity("tau_net")
class TauNet(EffectiveViscosity[TauNetEffectiveViscosity]):
    """
    A learned effective viscosity: the closure of the Brinkman term as a network.

    The network reads the cell's features. The closure holds a :class:`TauNetNetwork`.

    Args:
        config: The network's settings.
        ctx: What the closure is built from.
    """

    def __init__(self, config: TauNetEffectiveViscosity, ctx: ClosureContext) -> None:
        super().__init__(config, ctx)
        self.network = TauNetNetwork(
            model_config=with_resolved_observables(
                config, ctx.context.core_observables
            ),
            lattice_config=ctx.lattice_config,
            lattice=ctx.lattice,
            site=ctx.site,
            logger=ctx.logger,
            context=ctx.context,
        ).to(ctx.device)
        self.reads = self.network.reads

    @property
    @override
    def learned(self) -> TauNetNetwork:
        return self.network

    @override
    def forward(
        self, fields: Fields, *, dist_label: str, time_scale: torch.Tensor
    ) -> torch.Tensor:
        del dist_label
        fields.mesoscopic["time_scale"] = time_scale
        self.network(fields)
        return fields.mesoscopic["time_scale"]
