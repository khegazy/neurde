# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Hold MLP, the learned stabilizer that predicts the scale with a dense network.

The model registers as ``mlp``. Each network architecture has its own file under
``learned/``, and ``collisions/plugins.py`` imports this one.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar, override

import torch
from torch import Tensor

from neurde.calculators import BaseCalculator, build_calculator
from neurde.checkpoints.site import NO_CHECKPOINTS, CheckpointSite
from neurde.config.collisions.entropic.learned.mlp import EntropicMLPCollision
from neurde.config.common.lattice import LatticeConfig
from neurde.fields import Fields
from neurde.simulation.flop_formulas import stabilizer_mlp_flops
from neurde.simulation.flops import add_simulation_flops
from neurde.solver.lbm.collisions.common.base_stabilizer import (
    LearnedStabilizer,
)
from neurde.solver.lbm.collisions.common.collision_registry import register_collision
from neurde.utils.ml.layers import DenseNet

if TYPE_CHECKING:
    from neurde.context.context import NeurdeContext
    from neurde.lattice import Lattice
    from neurde.logging import NeurdeProcessLog


@register_collision("entropic", method="mlp")
class MLP(LearnedStabilizer[EntropicMLPCollision]):
    """
    The stabilizer that predicts the scale ``alpha`` of each cell with an MLP.

    The network acts on the features of one cell at a time. When the config sets a filter,
    the network runs only where the filter is true. The other cells keep ``alpha_init``,
    which is BGK.

    Args:
        model_config: The configuration of the MLP model.
        lattice_config: The configuration of the lattice.
        lattice: The velocity set. ``None`` builds one from *lattice_config*.
        site: Where the model keeps its checkpoints. The default keeps none.
        logger: The process log of the run.
        context: The run's context.
    """

    compile_targets: ClassVar[tuple[str, ...]] = ("mlp_model",)

    supports_autocast = True

    mlp_model: DenseNet

    def __init__(
        self,
        model_config: EntropicMLPCollision,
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

        filter_cfg = cfg.filter_config
        self.inner_filter: BaseCalculator[Any] | None = None
        self.filter_cutoff: float | None = None
        if filter_cfg is not None:
            self.inner_filter = build_calculator(filter_cfg.function)
            if len(self.inner_filter.outputs()) != 1:
                raise ValueError(
                    "a stabilizer filter must evaluate to a single field, but "
                    f"{filter_cfg.function!r} emits {self.inner_filter.labels()}"
                )
            self.filter_cutoff = filter_cfg.cutoff

        self.mlp_model = DenseNet(
            cfg.layer_widths,
            cfg.activation,
            output_activation=cfg.output_activation,
            dtype=self.numeric.dtype,
            device=self.numeric.device,
            input_dim=self.input_feature_channels(),
        )

    @property
    def do_filter(self) -> bool:
        """Whether the config restricts the cells where the network runs."""
        return self.inner_filter is not None

    @override
    def filter(self, fields: Fields) -> Tensor:
        """
        Return the mask of the cells where the network runs.

        Without a filter in the config, the mask is true in every cell.

        Args:
            fields: The run's fields.

        Returns:
            A boolean tensor of shape ``(batch, 1, *grid)``. It is true where the filter
            scores at least its cutoff.
        """
        if self.inner_filter is None or self.filter_cutoff is None:
            return super().filter(fields)
        (evaluated,) = self.inner_filter.compute(fields, self).values()
        return evaluated >= self.filter_cutoff

    def predict_scale(
        self,
        fields: Fields,
        *,
        features: Tensor,
        mask: Tensor,
    ) -> None:
        """
        Write ``stability_scale`` from the MLP output of *features*, where *mask* holds.

        Args:
            fields: The run's fields. The method also adds the FLOPs of the network.
            features: The learned input, after the front end, shape
                ``(batch, channels, *grid)``.
            mask: The cells where the network runs, shape ``(batch, 1, *grid)``. It is true
                everywhere without a filter.
        """
        cfg = self.model_config
        # Channel-last layout: (B, nx, ny, C) and (B, nx, ny, 1)
        mask = torch.movedim(mask, 1, -1).to(device=self.numeric.device)
        features = torch.movedim(features, 1, -1)
        nn_dtype = self.precision.network
        features = features.to(device=self.numeric.device, dtype=nn_dtype)
        features_shape = list(features.shape)
        output_data_shape = [*features_shape[:-1], 1]

        if self.do_filter:
            # Sparse mask: run MLP only where filter is True; unmasked cells stay BGK.
            # Boolean indexing is not torch.compile-friendly, so this branch is eager.
            @torch.compiler.disable
            def filtered_forward() -> Tensor:
                flat_features = features.reshape(-1, features_shape[-1])
                flat_mask = mask.reshape(-1)

                with self.network_autocast():
                    mlp_output = self.mlp_model(flat_features[flat_mask])

                output = self.numeric.full(output_data_shape, self.chart.alpha_init)
                output.reshape(-1).masked_scatter_(
                    flat_mask, self.chart.alpha(mlp_output[:, 0])
                )
                return output

            output = filtered_forward()
        else:
            # No filter: mask is all True — flatten all grid points for the MLP.
            flat_features = features.reshape(-1, features_shape[-1])

            with self.network_autocast():
                mlp_output = self.mlp_model(flat_features)

            output = self.chart.alpha(mlp_output[:, 0]).reshape(output_data_shape)

        output = torch.movedim(output, -1, 1)
        n_samples = (
            int(mask.sum().item())
            if self.do_filter
            else features.reshape(-1, features_shape[-1]).shape[0]
        )
        widths = list(cfg.layer_widths)
        if widths and widths[0] == -1:
            widths[0] = self.input_feature_channels()
        add_simulation_flops(
            self,
            "stabilizer/mlp",
            stabilizer_mlp_flops(widths, n_samples=max(1, n_samples)),
        )
        fields.mesoscopic["stability_scale"] = output
