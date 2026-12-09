# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define CNNLambdaMethod, the ``cnn_lambda`` equilibrium method.

A ``ConvNet`` maps the input fields to coefficients in each cell. A ``DenseNet`` maps
the lattice velocities to a basis. The output is the contraction of the coefficients
with the basis.

The file holds one method, as ``mlp.py`` and ``vit_lambda.py`` do. ``plugins.py``
imports it, so a new method adds a file and does not edit a switch.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import nn

from neurde.config.components.learned_closure import CNNLambdaMethodConfig
from neurde.utils.ml.layers import ConvNet, DenseNet

from .method import (
    EquilibriumMethod,
    renormalization_zero_inits_coeff_output,
)
from .registry import register_equilibrium_method

if TYPE_CHECKING:
    from neurde.context.numeric import Numeric


@register_equilibrium_method("cnn_lambda")
class CNNLambdaMethod(EquilibriumMethod[CNNLambdaMethodConfig]):
    """
    The ``cnn_lambda`` method: convolutional coefficients and a dense basis.

    Args:
        model_config: The method config.
        n_dims: Number of spatial dimensions. It sets the dimension of the convolutions.
        numeric: The dtype and device of the layers.
        input_feature_channels: Number of input feature channels. The method ignores it,
            because the layer widths of *model_config* already carry the count.
    """

    model_config: CNNLambdaMethodConfig

    def __init__(
        self,
        model_config: CNNLambdaMethodConfig,
        n_dims: int,
        *,
        numeric: Numeric,
        input_feature_channels: int | None = None,
    ) -> None:
        super().__init__()
        del input_feature_channels
        self.model_config = model_config
        cfg = self.model_config
        self.n_dims = n_dims

        self.lambda_net = ConvNet(
            layers=cfg.coeff_conv_layers,
            kernels=cfg.coeff_kernels,
            activation=cfg.activation,
            N_dims=n_dims,
            dtype=numeric.dtype,
            device=numeric.device,
        )
        self.basis = DenseNet(
            cfg.basis_layers,
            cfg.activation,
            dtype=numeric.dtype,
            device=numeric.device,
        )

    def initialize_for_renormalization(self, renormalization: str) -> None:
        """
        Zero the last convolution when the renormalization needs it.

        Args:
            renormalization: Registered name of the renormalization.
        """
        if not renormalization_zero_inits_coeff_output(renormalization):
            return
        last_conv = next(
            layer
            for layer in reversed(self.lambda_net.layers)
            if isinstance(layer, nn.Conv1d | nn.Conv2d | nn.Conv3d)
        )
        nn.init.zeros_(last_conv.weight)
        if last_conv.bias is not None:
            nn.init.zeros_(last_conv.bias)

    def forward(
        self, features: torch.Tensor, lattice: torch.Tensor, n_dims: int
    ) -> torch.Tensor:
        """
        Return the contraction of the coefficient map with the lattice basis.

        Args:
            features: The input features, shape ``(B, C, *spatial)``, with ``C`` the
                number of input feature channels.
            lattice: The lattice velocities, shape ``(Q, D)``.
            n_dims: Number of spatial dimensions ``D``.

        Returns:
            The output, shape ``(B, Q, *spatial)``.
        """
        features = self._align_features(features)
        B = features.shape[0]
        Ds = tuple(features.shape[i] for i in range(-n_dims, 0))

        coeff_map = self.lambda_net(features)  # [B, p, *Ds]
        p = coeff_map.shape[1]
        coeff = coeff_map.movedim(1, -1).reshape(-1, p)  # [Npts, p]

        moments = self.basis(lattice.to(device=features.device, dtype=features.dtype))
        eta = torch.einsum("np,qp->nq", coeff, moments)
        return eta.reshape(B, *Ds, eta.shape[-1]).movedim(-1, 1)
