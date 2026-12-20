# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define MLPMethod, the ``mlp`` equilibrium method.

A ``DenseNet`` maps the input features of each cell to coefficients. A second
``DenseNet`` maps the lattice velocities to a basis. The output is the contraction of
the coefficients with the basis.

The file holds one method, as ``cnn_lambda.py`` and ``vit_lambda.py`` do. ``plugins.py``
imports it, so a new method adds a file and does not edit a switch.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

import torch
import torch.nn as nn

from neurde.config.components.learned_closure import MLPMethodConfig
from neurde.utils.ml.layers import DenseNet
from neurde.utils.tensor import get_shape

from .method import (
    EquilibriumMethod,
    renormalization_zero_inits_coeff_output,
    zero_init_linear,
)
from .registry import register_equilibrium_method

if TYPE_CHECKING:
    from neurde.context.numeric import Numeric


def compressible_dimensionless(features: torch.Tensor, n_dims: int) -> torch.Tensor:
    """
    Read the density, the velocity and the temperature as dimensionless groups.

    Args:
        features: The input features, shape ``(B, C, *spatial)``. The first ``2 + n_dims``
            channels are the density, the velocity and the temperature.
        n_dims: Number of spatial dimensions ``D``.

    Returns:
        The features of the same shape, with ``log(density)``, ``velocity /
        sqrt(temperature)`` and ``log(temperature)`` in the first channels.

    Raises:
        ValueError: If the features hold fewer than ``2 + n_dims`` channels.
    """
    if features.shape[1] < 2 + n_dims:
        raise ValueError(
            "input_transform compressible_dimensionless reads the density, the velocity "
            f"and the temperature, so it needs {2 + n_dims} channels, got "
            f"{features.shape[1]}."
        )
    density = features[:, :1]
    velocity = features[:, 1 : 1 + n_dims]
    temperature = features[:, 1 + n_dims : 2 + n_dims]
    return torch.cat(
        [
            density.log(),
            velocity / temperature.sqrt(),
            temperature.log(),
            features[:, 2 + n_dims :],
        ],
        dim=1,
    )


@register_equilibrium_method("mlp")
class MLPMethod(EquilibriumMethod[MLPMethodConfig]):
    """
    The ``mlp`` equilibrium method: a coefficient network and a basis network.

    Args:
        model_config: The method config.
        n_dims: Number of spatial dimensions. The method ignores it.
        numeric: The dtype and device of the layers.
        input_feature_channels: Number of input feature channels. The method ignores it,
            because the layer widths of *model_config* already carry the count.
    """

    model_config: MLPMethodConfig
    cell_local: ClassVar[bool] = True

    def __init__(
        self,
        model_config: MLPMethodConfig,
        n_dims: int,
        *,
        numeric: Numeric,
        input_feature_channels: int | None = None,
    ) -> None:
        super().__init__()
        del n_dims, input_feature_channels
        self.model_config = model_config
        cfg = self.model_config
        self.coeff = DenseNet(
            cfg.coeff_layers,
            cfg.activation,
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
        Zero the last coefficient layer when the renormalization needs it.

        Args:
            renormalization: Registered name of the renormalization.
        """
        if not renormalization_zero_inits_coeff_output(renormalization):
            return
        last_coeff = next(
            layer
            for layer in reversed(list(self.coeff.layers))
            if isinstance(layer, nn.Linear)
        )
        zero_init_linear(last_coeff)

    def forward(
        self, features: torch.Tensor, lattice: torch.Tensor, n_dims: int
    ) -> torch.Tensor:
        """
        Return the contraction of the cell coefficients with the lattice basis.

        Args:
            features: The input features, shape ``(B, C, *spatial)``, with ``C`` the
                number of input feature channels.
            lattice: The lattice velocities, shape ``(Q, D)``.
            n_dims: Number of spatial dimensions ``D``.

        Returns:
            The output, shape ``(B, Q, *spatial)``.
        """
        features = self._align_features(features)
        if self.model_config.input_transform == "compressible_dimensionless":
            features = compressible_dimensionless(features, n_dims)
        B, _, _, spatial_shape = get_shape(features, n_dims)
        features = features.transpose(0, 1).flatten(start_dim=1).transpose(0, 1)
        coeff = self.coeff(features)
        moments = self.basis(lattice.to(device=features.device, dtype=features.dtype))
        output = torch.einsum("bi,ni->bn", coeff, moments)
        return output.reshape(B, *spatial_shape, output.shape[-1]).movedim(-1, 1)
