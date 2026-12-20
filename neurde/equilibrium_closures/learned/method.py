# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define EquilibriumMethod, the base of the learned equilibrium networks.

The file also holds the helpers that start a method's output at zero for the
renormalizations that need it. The methods ``mlp``, ``cnn_lambda``, ``vit_lambda`` and
``mhd_g_methods`` subclass the base.

The file is separate so that each method module imports the base without importing the
others.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, ClassVar

import torch
from torch import nn

if TYPE_CHECKING:
    from neurde.config.components.learned_closure import MethodConfigBase

_ZERO_INIT_COEFF_RENORMALIZATIONS = frozenset(
    {
        "exponential",
        "density_exponential",
        "density_weighted_exponential",
        "energy_softmax",
        "energy_softmax_flux_correction",
        "linear_mass_correction",
        "softmax_mass",
        "weighted_exponential",
        "softmax_momentum_correction",
    }
)


def renormalization_zero_inits_coeff_output(renormalization: str) -> bool:
    """
    Tell whether a renormalization needs the method output to start at zero.

    ``raw_output`` must start at zero before a positive renormalization. These are
    ``exponential``, ``density_exponential``, ``density_weighted_exponential``,
    ``energy_softmax``, ``energy_softmax_flux_correction``, ``linear_mass_correction``,
    ``softmax_mass``, ``weighted_exponential`` and ``softmax_momentum_correction``.

    Args:
        renormalization: Registered name of the renormalization.

    Returns:
        True when the name is one of those listed above.
    """
    return renormalization in _ZERO_INIT_COEFF_RENORMALIZATIONS


def zero_init_linear(linear: nn.Linear) -> None:
    """
    Set the weight and the bias of a linear layer to zero.

    Args:
        linear: The layer. The function changes it in place.
    """
    nn.init.zeros_(linear.weight)
    nn.init.zeros_(linear.bias)


class EquilibriumMethod[ConfigT: MethodConfigBase](nn.Module, ABC):
    """
    The abstract network from input features to lattice-space outputs.

    ``LearnedEquilibrium`` runs a method before the renormalization. A subclass
    implements ``forward``.

    Attributes:
        cell_local: Whether the output of a cell is a function of the features of that
            cell alone. A network that reads neighbours, as a convolution or an
            attention layer does, sets it to ``False``. So does one that reads
            statistics of the batch. The equilibrium of a cell-local method can be
            asked for a set of cells without being asked for the grid.
    """

    cell_local: ClassVar[bool] = False

    def _align_features(self, features: torch.Tensor) -> torch.Tensor:
        """Move *features* to the device and dtype of the method's parameters."""
        reference = next(self.parameters(), None)
        if reference is None:
            reference = next(self.buffers(), None)
        if reference is None:
            return features
        return features.to(device=reference.device, dtype=reference.dtype)

    @abstractmethod
    def forward(
        self,
        features: torch.Tensor,
        lattice: torch.Tensor,
        n_dims: int,
    ) -> torch.Tensor:
        """
        Return the unconstrained lattice-space output of the network.

        Args:
            features: The input features, shape ``(B, C, *spatial)``, with ``C`` the
                number of input feature channels.
            lattice: The lattice velocities, shape ``(Q, D)``.
            n_dims: Number of spatial dimensions ``D``.

        Returns:
            The output, shape ``(B, Q, *spatial)``. The vector output layout of the MHD
            ``Gmag`` methods is ``(B, 2, Q, *spatial)``.
        """

    def initialize_for_renormalization(self, renormalization: str) -> None:
        """
        Prepare the initial weights for a renormalization.

        The base method does nothing. A subclass overrides it when its output must start
        at zero.

        Args:
            renormalization: Registered name of the renormalization.
        """

    def arm(self, dtype: torch.dtype) -> None:
        """
        Hold the network in a dtype.

        A method that builds a layer lazily from its own dtype takes the new dtype.

        Args:
            dtype: The dtype of the network.
        """
        self.to(dtype=dtype)
