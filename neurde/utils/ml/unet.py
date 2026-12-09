# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The convolution blocks of a U-Net, for 1, 2 or 3 spatial dimensions.

The learned entropic collision that builds a U-Net imports the block. It sits in
``neurde.utils.ml`` beside the swin and vit blocks as a network building block.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor
from torch.nn.functional import relu

ConvNd = type[nn.Conv1d] | type[nn.Conv2d] | type[nn.Conv3d]
ConvTransposeNd = (
    type[nn.ConvTranspose1d] | type[nn.ConvTranspose2d] | type[nn.ConvTranspose3d]
)
BatchNormNd = type[nn.BatchNorm1d] | type[nn.BatchNorm2d] | type[nn.BatchNorm3d]
AvgPoolNd = type[nn.AvgPool1d] | type[nn.AvgPool2d] | type[nn.AvgPool3d]


def get_conv_classes(
    N_dims: int,
) -> tuple[ConvNd, ConvTransposeNd, BatchNormNd, AvgPoolNd]:
    """
    Return the layer classes for a number of spatial dimensions.

    Args:
        N_dims: The number of spatial dimensions, 1, 2 or 3.

    Returns:
        The tuple of the convolution, transposed convolution, batch norm and average
        pooling classes.

    Raises:
        ValueError: If *N_dims* is not 1, 2 or 3.
    """
    if N_dims == 1:
        return nn.Conv1d, nn.ConvTranspose1d, nn.BatchNorm1d, nn.AvgPool1d
    if N_dims == 2:
        return nn.Conv2d, nn.ConvTranspose2d, nn.BatchNorm2d, nn.AvgPool2d
    if N_dims == 3:
        return nn.Conv3d, nn.ConvTranspose3d, nn.BatchNorm3d, nn.AvgPool3d
    raise ValueError(f"Unsupported N_dims: {N_dims}")


class UNetBlock(nn.Module):
    """
    Two 3-wide convolutions, each followed by an optional batch norm and a ReLU.

    The padding keeps the spatial size. An *N_dims* that is not 1, 2 or 3 raises the
    ``ValueError`` of :func:`get_conv_classes`.

    Args:
        in_ch: The number of input channels. It is at least 1.
        out_ch: The number of output channels.
        N_dims: The number of spatial dimensions, 1, 2 or 3.
        device: The device of the parameters.
        dtype: The dtype of the parameters.
        use_batch_norm: If true, a batch norm follows each convolution. Default true.

    Raises:
        ValueError: If *in_ch* is below 1.
    """

    conv1: nn.Module
    conv2: nn.Module
    bn1: nn.Module | None
    bn2: nn.Module | None
    use_batch_norm: bool

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        N_dims: int,
        device: torch.device,
        dtype: torch.dtype,
        *,
        use_batch_norm: bool = True,
    ) -> None:
        super().__init__()
        conv_cls, _, bn_cls, _ = get_conv_classes(N_dims)
        if in_ch < 1:
            raise ValueError(f"UNetBlock in_ch must be >= 1, got {in_ch}")
        self.use_batch_norm = use_batch_norm
        self.conv1 = conv_cls(in_ch, out_ch, 3, padding=1, device=device, dtype=dtype)
        self.conv2 = conv_cls(out_ch, out_ch, 3, padding=1, device=device, dtype=dtype)
        if self.use_batch_norm:
            self.bn1 = bn_cls(out_ch, device=device, dtype=dtype)
            self.bn2 = bn_cls(out_ch, device=device, dtype=dtype)
        else:
            self.bn1 = None
            self.bn2 = None

    def forward(self, x: Tensor) -> Tensor:
        """
        Apply the two convolutions.

        Args:
            x: The input, shape ``(B, in_ch, *spatial)``.

        Returns:
            The output, shape ``(B, out_ch, *spatial)``.
        """
        x = self.conv1(x)
        if self.bn1 is not None:
            x = self.bn1(x)
        x = relu(x)
        x = self.conv2(x)
        if self.bn2 is not None:
            x = self.bn2(x)
        x = relu(x)
        return x
