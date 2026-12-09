# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The patch embedding of a vision transformer.

The learned entropic collision that builds a vision transformer imports it. It sits in
``neurde.utils.ml`` beside the swin and unet blocks as a network building block.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor


class PatchEmbed(nn.Module):
    """
    A patch embedding of an image.

    The module splits the image into patches and projects each patch to a vector.

    Args:
        in_ch: The number of input channels. It is at least 1.
        embed_dim: The length of the vector of each patch.
        patch_size: The side of a square patch, in pixels. It is also the stride.
        dtype: The dtype of the parameters.
        device: The device of the parameters.

    Raises:
        ValueError: If *in_ch* is below 1.
    """

    patch_size: int
    proj: nn.Conv2d

    def __init__(
        self,
        in_ch: int,
        embed_dim: int,
        patch_size: int,
        *,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        super().__init__()
        self.patch_size = patch_size
        if in_ch < 1:
            raise ValueError(f"PatchEmbed in_ch must be >= 1, got {in_ch}")
        self.proj = nn.Conv2d(
            in_ch,
            embed_dim,
            kernel_size=patch_size,
            stride=patch_size,
            dtype=dtype,
            device=device,
        )

    def forward(self, x: Tensor) -> tuple[Tensor, tuple[int, int]]:
        """
        Embed the patches of an image.

        Args:
            x: The image, shape ``(B, in_ch, H, W)``.

        Returns:
            The pair of the embeddings, shape ``(B, N_patches, embed_dim)``, and the
            patch grid ``(H, W)``, which is the image size divided by ``patch_size``.
        """
        x = self.proj(x)  # (B, embed_dim, H/patch_size, W/patch_size)
        H, W = x.shape[2:]
        x = x.flatten(2).transpose(1, 2)  # (B, N_patches, embed_dim)
        return x, (H, W)
