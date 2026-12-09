# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define ViTLambdaMethod, the ``vit_lambda`` method, and its transformer parts.

The parts are an N-dimensional patch embedding and a norm-free transformer encoder.
Helpers pad the features and fold the tokens back to a coefficient map. The method
contracts the coefficients with a basis of the lattice velocities.

The file holds one method, as ``mlp.py`` and ``cnn_lambda.py`` do. Only
``ViTLambdaMethod`` uses the transformer classes. They stay out of the lighter methods.
``plugins.py`` imports the file.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import TYPE_CHECKING, override

import torch
import torch.nn.functional as F  # noqa: N812
from torch import nn

from neurde.config.components.learned_closure import ViTLambdaMethodConfig
from neurde.utils.ml.layers import DenseNet, normalize_patch_size

from .method import (
    EquilibriumMethod,
    renormalization_zero_inits_coeff_output,
    zero_init_linear,
)
from .registry import register_equilibrium_method

if TYPE_CHECKING:
    from neurde.context.numeric import Numeric

PATCH_CONVOLUTIONS: dict[int, Callable[..., nn.Module]] = {
    1: nn.Conv1d,
    2: nn.Conv2d,
    3: nn.Conv3d,
}
"""The strided convolution that embeds a patch, by the number of spatial dimensions."""


class PatchEmbedNd(nn.Module):
    """
    A patch embedding of a 1D, 2D or 3D field with explicit input channels.

    A strided convolution embeds each patch.

    Args:
        n_dims: Number of spatial dimensions, 1, 2 or 3.
        in_channels: Number of input channels. At least 1.
        embed_dim: Width of the embedding of a patch.
        patch_size: Patch extent. One integer applies to every axis, a sequence gives
            one extent per axis.
        dtype: The dtype of the convolution.
        device: The device of the convolution.

    Raises:
        ValueError: If *n_dims* is not 1, 2 or 3, or *in_channels* is less than 1.
    """

    def __init__(
        self,
        n_dims: int,
        in_channels: int,
        embed_dim: int,
        patch_size: int | list[int] | tuple[int, ...],
        *,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        super().__init__()
        if n_dims not in (1, 2, 3):
            raise ValueError(f"PatchEmbedNd supports 1-3 spatial dims, got {n_dims}.")
        if in_channels < 1:
            raise ValueError(
                f"PatchEmbedNd in_channels must be >= 1, got {in_channels}"
            )
        self.n_dims = n_dims
        self.in_channels = in_channels
        self.patch_size = normalize_patch_size(patch_size, n_dims)
        self.proj = PATCH_CONVOLUTIONS[n_dims](
            self.in_channels,
            embed_dim,
            kernel_size=self.patch_size,
            stride=self.patch_size,
            device=device,
            dtype=dtype,
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, tuple[int, ...]]:
        """
        Embed the patches of a field.

        Args:
            x: The field, shape ``(B, in_channels, *spatial)``.

        Returns:
            The tokens, shape ``(B, N, E)``, with ``N`` the number of patches and ``E``
            the embedding width, and the number of patches along each spatial axis.
        """
        x = self.proj(x)  # [B, E, *patch_grid]
        # Use plain int from shape (not tensor scalars) for compile-friendly code paths.
        patch_grid = tuple(x.shape[i] for i in range(2, x.dim()))
        x = x.flatten(2).transpose(1, 2)  # [B, N, E]
        return x, patch_grid


def _fold_coeff_tokens(
    x: torch.Tensor,
    B: int,
    n_coeff: int,
    n_dims: int,
    patch_grid: tuple[int, ...],
    patch_size: tuple[int, ...],
) -> torch.Tensor:
    """
    Fold the transformer tokens into a coefficient map.

    The patch token order matches ``nn.ConvNd``: the last spatial index varies fastest.

    Args:
        x: The transformer output, shape ``(B, N, n_coeff * prod(patch_size))``.
        B: Batch size.
        n_coeff: Number of coefficients per cell.
        n_dims: Number of spatial dimensions.
        patch_grid: Number of patches along each spatial axis.
        patch_size: Patch extent along each spatial axis.

    Returns:
        The coefficient map, shape ``(B, n_coeff, *spatial)``.

    Raises:
        RuntimeError: If the shape of *x* does not match the other arguments.
    """
    ps = patch_size
    prod_ps = math.prod(ps)
    expected_n = math.prod(patch_grid)
    if x.shape[0] != B or x.shape[1] != expected_n or x.shape[2] != n_coeff * prod_ps:
        raise RuntimeError(
            f"fold_coeff_tokens shape mismatch: x={tuple(x.shape)}, "
            f"B={B}, N={expected_n}, n_coeff*prod_ps={n_coeff * prod_ps}."
        )

    # [B, P0, P1, ..., P_{d-1}, n_coeff, ps0, ps1, ...]
    shape = (B,) + patch_grid + (n_coeff,) + ps
    x = x.view(*shape)

    # [B, n_coeff, P0, ps0, P1, ps1, ...] -> flatten pairs
    perm = [0, n_dims + 1]
    for i in range(n_dims):
        perm.append(1 + i)
        perm.append(n_dims + 2 + i)
    x = x.permute(*perm).contiguous()

    spatial = tuple(patch_grid[i] * ps[i] for i in range(n_dims))
    return x.view(B, n_coeff, *spatial)


def _end_pad_amounts(
    spatial_dims: tuple[int, ...], patch_size: tuple[int, ...]
) -> tuple[int, ...]:
    """Return the trailing pad per axis that makes each size divisible by the patch."""
    return tuple((-s % ps) % ps for s, ps in zip(spatial_dims, patch_size, strict=True))


def _pad_features_trailing(
    features: torch.Tensor, n_dims: int, pad_end: tuple[int, ...]
) -> torch.Tensor:
    """Zero-pad the trailing edge of each of the last ``n_dims`` axes."""
    if all(p == 0 for p in pad_end):
        return features
    pad_spec: list[int] = []
    for pe in reversed(pad_end):
        pad_spec.extend([0, pe])
    return F.pad(features, pad_spec, mode="constant", value=0)


def _crop_coeff_map(
    coeff_map: torch.Tensor, n_dims: int, target_spatial: tuple[int, ...]
) -> torch.Tensor:
    """Crop a ``(B, p, *padded_spatial)`` coefficient map to *target_spatial*."""
    slc = (slice(None), slice(None)) + tuple(
        slice(0, target_spatial[i]) for i in range(n_dims)
    )
    return coeff_map[slc]


class NormFreeTransformerBlock(nn.Module):
    """
    A residual attention and feed-forward block without feature normalization.

    Args:
        embed_dim: Width of a token.
        num_heads: Number of attention heads.
        mlp_dim: Hidden width of the feed-forward network.
        dropout: Dropout probability of the attention and the feed-forward network.
        dtype: The dtype of the layers.
        device: The device of the layers.
    """

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        mlp_dim: int,
        dropout: float,
        *,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        super().__init__()
        self.attn = nn.MultiheadAttention(
            embed_dim,
            num_heads,
            dropout=dropout,
            batch_first=True,
            dtype=dtype,
            device=device,
        )
        self.ff = nn.Sequential(
            nn.Linear(embed_dim, mlp_dim, dtype=dtype, device=device),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_dim, embed_dim, dtype=dtype, device=device),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply attention, then the feed-forward network, each with a residual connection.

        Args:
            x: The tokens, shape ``(B, N, E)``.

        Returns:
            The tokens, same shape as *x*.
        """
        attn_out, _ = self.attn(x, x, x, need_weights=False)
        x = x + attn_out
        return x + self.ff(x)


class NormFreeTransformerEncoder(nn.Module):
    """
    A stack of norm-free transformer blocks.

    Args:
        embed_dim: Width of a token.
        depth: Number of blocks.
        num_heads: Number of attention heads of each block.
        mlp_dim: Hidden width of the feed-forward network of each block.
        dropout: Dropout probability of each block.
        dtype: The dtype of the layers.
        device: The device of the layers.
    """

    def __init__(
        self,
        embed_dim: int,
        depth: int,
        num_heads: int,
        mlp_dim: int,
        dropout: float,
        *,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [
                NormFreeTransformerBlock(
                    embed_dim,
                    num_heads,
                    mlp_dim,
                    dropout,
                    dtype=dtype,
                    device=device,
                )
                for _ in range(depth)
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply the blocks in order.

        Args:
            x: The tokens, shape ``(B, N, E)``.

        Returns:
            The tokens, same shape as *x*.
        """
        for layer in self.layers:
            x = layer(x)
        return x


@register_equilibrium_method("vit_lambda")
class ViTLambdaMethod(EquilibriumMethod[ViTLambdaMethodConfig]):
    """
    The ``vit_lambda`` method: transformer coefficients and a dense basis.

    The patch embedding sets the number of input channels. *input_feature_channels* wins
    over ``in_channels`` of *model_config*, and the value ``-1`` there means that the
    caller gives it.

    Args:
        model_config: The method config.
        n_dims: Number of spatial dimensions, 1, 2 or 3.
        numeric: The dtype and device of the layers.
        input_feature_channels: Number of input feature channels. ``None`` selects
            ``model_config.in_channels``.

    Raises:
        ValueError: If *n_dims* is not 1, 2 or 3, or if neither *input_feature_channels*
            nor ``model_config.in_channels`` gives the channel count.
    """

    model_config: ViTLambdaMethodConfig

    def __init__(
        self,
        model_config: ViTLambdaMethodConfig,
        n_dims: int,
        *,
        numeric: Numeric,
        input_feature_channels: int | None = None,
    ) -> None:
        super().__init__()
        self.model_config = model_config
        cfg = self.model_config
        self.n_dims = n_dims
        self.dtype = numeric.dtype

        if n_dims not in (1, 2, 3):
            raise ValueError(
                f"vit_lambda supports 1-3 spatial dimensions, got {n_dims}."
            )

        self.patch_size_cfg = cfg.patch_size
        self.patch_size = normalize_patch_size(self.patch_size_cfg, n_dims)
        self.embed_dim = cfg.embed_dim
        self.depth = cfg.depth
        self.num_heads = cfg.num_heads
        self.mlp_dim = cfg.mlp_dim
        self.dropout = cfg.dropout

        self.n_coeff = cfg.basis_layers[-1]
        self.tokens_per_patch = math.prod(self.patch_size)

        configured_in_channels = cfg.in_channels
        if input_feature_channels is not None:
            in_channels = input_feature_channels
        elif configured_in_channels != -1:
            in_channels = configured_in_channels
        else:
            raise ValueError(
                "vit_lambda requires input_feature_channels from LearnedEquilibrium "
                "or an explicit method.in_channels value"
            )

        self.patch_embed = PatchEmbedNd(
            n_dims,
            in_channels,
            self.embed_dim,
            self.patch_size_cfg,
            dtype=self.dtype,
            device=numeric.device,
        )
        self.pos_embed = None

        self.transformer = NormFreeTransformerEncoder(
            self.embed_dim,
            self.depth,
            self.num_heads,
            self.mlp_dim,
            self.dropout,
            dtype=self.dtype,
            device=numeric.device,
        )
        self.coeff_head = nn.Linear(
            self.embed_dim,
            self.n_coeff * self.tokens_per_patch,
            dtype=self.dtype,
            device=numeric.device,
        )

        self.basis = DenseNet(
            cfg.basis_layers,
            cfg.activation,
            dtype=self.dtype,
            device=numeric.device,
        )

        # If False, require spatial sizes divisible by patch_size (no pad/crop).
        self.pad_to_patch_multiple = cfg.pad_to_patch_multiple

    def initialize_for_renormalization(self, renormalization: str) -> None:
        """
        Zero the coefficient head when the renormalization needs it.

        Args:
            renormalization: Registered name of the renormalization.
        """
        if not renormalization_zero_inits_coeff_output(renormalization):
            return
        zero_init_linear(self.coeff_head)

    @override
    def arm(self, dtype: torch.dtype) -> None:
        """
        Hold the network in a dtype and remember it for the position embedding.

        Args:
            dtype: The dtype of the network.
        """
        super().arm(dtype)
        self.dtype = dtype

    def _get_pos_embed(self, num_patches: int, device: torch.device) -> torch.Tensor:
        """Return the position embedding, built for *num_patches* when it is new."""
        if self.pos_embed is None or self.pos_embed.shape[1] != num_patches:
            self.pos_embed = nn.Parameter(
                torch.zeros(
                    1, num_patches, self.embed_dim, device=device, dtype=self.dtype
                )
            )
            nn.init.trunc_normal_(self.pos_embed, std=0.02)
        return self.pos_embed

    def forward(
        self, features: torch.Tensor, lattice: torch.Tensor, n_dims: int
    ) -> torch.Tensor:
        """
        Return the contraction of the transformer coefficient map with the basis.

        When ``pad_to_patch_multiple`` is set, the method pads the trailing edges to a
        multiple of the patch size and crops the coefficient map back. Otherwise every
        spatial size must be a multiple of the patch size.

        Args:
            features: The input features, shape ``(B, C, *spatial)``, with ``C`` the
                number of input feature channels.
            lattice: The lattice velocities, shape ``(Q, D)``.
            n_dims: Number of spatial dimensions ``D``.

        Returns:
            The output, shape ``(B, Q, *spatial)``.

        Raises:
            ValueError: If ``pad_to_patch_multiple`` is not set and a spatial size is
                not a multiple of the patch size.
        """
        features = self._align_features(features)
        B = features.shape[0]
        # Spatial sizes as Python ints from shape (avoids Tensor.item / graph breaks).
        spatial_dims = tuple(features.shape[i] for i in range(-n_dims, 0))

        if not self.pad_to_patch_multiple:
            for d, (sd, ps) in enumerate(
                zip(spatial_dims, self.patch_size, strict=True)
            ):
                if sd % ps != 0:
                    raise ValueError(
                        f"Spatial dim {d} (size={sd}) must be divisible by "
                        f"patch_size[{d}]={ps}, or set pad_to_patch_multiple: true."
                    )
            feats_in = features
        else:
            pad_end = _end_pad_amounts(spatial_dims, self.patch_size)
            feats_in = _pad_features_trailing(features, n_dims, pad_end)

        x, patch_grid = self.patch_embed(feats_in)
        pos_embed = self._get_pos_embed(x.shape[1], x.device)
        x = self.transformer(x + pos_embed)
        x = self.coeff_head(x)

        coeff_map = _fold_coeff_tokens(
            x, B, self.n_coeff, n_dims, patch_grid, self.patch_size
        )
        if self.pad_to_patch_multiple:
            coeff_map = _crop_coeff_map(coeff_map, n_dims, spatial_dims)

        coeff = coeff_map.movedim(1, -1).reshape(-1, self.n_coeff)
        moments = self.basis(lattice.to(device=features.device, dtype=features.dtype))
        eta = torch.einsum("np,qp->nq", coeff, moments)
        return eta.reshape(B, *spatial_dims, eta.shape[-1]).movedim(-1, 1)
