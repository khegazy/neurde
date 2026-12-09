# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The blocks of a Swin transformer.

The file holds the window partition, the windowed self-attention and the shifted-window
block. The learned entropic collision that builds a Swin network imports these blocks.
They sit in ``neurde.utils.ml`` beside the unet and vit blocks as network building
blocks.

The attention has a relative position bias. The shifted-window block follows [@Liu2021].

References:
    - [@Liu2021]: The shifted-window block.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as fxnl
from torch import Tensor


def window_partition(x: Tensor, window_size: int) -> Tensor:
    """
    Split a feature map into non-overlapping windows.

    Args:
        x: The feature map, shape ``(B, H, W, C)``. ``H`` and ``W`` are multiples of
            *window_size*.
        window_size: The side of a window, in tokens.

    Returns:
        The windows, shape ``(num_windows*B, window_size, window_size, C)``.
    """
    B, H, W, C = x.shape
    x = x.view(
        B,
        H // window_size,
        window_size,
        W // window_size,
        window_size,
        C,
    )
    return (
        x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size, window_size, C)
    )


def window_reverse(windows: Tensor, window_size: int, H: int, W: int) -> Tensor:
    """
    Merge windows back into a feature map.

    Args:
        windows: The windows, shape ``(num_windows*B, window_size, window_size, C)``.
        window_size: The side of a window, in tokens.
        H: The height of the feature map.
        W: The width of the feature map.

    Returns:
        The feature map, shape ``(B, H, W, C)``.
    """
    B = int(windows.shape[0] / (H * W / window_size / window_size))
    x = windows.view(
        B,
        H // window_size,
        W // window_size,
        window_size,
        window_size,
        -1,
    )
    return x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)


class WindowAttention(nn.Module):
    """
    Multi-head self-attention in non-overlapping windows.

    The attention adds a relative position bias. The bias table has ``(2M-1)*(2M-1)``
    entries for each head, with ``M = window_size``. The offsets inside a window index
    it, not the absolute grid coordinates.

    Args:
        dim: The embedding dimension. It is a multiple of *num_heads*.
        window_size: The side of a window, in tokens.
        num_heads: The number of attention heads.
        dropout: The dropout probability of the attention weights and of the output
            projection. Default 0.0.
        dtype: The dtype of the parameters.
        device: The device of the parameters.

    Raises:
        ValueError: If *dim* is not divisible by *num_heads*.
    """

    dim: int
    window_size: int
    num_heads: int
    head_dim: int
    scale: float
    qkv: nn.Linear
    proj: nn.Linear
    attn_dropout: nn.Dropout
    proj_dropout: nn.Dropout
    relative_position_bias_table: nn.Parameter
    relative_position_index: Tensor

    def __init__(
        self,
        dim: int,
        window_size: int,
        num_heads: int,
        *,
        dropout: float = 0.0,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(
                f"embed_dim ({dim}) must be divisible by num_heads ({num_heads})"
            )
        self.dim = dim
        self.window_size = window_size
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim**-0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=True, device=device, dtype=dtype)
        self.proj = nn.Linear(dim, dim, device=device, dtype=dtype)
        self.attn_dropout = nn.Dropout(dropout)
        self.proj_dropout = nn.Dropout(dropout)

        # Relative position bias: (2M-1)*(2M-1) offsets, M = window_size.
        # Indexed by offsets inside the window only — not absolute grid coords.
        ws = self.window_size
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros(
                (2 * ws - 1) * (2 * ws - 1), num_heads, device=device, dtype=dtype
            )
        )
        nn.init.trunc_normal_(self.relative_position_bias_table, std=0.02)

        coords_h = torch.arange(ws, device=device)
        coords_w = torch.arange(ws, device=device)
        coords = torch.stack(torch.meshgrid(coords_h, coords_w, indexing="ij"))
        coords_flatten = torch.flatten(coords, 1)
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()
        relative_coords[:, :, 0] += ws - 1
        relative_coords[:, :, 1] += ws - 1
        relative_coords[:, :, 0] *= 2 * ws - 1
        relative_position_index = relative_coords.sum(-1)
        self.register_buffer(
            "relative_position_index", relative_position_index, persistent=False
        )

    def forward(self, x: Tensor, mask: Tensor | None = None) -> Tensor:
        """
        Attend within each window.

        Args:
            x: The window tokens, shape ``(B_*nW, N, C)`` with ``N = window_size**2``.
            mask: An additive mask for shifted windows, shape ``(nW, N, N)``. It is zero
                where attention is allowed and a large negative number elsewhere.
                ``None`` adds nothing.

        Returns:
            The output tokens, same shape as *x*.
        """
        B_, N, C = x.shape
        qkv = (
            self.qkv(x)
            .reshape(B_, N, 3, self.num_heads, self.head_dim)
            .permute(2, 0, 3, 1, 4)
        )
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn = (q * self.scale) @ k.transpose(-2, -1)

        relative_position_bias = self.relative_position_bias_table[
            self.relative_position_index.view(-1)
        ].view(
            self.window_size * self.window_size,
            self.window_size * self.window_size,
            -1,
        )
        relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous()
        attn = attn + relative_position_bias.unsqueeze(0)

        if mask is not None:
            nW = mask.shape[0]
            attn = attn.view(B_ // nW, nW, self.num_heads, N, N)
            attn = attn + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, N, N)

        attn = fxnl.softmax(attn, dim=-1)
        attn = self.attn_dropout(attn)

        x = (attn @ v).transpose(1, 2).reshape(B_, N, C)
        x = self.proj(x)
        return self.proj_dropout(x)


class SwinBlock(nn.Module):
    """
    One Swin Transformer block, W-MSA or SW-MSA, on ``(B, C, H, W)`` features.

    ``shift_size > 0`` enables a cyclic shift and an attention mask, so that consecutive
    blocks exchange information across window boundaries (anti-aliasing of the
    non-overlapping partition).

    Args:
        dim: The number of channels, which is also the embedding dimension.
        num_heads: The number of attention heads.
        window_size: The side of a window, in tokens. Default 8.
        shift_size: The cyclic shift, in tokens, with ``0 <= shift_size < window_size``.
            Default 0.
        mlp_ratio: The ratio of the hidden width of the MLP to *dim*. Default 4.0.
        dropout: The dropout probability. Default 0.0.
        dtype: The dtype of the parameters.
        device: The device of the parameters.

    Raises:
        ValueError: If *shift_size* is not in ``[0, window_size)``.
    """

    dim: int
    window_size: int
    shift_size: int
    norm1: nn.LayerNorm
    attn: WindowAttention
    norm2: nn.LayerNorm
    mlp: nn.Sequential

    def __init__(
        self,
        dim: int,
        num_heads: int,
        window_size: int = 8,
        shift_size: int = 0,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        *,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.window_size = window_size
        self.shift_size = shift_size
        if not 0 <= self.shift_size < self.window_size:
            raise ValueError(
                f"shift_size must satisfy 0 <= shift_size < window_size, "
                f"got {self.shift_size} and {self.window_size}"
            )

        self.norm1 = nn.LayerNorm(dim, device=device, dtype=dtype)
        self.attn = WindowAttention(
            dim,
            window_size=self.window_size,
            num_heads=num_heads,
            dropout=dropout,
            dtype=dtype,
            device=device,
        )
        self.norm2 = nn.LayerNorm(dim, device=device, dtype=dtype)
        mlp_hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_hidden, device=device, dtype=dtype),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, dim, device=device, dtype=dtype),
            nn.Dropout(dropout),
        )

    def _attn_mask(
        self, H: int, W: int, *, device: torch.device, dtype: torch.dtype
    ) -> Tensor | None:
        """
        Build the additive mask of the shifted windows.

        A token of a shifted window attends only to tokens of its own region of the
        unshifted image. The mask holds 0 for those pairs and -100 for the others, as in
        the original Swin Transformer. The softmax weight of a masked pair is below 1e-43.

        Args:
            H: The padded height of the feature map.
            W: The padded width of the feature map.
            device: The device of the mask.
            dtype: The dtype of the mask.

        Returns:
            The mask, shape ``(nW, N, N)``, or ``None`` when ``shift_size`` is 0.
        """
        if self.shift_size == 0:
            return None
        img_mask = torch.zeros((1, H, W, 1), device=device, dtype=dtype)
        h_slices = (
            slice(0, -self.window_size),
            slice(-self.window_size, -self.shift_size),
            slice(-self.shift_size, None),
        )
        w_slices = (
            slice(0, -self.window_size),
            slice(-self.window_size, -self.shift_size),
            slice(-self.shift_size, None),
        )
        cnt = 0
        for h in h_slices:
            for w in w_slices:
                img_mask[:, h, w, :] = cnt
                cnt += 1
        mask_windows = window_partition(img_mask, self.window_size)
        mask_windows = mask_windows.view(-1, self.window_size * self.window_size)
        attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
        return attn_mask.masked_fill(attn_mask != 0, -100.0).masked_fill(
            attn_mask == 0, 0.0
        )

    def forward(self, x: Tensor) -> Tensor:
        """
        Apply the attention and the MLP with residual connections.

        The block pads ``H`` and ``W`` with zeros to multiples of *window_size* and
        crops the result back.

        Args:
            x: The features, shape ``(B, C, H, W)``.

        Returns:
            The output, same shape as *x*.
        """
        # x: (B, C, H, W)
        B, C, H, W = x.shape
        ws = self.window_size

        pad_r = (ws - W % ws) % ws
        pad_b = (ws - H % ws) % ws
        if pad_r or pad_b:
            x = fxnl.pad(x, (0, pad_r, 0, pad_b))
        _, _, Hp, Wp = x.shape

        x = x.permute(0, 2, 3, 1).contiguous()  # (B, Hp, Wp, C)
        shortcut = x
        x = self.norm1(x)

        if self.shift_size > 0:
            shifted = torch.roll(
                x, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2)
            )
            attn_mask = self._attn_mask(Hp, Wp, device=x.device, dtype=x.dtype)
        else:
            shifted = x
            attn_mask = None

        x_windows = window_partition(shifted, ws)
        x_windows = x_windows.view(-1, ws * ws, C)
        attn_windows = self.attn(x_windows, mask=attn_mask)
        attn_windows = attn_windows.view(-1, ws, ws, C)
        shifted = window_reverse(attn_windows, ws, Hp, Wp)

        if self.shift_size > 0:
            x = torch.roll(
                shifted, shifts=(self.shift_size, self.shift_size), dims=(1, 2)
            )
        else:
            x = shifted

        x = shortcut + x
        x = x + self.mlp(self.norm2(x))
        x = x.permute(0, 3, 1, 2).contiguous()
        if pad_r or pad_b:
            x = x[:, :, :H, :W].contiguous()
        return x
