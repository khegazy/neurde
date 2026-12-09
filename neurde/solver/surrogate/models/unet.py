# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The ``UNetSolver`` surrogate solver, a U-Net of residual blocks.

It runs the network on the stacked population and observable channels. The file is
separate because each surrogate model registers itself under its own name through the
surrogate registry. It holds the network. The window, the representation and the choice
between a direct and a residual map are in ``network.py``, and the padding to a grid size
that the network can halve is in ``convolutional.py``. ``unet`` is the ``type`` that
``configs/surrogate/unet.yaml`` selects.
"""

from __future__ import annotations

from typing import override

import torch
from torch import nn

from neurde.solver.surrogate.convolutional import ConvolutionalSurrogate
from neurde.solver.surrogate.registry import register_surrogate_model


def _conv(
    in_channels: int,
    out_channels: int,
    *,
    periodic: bool,
    kernel_size: int = 3,
    stride: int = 1,
) -> nn.Conv2d:
    return nn.Conv2d(
        in_channels,
        out_channels,
        kernel_size,
        stride=stride,
        padding=kernel_size // 2,
        padding_mode="circular" if periodic else "zeros",
    )


def _norm(channels: int, groups: int) -> nn.Module:
    if groups == 0:
        return nn.Identity()
    return nn.GroupNorm(
        max(g for g in range(1, groups + 1) if channels % g == 0), channels
    )


class _ResidualBlock(nn.Module):
    def __init__(
        self, in_channels: int, out_channels: int, *, groups: int, periodic: bool
    ) -> None:
        super().__init__()
        self.norm1 = _norm(in_channels, groups)
        self.conv1 = _conv(in_channels, out_channels, periodic=periodic)
        self.norm2 = _norm(out_channels, groups)
        self.conv2 = _conv(out_channels, out_channels, periodic=periodic)
        self.act = nn.GELU()
        self.skip = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Conv2d(in_channels, out_channels, kernel_size=1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(self.act(self.norm1(x)))
        h = self.conv2(self.act(self.norm2(h)))
        return self.skip(x) + h


class _UNet(nn.Module):
    """A U-Net: ``n_levels`` halvings of the grid, with the width doubling at each."""

    def __init__(
        self,
        *,
        in_channels: int,
        out_channels: int,
        hidden_channels: int,
        n_levels: int,
        n_res_blocks: int,
        groups: int,
        periodic: bool,
    ) -> None:
        super().__init__()
        widths = [hidden_channels * 2**level for level in range(n_levels + 1)]

        def block(in_channels: int, out_channels: int) -> _ResidualBlock:
            return _ResidualBlock(
                in_channels, out_channels, groups=groups, periodic=periodic
            )

        def blocks(first_in: int, width: int) -> nn.Sequential:
            return nn.Sequential(
                block(first_in, width),
                *(block(width, width) for _ in range(n_res_blocks - 1)),
            )

        self.lift = _conv(in_channels, widths[0], periodic=periodic)
        self.down_blocks = nn.ModuleList(
            blocks(widths[level], widths[level]) for level in range(n_levels)
        )
        self.downsample = nn.ModuleList(
            _conv(widths[level], widths[level + 1], periodic=periodic, stride=2)
            for level in range(n_levels)
        )
        self.neck = blocks(widths[-1], widths[-1])
        self.upsample = nn.ModuleList(
            nn.Sequential(
                nn.Upsample(scale_factor=2, mode="nearest"),
                _conv(widths[level + 1], widths[level], periodic=periodic),
            )
            for level in range(n_levels)
        )
        # The block that follows a skip connection reads the upsampled and the skipped
        # features, side by side.
        self.up_blocks = nn.ModuleList(
            blocks(2 * widths[level], widths[level]) for level in range(n_levels)
        )
        self.head = nn.Sequential(
            _norm(widths[0], groups),
            nn.GELU(),
            _conv(widths[0], out_channels, periodic=periodic),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.lift(x)
        skips = []
        for blocks, downsample in zip(self.down_blocks, self.downsample):
            x = blocks(x)
            skips.append(x)
            x = downsample(x)
        x = self.neck(x)
        for level in reversed(range(len(skips))):
            x = self.upsample[level](x)
            x = self.up_blocks[level](torch.cat([x, skips[level]], dim=1))
        return self.head(x)


@register_surrogate_model("unet")
class UNetSolver(ConvolutionalSurrogate):
    """
    A U-Net as a surrogate solver.

    The state, the window and the output are those of
    :class:`~neurde.solver.surrogate.network.NetworkSurrogate`. The padding to a grid size
    that divides by ``2 ** n_levels`` is that of
    :class:`~neurde.solver.surrogate.convolutional.ConvolutionalSurrogate`. The network
    follows the config of
    :class:`~neurde.config.components.surrogate.UNetSurrogateModelConfig`.

    References:
        - [@Ronneberger2015]: the U-Net, a contracting and an expanding path with skip
          connections.
        - [@Gupta2022, Sec. 3]: the modern form for PDE surrogates, with residual blocks
          in place of plain convolution pairs and downsampling layers in place of max
          pooling. The group normalisation and the GELU are the choice of this class.
    """

    @override
    def build_network(self, *, in_channels: int, out_channels: int) -> nn.Module:
        config = self.model_config
        return _UNet(
            in_channels=in_channels,
            out_channels=out_channels,
            hidden_channels=int(config["hidden_channels"]),
            n_levels=int(config["n_levels"]),
            n_res_blocks=int(config["n_res_blocks"]),
            groups=int(config["norm_groups"]),
            periodic=bool(config["use_periodic_bc"]),
        ).to(dtype=self.network_compute_dtype)

    @override
    def log_built(self) -> None:
        self.log_parameter_count("U-Net", self.network)


__all__ = ["UNetSolver"]
