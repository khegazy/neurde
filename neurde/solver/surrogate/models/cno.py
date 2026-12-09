# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The ``CNOSolver`` surrogate solver, a convolutional neural operator.

It runs the network on the stacked population and observable channels. The file is
separate because each surrogate model registers itself under its own name through the
surrogate registry. It holds the network and its resampling. The window, the
representation and the choice between a direct and a residual map are in ``network.py``,
and the padding to a grid size that the network can halve is in ``convolutional.py``.
``cno`` is the ``type`` that ``configs/surrogate/cno.yaml`` selects. The network
is written from the paper. It takes the size of each map from its input, so one network
runs on any grid that divides by ``2 ** n_levels``, and it wraps the resampling around a
periodic domain, so that a periodic network commutes with a shift of the grid by
``2 ** n_levels`` cells.
"""

from __future__ import annotations

from typing import override

import torch
import torch.nn.functional as F  # noqa: N812
from torch import nn

from neurde.solver.surrogate.convolutional import ConvolutionalSurrogate
from neurde.solver.surrogate.registry import register_surrogate_model

FILTER_MARGIN = 3
"""
The cells of a periodic resampling that the filter reads past the edge, in output cells.

The bicubic filter of a map that shrinks by ``r`` reaches ``2 * r`` input cells, which is
2 output cells. The third cell holds the rounding of the filter's centre.
"""
LEAKY_SLOPE = 0.01
"""
The slope of the leaky ReLU below zero.

It is the default of ``nn.LeakyReLU``.
"""


def resample(x: torch.Tensor, size: tuple[int, int], *, periodic: bool) -> torch.Tensor:
    """
    Resample a map to *size* with an anti-aliased bicubic filter.

    The filter is the anti-aliased bicubic filter of PyTorch. It is close to the sinc
    filter of the paper [@Raonic2023, Eq. 2.5], which is a low-pass filter, and it is not
    equal to it. The sizes of the map and of the target differ by an integer factor, a
    power of 2 in the network.

    Args:
        x: The map, shape ``(B, C, H, W)``.
        size: The target ``(H, W)``.
        periodic: Whether the domain wraps around. The map is then padded with the far
            side before the filter and cropped after it, so that no edge enters the
            result.

    Returns:
        The map, shape ``(B, C, *size)``. It is ``x`` when the size does not change.
    """
    height, width = x.shape[-2:]
    if (height, width) == size:
        return x
    if not periodic:
        return F.interpolate(x, size=size, mode="bicubic", antialias=True)
    (pad_h, out_h), (pad_w, out_w) = (
        _padding(height, size[0]),
        _padding(width, size[1]),
    )
    resized = F.interpolate(
        _wrap(x, pad_h, pad_w),
        size=(size[0] + 2 * out_h, size[1] + 2 * out_w),
        mode="bicubic",
        antialias=True,
    )
    return resized[..., out_h : out_h + size[0], out_w : out_w + size[1]]


def _padding(n: int, m: int) -> tuple[int, int]:
    """The cells to wrap on each side of an axis of *n* cells that resamples to *m*."""
    if m < n:
        return FILTER_MARGIN * (n // m), FILTER_MARGIN
    return FILTER_MARGIN, FILTER_MARGIN * (m // n)


def _wrap(x: torch.Tensor, pad_h: int, pad_w: int) -> torch.Tensor:
    """Extend a map periodically by *pad_h* rows and *pad_w* columns on each side."""
    height, width = x.shape[-2:]
    rows = torch.arange(-pad_h, height + pad_h, device=x.device) % height
    cols = torch.arange(-pad_w, width + pad_w, device=x.device) % width
    return x.index_select(-2, rows).index_select(-1, cols)


class _Activation(nn.Module):
    """The band-limited leaky ReLU, with a change of scale on the way out."""

    def __init__(self, scale: float, *, periodic: bool) -> None:
        super().__init__()
        self.scale = scale
        self.periodic = periodic
        self.act = nn.LeakyReLU(LEAKY_SLOPE)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        height, width = x.shape[-2:]
        x = resample(x, (2 * height, 2 * width), periodic=self.periodic)
        x = self.act(x)
        return resample(
            x,
            (int(height * self.scale), int(width * self.scale)),
            periodic=self.periodic,
        )


def _conv(in_channels: int, out_channels: int, *, periodic: bool) -> nn.Conv2d:
    return nn.Conv2d(
        in_channels,
        out_channels,
        kernel_size=3,
        padding=1,
        padding_mode="circular" if periodic else "zeros",
    )


def _norm(channels: int, *, use_bn: bool) -> nn.Module:
    return nn.BatchNorm2d(channels) if use_bn else nn.Identity()


class _Block(nn.Module):
    """A convolution, a normalisation and an activation that rescales the map."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        scale: float,
        use_bn: bool,
        periodic: bool,
    ) -> None:
        super().__init__()
        self.conv = _conv(in_channels, out_channels, periodic=periodic)
        self.norm = _norm(out_channels, use_bn=use_bn)
        self.act = _Activation(scale, periodic=periodic)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.norm(self.conv(x)))


class _Residual(nn.Module):
    """Two convolutions with one activation between them, and a skip connection."""

    def __init__(self, channels: int, *, use_bn: bool, periodic: bool) -> None:
        super().__init__()
        self.conv1 = _conv(channels, channels, periodic=periodic)
        self.norm1 = _norm(channels, use_bn=use_bn)
        self.act = _Activation(1.0, periodic=periodic)
        self.conv2 = _conv(channels, channels, periodic=periodic)
        self.norm2 = _norm(channels, use_bn=use_bn)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.norm1(self.conv1(x)))
        return x + self.norm2(self.conv2(h))


class _CNO(nn.Module):
    """The convolutional neural operator: a U-Net of band-limited residual blocks."""

    def __init__(
        self,
        *,
        in_channels: int,
        out_channels: int,
        channel_multiplier: int,
        n_levels: int,
        n_res: int,
        n_res_neck: int,
        use_bn: bool,
        periodic: bool,
    ) -> None:
        super().__init__()
        self.n_levels = n_levels
        options = {"use_bn": use_bn, "periodic": periodic}
        lift = channel_multiplier // 2
        encoder = [lift, *(channel_multiplier * 2**level for level in range(n_levels))]
        # A decoder level reads its upsampled input and the skip of the same width,
        # which is why every level but the first has twice the width coming in.
        decoder_in = [2 * width for width in reversed(encoder[1:])]
        decoder_in[0] //= 2
        decoder_out = list(reversed(encoder[:-1]))

        def residuals(channels: int, count: int) -> nn.Sequential:
            return nn.Sequential(
                *(_Residual(channels, **options) for _ in range(count))
            )

        self.lift = self._lift_project(in_channels, lift, periodic=periodic)
        self.project = self._lift_project(
            encoder[0] + decoder_out[-1], out_channels, periodic=periodic
        )
        self.res_nets = nn.ModuleList(
            residuals(encoder[level], n_res) for level in range(n_levels)
        )
        self.encoder = nn.ModuleList(
            _Block(encoder[level], encoder[level + 1], scale=0.5, **options)
            for level in range(n_levels)
        )
        self.neck = residuals(encoder[-1], n_res_neck)
        # The skip of each level goes through a block that keeps its size, so that it
        # meets the decoder at the same band limit.
        self.expansion = nn.ModuleList(
            _Block(encoder[level], encoder[level], scale=1.0, **options)
            for level in range(n_levels + 1)
        )
        self.decoder = nn.ModuleList(
            _Block(decoder_in[level], decoder_out[level], scale=2.0, **options)
            for level in range(n_levels)
        )

    @staticmethod
    def _lift_project(
        in_channels: int, out_channels: int, *, periodic: bool
    ) -> nn.Sequential:
        """The embedding of the paper: an unnormalised block, then a convolution."""
        latent = 64
        return nn.Sequential(
            _Block(in_channels, latent, scale=1.0, use_bn=False, periodic=periodic),
            _conv(latent, out_channels, periodic=periodic),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.lift(x)
        skips = []
        for res_net, down in zip(self.res_nets, self.encoder):
            skips.append(res_net(x))
            x = down(x)
        x = self.neck(x)
        for level in range(self.n_levels):
            skip = self.expansion[self.n_levels - level]
            x = skip(x) if level == 0 else torch.cat([x, skip(skips[-level])], dim=1)
            x = self.decoder[level](x)
        return self.project(torch.cat([x, self.expansion[0](skips[0])], dim=1))


@register_surrogate_model("cno")
class CNOSolver(ConvolutionalSurrogate):
    """
    A convolutional neural operator as a surrogate solver.

    The state, the window and the output are those of
    :class:`~neurde.solver.surrogate.network.NetworkSurrogate`. The padding to a grid size
    that divides by ``2 ** n_levels`` is that of
    :class:`~neurde.solver.surrogate.convolutional.ConvolutionalSurrogate`. The network
    follows the config of
    :class:`~neurde.config.components.surrogate.CNOSurrogateModelConfig`.

    References:
        - [@Raonic2023, Eq. 2.6]: the activation, an upsampling, the leaky ReLU and a
          downsampling.
        - [@Raonic2023, Eq. 2.7]: the residual block, ``v + K(act(K(v)))``.
        - [@Raonic2023, Eq. 2.8]: the invariant block, ``act(K(v))``. A block that
          changes the scale takes the place of the resampling operator.
    """

    @override
    def build_network(self, *, in_channels: int, out_channels: int) -> nn.Module:
        config = self.model_config
        return _CNO(
            in_channels=in_channels,
            out_channels=out_channels,
            channel_multiplier=int(config["channel_multiplier"]),
            n_levels=int(config["n_levels"]),
            n_res=int(config["n_res"]),
            n_res_neck=int(config["n_res_neck"]),
            use_bn=bool(config["use_bn"]),
            periodic=bool(config["use_periodic_bc"]),
        ).to(dtype=self.network_compute_dtype)

    @override
    def log_built(self) -> None:
        self.log_parameter_count("CNO", self.network)


__all__ = ["CNOSolver", "resample"]
