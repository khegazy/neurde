# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define RobustAsinh, the scheme for heavy-tailed quantities.

It compresses the features that a network reads, and retrieves a heavy-tailed quantity
from what the network writes. The statistics are frozen by a pre-pass of the trainer
(``neurde.training.fitting``) and come from ``robust``.

``normalize`` is ``z = asinh((x − m) / s)`` for each channel, with ``m`` the median of
``x`` and ``s`` its robust scale. Where ``x`` is within a few scales of ``m``, ``z`` is
the identity to first order. Beyond that, ``z`` is ``sign(x) log(2 |x| / s)``. A feature
whose tail is a thousand scales out reaches the network at order ten and not a thousand.
A feature whose typical size is ``1e-6`` reaches it at order one. The transform replaces a
single global gain on the whole feature tensor. One gain cannot suit a nonequilibrium
departure of ``1e-6`` and a density of ``1`` at once.

``denormalize`` is the inverse, ``x = m + s sinh(z)``: a decade of ``x`` for each 2.3
units of ``z``. On the output side the centre is zero and ``s`` is the median size of the
target. An example is the departure of the scale of an entropic collision from BGK. It is
``1e-5`` near equilibrium and expected to be a hundred times larger in a shock. A network
that wrote it directly would have to resolve ``1e-5`` against its largest values. Here it
writes numbers of order one, and an output of zero is BGK.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import ClassVar, override

import torch
from torch import Tensor

from neurde.config.common.normalization import RobustAsinhConfig
from neurde.normalization.robust import robust_center_scale, robust_scale
from neurde.normalization.scheme import InvertibleNormalization, register_normalization

COORDINATE_LIMIT = 30.0
"""
The value of ``|z|`` at which ``denormalize`` stops growing.

At that value ``sinh(30)`` is ``5e12``. The limit keeps ``sinh`` finite for the gradient of
a network that has run away.
"""


@register_normalization("robust_asinh")
class RobustAsinh(InvertibleNormalization[RobustAsinhConfig]):
    """
    ``z = asinh((x − center) / scale)`` for each channel, and its inverse.

    Until the input side is fitted, the features pass through unchanged. The output side
    always applies its formula, with a scale of one until it is fitted.
    """

    center: Tensor
    scale: Tensor
    output_center: Tensor
    output_scale: Tensor

    STATISTICS: ClassVar[Mapping[str, float]] = {"center": 0.0, "scale": 1.0}
    separate_output: ClassVar[bool] = True

    @override
    def fit_statistics(
        self, cells: Tensor, *, output: bool
    ) -> tuple[Mapping[str, Tensor], str]:
        """
        Return the median and the robust scale, or for an output the scale about zero.

        A target that is zero everywhere has no typical size. Its scale stays at one.

        Args:
            cells: The sampled cells, shape ``(C, N)``.
            output: Whether the cells are those of the output side.

        Returns:
            The ``center`` and ``scale`` of each channel, and a phrase for the log: the
            range of the scales, and the channels that are constant or fell back to a
            quantile.
        """
        if output:
            scale, _ = robust_scale(cells.abs())
            sizes = ", ".join(f"{size:.3g}" for size in scale.tolist())
            return (
                {"center": torch.zeros_like(scale), "scale": scale},
                f"output scale {sizes}",
            )
        center, scale, fallback = robust_center_scale(cells)
        deviation = torch.nan_to_num((cells - center[:, None]).abs(), nan=0.0)
        constant = ~(deviation.amax(dim=1) > 0.0)
        phrase = (
            f"{scale.numel()} feature scales in [{scale.min():.3g}, {scale.max():.3g}]"
        )
        if bool(constant.any()):
            phrase += f", {int(constant.sum())} constant channel(s)"
        if bool(fallback.any()):
            phrase += f", {int(fallback.sum())} channel(s) on the quantile fallback"
        return {"center": center, "scale": scale}, phrase

    @override
    def normalize(
        self, x: Tensor, *, output: bool = False, cells: Tensor | None = None
    ) -> Tensor:
        """
        Compress *x* by ``asinh``, or return it when the input side is not fitted.

        Args:
            x: The tensor, shape ``(B, C, *grid)``. The statistics take its dtype.
            output: Whether to use the output side.
            cells: Not used: the statistics are frozen.

        Returns:
            The compressed tensor, of the same shape and dtype.
        """
        del cells
        if not output and not self.is_fitted():
            return x
        center, scale = self.statistics(x, output=output)
        return torch.asinh((x - center) / scale)

    @override
    def denormalize(self, z: Tensor) -> Tensor:
        """
        Expand *z* by ``sinh``, in the dtype of the run.

        Args:
            z: The tensor, shape ``(B, C, *grid)``. The method clamps it to
                ``[-COORDINATE_LIMIT, COORDINATE_LIMIT]``.

        Returns:
            The expanded tensor. *z* itself when there is no output side and the input
            side is not fitted.
        """
        if not self.has_output_side and not self.is_fitted():
            return z
        z = torch.clamp(
            z.to(dtype=self.numeric.dtype), -COORDINATE_LIMIT, COORDINATE_LIMIT
        )
        center, scale = self.statistics(z, output=self.has_output_side)
        return center + scale * torch.sinh(z)
