# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define MeanCenterStd, the scheme of a frozen mean and standard deviation.

A pre-pass of the trainer (``neurde.training.fitting``) computes both on the train split,
one of each for each channel, and freezes them. ``batch`` has the same arithmetic with the
statistics of each batch. A heavy tail sets the standard deviation; ``robust_asinh`` is
the scheme for such a quantity.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import ClassVar, override

import torch
from torch import Tensor

from neurde.config.common.normalization import MeanCenterStdConfig
from neurde.normalization.scheme import InvertibleNormalization, register_normalization


@register_normalization("mean_center_std")
class MeanCenterStd(InvertibleNormalization[MeanCenterStdConfig]):
    """
    ``z = (x − mean) / std`` for each channel, and its inverse ``x = z std + mean``.

    Before the fit the mean is zero and the standard deviation one, so both directions
    return their argument. On the output side an output of zero is the mean of the
    target.
    """

    mean: Tensor
    std: Tensor
    output_mean: Tensor
    output_std: Tensor

    STATISTICS: ClassVar[Mapping[str, float]] = {"mean": 0.0, "std": 1.0}
    separate_output: ClassVar[bool] = True

    @override
    def fit_statistics(
        self, cells: Tensor, *, output: bool
    ) -> tuple[Mapping[str, Tensor], str]:
        """
        Return the mean and the standard deviation of the finite cells of each channel.

        A channel with no finite cell takes the mean 0. A channel with no spread takes the
        standard deviation 1. A spread below one rounding unit of the mean, in the dtype
        of the run, is none.

        Args:
            cells: The sampled cells, shape ``(C, N)``.
            output: Whether the cells are those of the output side.

        Returns:
            The ``mean`` and ``std`` of each channel, and a phrase for the log.
        """
        cells = torch.where(torch.isfinite(cells), cells, torch.nan)
        mean = torch.nan_to_num(cells.nanmean(dim=1), nan=0.0)
        std = (cells - mean[:, None]).square().nanmean(dim=1).sqrt()
        rounding = mean.abs() * self.numeric.eps
        std = torch.where(std > rounding, std, 1.0)
        what = "output" if output else "feature"
        return (
            {"mean": mean, "std": std},
            f"{std.numel()} {what} standard deviation(s) in "
            f"[{std.min():.3g}, {std.max():.3g}]",
        )

    @override
    def normalize(
        self, x: Tensor, *, output: bool = False, cells: Tensor | None = None
    ) -> Tensor:
        """
        Return ``(x − mean) / std``.

        Args:
            x: The tensor, shape ``(B, C, *grid)``. The statistics take its dtype.
            output: Whether to use the output side.
            cells: Not used: the statistics are frozen.

        Returns:
            The normalized tensor, of the same shape and dtype.
        """
        del cells
        mean, std = self.statistics(x, output=output)
        return (x - mean) / std

    @override
    def denormalize(self, z: Tensor) -> Tensor:
        """
        Return ``z std + mean``, in the dtype of the run.

        Args:
            z: The tensor, shape ``(B, C, *grid)``.

        Returns:
            The denormalized tensor, of the same shape.
        """
        z = z.to(dtype=self.numeric.dtype)
        mean, std = self.statistics(z, output=self.has_output_side)
        return z * std + mean
