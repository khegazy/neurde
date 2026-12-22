# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define the robust, frozen ``asinh`` front end of a learned model's features.

The learned collisions (``neurde.solver.lbm.collisions``) import it. It is separate from
``feature``, which centres by the statistics of each batch. This front end fits once on
the train split, freezes its statistics, and compresses the tails with ``asinh``. The
robust statistics come from ``robust``.

The feature is ``z = asinh((x − m) / s)`` for each channel, with ``m`` the median of
``x`` and ``s`` its robust scale. Where ``x`` is within a few scales of ``m``, ``z`` is
the identity to first order. Beyond that, ``z`` is ``sign(x) log(2 |x| / s)``. A feature
whose tail is a thousand scales out reaches the network at order ten and not a thousand.
A feature whose typical size is ``1e-6`` reaches it at order one. The transform replaces
a single global gain on the whole feature tensor. One gain cannot suit a nonequilibrium
departure of ``1e-6`` and a density of ``1`` at once.

The fit sets ``m`` and ``s`` once (:meth:`FeatureFrontEnd.fit`) on the train split, in
the precision of the carrier. They are buffers. They travel in the checkpoint, and the
model uses what it was trained with. Until the fit, the front end passes the features
through unchanged. The result is in the precision of the carrier as well. The cast to
the dtype of the network belongs to the model, as the last step before the network.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn

from neurde.config.common.normalization import FrontEndConfig
from neurde.normalization.robust import Reservoir, robust_center_scale

if TYPE_CHECKING:
    from collections.abc import Mapping

    from neurde.context.numeric import Numeric


class FeatureFrontEnd(nn.Module):
    """
    The ``asinh((x − centre) / scale)`` transform for each channel of a feature tensor.

    The feature tensor has shape ``(B, C, *grid)``.

    Args:
        channels: The number of channels ``C`` of the features.
        config: The front-end settings. ``config.transform`` selects ``asinh`` or
            ``none``. ``config.cells_per_batch`` sets the cells that :meth:`observe`
            keeps from each batch.
        numeric: The precision and device of the run. The ``center`` and ``scale``
            buffers take them.

    Attributes:
        center: The centre of each channel, shape ``(C,)``. It is a buffer.
        scale: The scale of each channel, shape ``(C,)``. It is a buffer.
        fitted: A boolean buffer that is True after the fit.
        is_fitted: A Python mirror of ``fitted``. A state-dict load refreshes it, so a
            forward pass does not read the device to branch on it.
        reservoir: The cells that :meth:`observe` collected, or ``None`` outside a fit.
    """

    center: Tensor
    scale: Tensor
    fitted: Tensor

    def __init__(
        self, channels: int, config: FrontEndConfig, *, numeric: Numeric
    ) -> None:
        super().__init__()
        self.config = config
        self.register_buffer("center", numeric.zeros((channels,)))
        self.register_buffer("scale", numeric.ones((channels,)))
        self.register_buffer("fitted", torch.zeros((), dtype=torch.bool))
        self.is_fitted = False
        self.reservoir: Reservoir | None = None
        self.register_load_state_dict_post_hook(FeatureFrontEnd.refresh_flag)

    @staticmethod
    def refresh_flag(module: nn.Module, incompatible: object) -> None:
        """
        Refresh ``is_fitted`` from the ``fitted`` buffer after a state dict loads.

        Args:
            module: The front end that loaded the state dict.
            incompatible: The result of the load. The hook ignores it.
        """
        del incompatible
        assert isinstance(module, FeatureFrontEnd)
        module.is_fitted = bool(module.fitted)

    @property
    def active(self) -> bool:
        """Whether :meth:`forward` transforms: configured on, and fitted."""
        return self.config.transform == "asinh" and self.is_fitted

    def forward(self, features: Tensor) -> Tensor:
        """
        Transform the features, if the front end is active.

        The centre and the scale take the dtype of ``features``.

        Args:
            features: The features, of shape ``(B, C, *grid)``.

        Returns:
            The transformed features, of the same shape. If the front end is not active,
            the features unchanged.
        """
        if not self.active:
            return features
        shape = (1, -1, *([1] * (features.ndim - 2)))
        center = self.center.to(features.dtype).view(shape)
        scale = self.scale.to(features.dtype).view(shape)
        return torch.asinh((features - center) / scale)

    def observe(self, features: Tensor) -> None:
        """
        Keep cells of one batch of features for the fit.

        Args:
            features: The features of the batch, of shape ``(B, C, *grid)``.
        """
        if self.reservoir is None:
            self.reservoir = Reservoir(self.config.cells_per_batch)
        self.reservoir.add(features)

    def fit(self) -> Mapping[str, Tensor]:
        """
        Fix the centres and scales from the cells observed, and forget the cells.

        Returns:
            The fitted ``center`` and ``scale``, each of shape ``(C,)``. It also holds
            ``fallback``, the channels that fell back to a quantile, and ``constant``,
            the channels with no spread at all. Both are boolean tensors of shape
            ``(C,)``, for the log.

        Raises:
            ValueError: If :meth:`observe` has seen no features.
        """
        if self.reservoir is None or self.reservoir.empty:
            raise ValueError("the front end observed no features to fit")
        cells = self.reservoir.collect()
        self.reservoir = None
        center, scale, fallback = robust_center_scale(cells)
        deviation = (cells - center[:, None]).abs()
        constant = ~(torch.nan_to_num(deviation, nan=0.0).amax(dim=1) > 0.0)
        with torch.no_grad():
            self.center.copy_(center.to(self.center.dtype))
            self.scale.copy_(scale.to(self.scale.dtype))
            self.fitted.fill_(True)
        self.is_fitted = True
        return {
            "center": center,
            "scale": scale,
            "fallback": fallback,
            "constant": constant,
        }

    def fit_report(self) -> list[str]:
        """
        Fit on the cells observed, when there are any, and describe the fit in phrases.

        A front end that observed nothing (it is already fitted, or saw no batch) is left
        as it is and gives no phrase.

        Returns:
            The phrases that describe the fit: the range of the scales, and the channels
            that are constant or fell back to a quantile. Empty when nothing was fitted.
        """
        if self.reservoir is None:
            return []
        fit = self.fit()
        scale = fit["scale"]
        parts = [
            f"{scale.numel()} feature scales in [{scale.min():.3g}, {scale.max():.3g}]"
        ]
        if bool(fit["constant"].any()):
            parts.append(f"{int(fit['constant'].sum())} constant channel(s)")
        if bool(fit["fallback"].any()):
            parts.append(
                f"{int(fit['fallback'].sum())} channel(s) on the quantile fallback"
            )
        return parts
