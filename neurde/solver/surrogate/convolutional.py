# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The base of the grid-halving surrogates: the U-Net and the convolutional operator.

A network that halves the grid ``n_levels`` times needs a grid size that divides by
``2 ** n_levels``. The file holds the one rule that both networks share for a size that
does not: the solver pads the input up to the next multiple, wrapping around the domain
when the case is periodic, and crops the output back. It is separate from ``network.py``
because the Fourier and block-CNN surrogates have no such constraint, and from the two
model files because the rule belongs to neither.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, override

import torch
import torch.nn.functional as F  # noqa: N812

from neurde.solver.surrogate.network import NetworkSurrogate

if TYPE_CHECKING:
    from neurde.config.run_models import SolverRunConfig


class ConvolutionalSurrogate(NetworkSurrogate):
    """
    A network surrogate whose network halves the grid ``n_levels`` times.

    Args:
        run_cfg: The composed run config. The model block states ``n_levels`` and
            ``use_periodic_bc``.
        **kwargs: The keyword arguments of
            :class:`~neurde.solver.surrogate.network.NetworkSurrogate`, handed on
            unchanged.

    Attributes:
        use_periodic_bc: Whether the convolutions and the padding wrap around the
            domain.
        size_multiple: The factor that the grid size must have, ``2 ** n_levels``.
    """

    # `kwargs` are NetworkSurrogate's own keyword arguments, handed on unchanged.
    def __init__(
        self,
        run_cfg: SolverRunConfig,
        **kwargs: Any,  # noqa: ANN401
    ) -> None:
        super().__init__(run_cfg, **kwargs)
        self.use_periodic_bc = bool(self.model_config["use_periodic_bc"])
        self.size_multiple = 2 ** int(self.model_config["n_levels"])

    @override
    def pad_input(self, features: torch.Tensor) -> torch.Tensor:
        """
        Pad the features on the far sides up to a multiple of ``size_multiple``.

        The padding wraps around the domain when ``use_periodic_bc`` is set, and repeats
        the edge cell otherwise.

        Args:
            features: The input, shape ``(..., H, W)``.

        Returns:
            The padded features. They are the input itself when no padding is needed.
        """
        height, width = features.shape[-2:]
        pad_height, pad_width = (
            -height % self.size_multiple,
            -width % self.size_multiple,
        )
        if not (pad_height or pad_width):
            return features
        mode = "circular" if self.use_periodic_bc else "replicate"
        return F.pad(features, (0, pad_width, 0, pad_height), mode=mode)

    @override
    def crop_output(
        self, output: torch.Tensor, height: int, width: int
    ) -> torch.Tensor:
        return output[..., :height, :width]


__all__ = ["ConvolutionalSurrogate"]
