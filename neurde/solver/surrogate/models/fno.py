# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The ``FNOWrapper`` surrogate solver, a Fourier neural operator.

It runs a ``neuralop`` Fourier neural operator on the stacked population and
observable channels, with optional periodic padding. The file is separate because each
surrogate model registers itself under its own name through the surrogate registry. It
holds the network and its padding. The window, the representation and the choice
between a direct and a residual map are in ``network.py``. ``fno`` is the ``type`` that
``configs/surrogate/fno.yaml`` selects. ``block_cnn.py`` is the sibling that does not
depend on ``neuralop``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, override

import torch
from neuralop.models import FNO

from neurde.solver.surrogate.network import NetworkSurrogate
from neurde.solver.surrogate.registry import register_surrogate_model

if TYPE_CHECKING:
    from neurde.config.run_models import SolverRunConfig


@register_surrogate_model("fno")
class FNOWrapper(NetworkSurrogate):
    """
    A Fourier neural operator as a surrogate solver.

    The state, the window and the output are those of
    :class:`~neurde.solver.surrogate.network.NetworkSurrogate`. The network predicts the
    next state unless ``output`` says ``residual``.

    Args:
        run_cfg: The composed run config. The model block states ``channels``, ``n_modes``,
            ``hidden_channels`` and ``n_layers``. ``use_periodic_bc`` defaults to ``True`` and
            ``bc_mode`` to ``reflect``. An int ``n_modes`` repeats ``n_dim`` times.
        **kwargs: The keyword arguments of
            :class:`~neurde.solver.surrogate.network.NetworkSurrogate`, handed on
            unchanged.

    Attributes:
        use_periodic_bc: Whether the input is padded before the network and cropped
            after it.
        bc_mode: The padding, ``circular`` or ``reflect``.
    """

    # `kwargs` are NetworkSurrogate's own keyword arguments, handed on unchanged.
    def __init__(
        self,
        run_cfg: SolverRunConfig,
        **kwargs: Any,  # noqa: ANN401
    ) -> None:
        super().__init__(run_cfg, **kwargs)
        self.use_periodic_bc = self.model_config.get("use_periodic_bc", True)
        self.bc_mode = self.model_config.get("bc_mode", "reflect")

    @override
    def build_network(self, *, in_channels: int, out_channels: int) -> torch.nn.Module:
        config = self.model_config
        n_modes = config["n_modes"]
        if isinstance(n_modes, int):
            n_modes = (n_modes,) * config["n_dim"]

        prev_default_dtype = torch.get_default_dtype()
        torch.set_default_dtype(self.network_compute_dtype)
        try:
            return FNO(
                n_modes=n_modes,
                hidden_channels=config["hidden_channels"],
                n_layers=config["n_layers"],
                in_channels=in_channels,
                out_channels=out_channels,
            )
        finally:
            torch.set_default_dtype(prev_default_dtype)

    @override
    def log_built(self) -> None:
        self.log_parameter_count("FNO", self.network)

    def apply_periodic_bc(self, tensor: torch.Tensor) -> torch.Tensor:
        """
        Pad a tensor along its last two dimensions for the network.

        In ``circular`` mode the padding is one cell on each side, wrapped around. In
        ``reflect`` mode the padding appends the mirrored interior along the last
        dimension and then along the one before it. Each of those dimensions then has
        twice its length, or its length plus two when it has two cells or fewer.

        Args:
            tensor: The input, shape ``(..., H, W)``.

        Returns:
            The padded tensor.

        Raises:
            ValueError: If ``bc_mode`` is neither ``circular`` nor ``reflect``.
        """
        if self.bc_mode == "circular":
            return torch.nn.functional.pad(tensor, (1, 1, 1, 1), mode="circular")

        if self.bc_mode == "reflect":
            H, W = tensor.shape[-2:]
            left_edge = tensor[..., 0:1]
            if W > 2:
                reversed_x = torch.flip(tensor[..., 1:-1], dims=[-1])
            else:
                reversed_x = torch.empty(
                    *tensor.shape[:-1], 0, device=tensor.device, dtype=tensor.dtype
                )
            x_reflected = torch.cat([left_edge, tensor, reversed_x, left_edge], dim=-1)

            top_edge = x_reflected[..., 0:1, :]
            if H > 2:
                reversed_y = torch.flip(x_reflected[..., 1:-1, :], dims=[-2])
            else:
                reversed_y = torch.empty(
                    *x_reflected.shape[:-2],
                    0,
                    x_reflected.shape[-1],
                    device=tensor.device,
                    dtype=x_reflected.dtype,
                )
            result = torch.cat([top_edge, x_reflected, reversed_y, top_edge], dim=-2)
            return result

        raise ValueError(
            f"Unknown bc_mode: {self.bc_mode}. Use 'circular' or 'reflect'."
        )

    @override
    def pad_input(self, features: torch.Tensor) -> torch.Tensor:
        return self.apply_periodic_bc(features) if self.use_periodic_bc else features

    @override
    def crop_output(
        self, output: torch.Tensor, height: int, width: int
    ) -> torch.Tensor:
        if not self.use_periodic_bc:
            return output
        if self.bc_mode == "circular":
            return output[:, :, 1:-1, 1:-1]
        return output[:, :, 1 : 1 + height, 1 : 1 + width]


__all__ = ["FNOWrapper"]
