# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
A periodic CNN that advances LBM populations by a block of steps.

One forward call advances a fixed block. One call applies a learned map on ``F``,
optionally with observable channels. By default the map is a residual:
``F_{t+k} = F_t + ΔF``. With no ``dists`` and with ``output_observables``, the same
network maps macroscopic fields to macroscopic fields. Either map can see an input
window of earlier frames (``history``). The causal footprint grows with ``block_size``.
The default stack depth targets D2Q9 with ``block_size=4``.

The file is separate from ``fno.py`` because each surrogate model registers itself under
its own name through the surrogate registry. It holds the convolution stack, the circular
padding and the block clock. The window, the representation and the choice between a
direct and a residual map are in ``network.py``. ``block_cnn`` is the ``type`` that
``configs/surrogate/block_cnn.yaml`` selects.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, override

import torch
import torch.nn as nn

from neurde.solver.surrogate.network import NetworkSurrogate
from neurde.solver.surrogate.registry import register_surrogate_model

if TYPE_CHECKING:
    from neurde.config.run_models import SolverRunConfig


class _ConvStack(nn.Module):
    def __init__(
        self,
        *,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        n_layers: int,
        kernel_size: int,
        periodic: bool,
    ) -> None:
        super().__init__()
        padding = kernel_size // 2
        mode = "circular" if periodic else "zeros"
        layers: list[nn.Module] = [
            nn.Conv2d(in_channels, hidden_channels, kernel_size=1),
        ]
        for _ in range(n_layers):
            layers.append(
                nn.Conv2d(
                    hidden_channels,
                    hidden_channels,
                    kernel_size,
                    padding=padding,
                    padding_mode=mode,
                )
            )
            layers.append(nn.GELU())
        layers.append(nn.Conv2d(hidden_channels, out_channels, kernel_size=1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


@register_surrogate_model("block_cnn")
class BlockCNNSolver(NetworkSurrogate):
    """
    A learned ``block_size``-step map on population and observable channels.

    Training makes one forward pass for each batch
    (``neurde.training.grad_strategies.block``). A rollout advances the clock by
    ``block_size`` steps for each accepted step. The state, the window and the output
    are those of :class:`~neurde.solver.surrogate.network.NetworkSurrogate`. The network
    is a stack of convolutions.

    Args:
        run_cfg: The composed run config. The model block states ``hidden_channels`` and
            ``channels``. The other keys and their defaults are those of
            :class:`~neurde.config.components.surrogate.BlockCNNSurrogateModelConfig`.
        **kwargs: The keyword arguments of
            :class:`~neurde.solver.surrogate.network.NetworkSurrogate`, handed on
            unchanged.

    Raises:
        ValueError: If ``block_size`` is below 1, or the network surrogate refuses the
            state.
    """

    # `kwargs` are NetworkSurrogate's own keyword arguments, handed on unchanged.
    def __init__(
        self,
        run_cfg: SolverRunConfig,
        **kwargs: Any,  # noqa: ANN401
    ) -> None:
        super().__init__(run_cfg, **kwargs)
        if self.block_size < 1:
            raise ValueError(f"block_size must be >= 1, got {self.block_size}")

    @override
    def build_network(self, *, in_channels: int, out_channels: int) -> nn.Module:
        config = self.model_config
        return _ConvStack(
            in_channels=in_channels,
            hidden_channels=int(config["hidden_channels"]),
            out_channels=out_channels,
            n_layers=int(config.get("n_layers", 6)),
            kernel_size=int(config.get("kernel_size", 3)),
            periodic=bool(config["use_periodic_bc"]),
        ).to(dtype=self.network_compute_dtype)

    @override
    def log_built(self) -> None:
        self.log_parameter_count("block CNN", self.network)


__all__ = ["BlockCNNSolver"]
