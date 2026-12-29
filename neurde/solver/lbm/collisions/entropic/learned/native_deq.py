# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Hold NativeDEQ, the entropy-root DEQ collision on a native fixed-point solver.

NativeDEQ is the same surrogate for the ELBM entropy root as
:class:`~neurde.solver.lbm.collisions.entropic.learned.entropy_root_deq.EntropyRootDEQ`.
It has a latent state ``y``. The scale is ``α_init + δ(y)``, bounded to the interval of the
model. The physics hints come from the entropy balance. The solve and its gradient come from
:mod:`~neurde.solver.lbm.collisions.entropic.learned.fixed_point` and not from torchdeq.
The model registers as ``native_deq``, and ``collisions/plugins.py`` imports this file. A
separate file keeps the native solver apart from the torchdeq model.

The model has one precision policy:

* The entropy balance, the hints, the latent state, the Broyden iteration and the adjoint
  solve are in the precision of the run (``numeric``). The model forms ``α − α_init``
  there, where it is about ``1e-5`` near equilibrium. It does not form it in the dtype of
  the network.
* The convolutions of the encoder and of the map are the only part that runs in the
  autocast dtype of the policy. They run on float32 weights when mixed precision is armed.
  The map runs in the dtype of its injection, so the autocast of the encoder decides for
  both. The output of the map returns to the precision of the run before the damping, the
  comparison and the differentiation.
* The convolution weights and activations are channels-last.

References:
  - [@Bai2019]
  - [@Ansumali2002]
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, ClassVar, override

import torch
import torch.nn as nn
import torch.nn.functional as functional
from torch import Tensor

from neurde.checkpoints.site import NO_CHECKPOINTS, CheckpointSite
from neurde.config.collisions.entropic.learned.native_deq import (
    EntropicNativeDEQCollision,
)
from neurde.config.common.lattice import LatticeConfig
from neurde.fields import Fields
from neurde.fields.variables.spec import VariableSpec
from neurde.simulation.flop_formulas import estimate_entropy_root_deq_forward_flops
from neurde.solver.lbm.collisions.common.collision_registry import register_collision
from neurde.solver.lbm.collisions.common.learned_collision import LearnedCollision
from neurde.solver.lbm.collisions.entropic.entropic import EntropicBGK
from neurde.solver.lbm.collisions.entropic.learned.deq_jac import (
    attach_jacobian_probe,
    deq_variables,
)
from neurde.solver.lbm.collisions.entropic.learned.entropy_root_core import (
    ACTIVATIONS,
    EntropyProblem,
    FeatureEncoder,
    HintGains,
    init_conservatively,
    odd_kernel,
    update_net,
    warm_start_state,
)
from neurde.solver.lbm.collisions.entropic.learned.fixed_point import solve
from neurde.utils.ml.layers import bound_to_interval

if TYPE_CHECKING:
    from collections.abc import Mapping

    from neurde.context.context import NeurdeContext
    from neurde.lattice import Lattice
    from neurde.logging import NeurdeProcessLog

CHANNELS_LAST = {2: torch.channels_last, 3: torch.channels_last_3d}
"""The channels-last memory format, by the number of spatial dimensions."""
CONVOLUTIONS = {1: functional.conv1d, 2: functional.conv2d, 3: functional.conv3d}
"""The functional convolution, by the number of spatial dimensions."""


class UpdateMap(nn.Module):
    """
    The undamped DEQ map ``g(y) = f_θ(z, tanh(y), hints)``.

    The first layer is a convolution of ``[z, tanh(y), hints]``, which is the sum of the
    convolution of ``z`` and that of ``[tanh(y), hints]``. ``z`` does not change during
    the solve, so :meth:`inject` takes its share once, and an iteration convolves the
    four channels that do change. The backward pass through ``y`` has no ``z`` input to
    differentiate.

    The map runs in the dtype of that share. When the dtype differs from that of the
    weights, the encoder ran under autocast, and so does the map. Its output comes back in
    the dtype of the state.

    Args:
        hidden_dim: The number of channels of the injection and of the hidden layers.
        n_dims: The number of spatial dimensions.
        dtype: The precision of the weights.
        device: The device of the weights.
        activation_cls: The class of the activation after each layer.
        num_layers: The number of layers of the update network.
        kernel_size: The size of the convolution kernel. It must be odd and positive.
    """

    net: nn.Sequential

    def __init__(
        self,
        hidden_dim: int,
        n_dims: int,
        *,
        dtype: torch.dtype,
        device: torch.device,
        activation_cls: type[nn.Module],
        num_layers: int,
        kernel_size: int,
    ) -> None:
        super().__init__()
        self.net = update_net(
            hidden_dim,
            n_dims,
            dtype=dtype,
            device=device,
            activation_cls=activation_cls,
            num_layers=num_layers,
            kernel_size=kernel_size,
        )
        self.hidden_dim = hidden_dim

    @property
    def first(self) -> nn.Conv1d | nn.Conv2d | nn.Conv3d:
        """The first layer, whose input channels are ``[z, tanh(y), hints]``."""
        layer = self.net[0]
        assert isinstance(layer, nn.Conv1d | nn.Conv2d | nn.Conv3d)
        return layer

    def inject(self, injection: Tensor) -> Tensor:
        """
        Compute what ``z`` contributes to the first layer, with its bias.

        Args:
            injection: The latent context ``z``, shape ``(B, hidden_dim, *grid)``.

        Returns:
            The contribution to the first layer, shape ``(B, hidden_dim, *grid)``.
        """
        first = self.first
        convolve = CONVOLUTIONS[first.weight.ndim - 2]
        return convolve(
            injection,
            first.weight[:, : self.hidden_dim],
            first.bias,
            padding=first.padding,
        )

    def forward(
        self,
        latent: Tensor,
        injected: Tensor,
        residual_hint: Tensor,
        direction_hint: Tensor,
        instability_hint: Tensor,
    ) -> Tensor:
        """
        Apply the undamped map ``g(y)``.

        Args:
            latent: The latent state ``y``, shape ``(B, 1, *grid)``.
            injected: The contribution of ``z`` to the first layer, from :meth:`inject`.
            residual_hint: The entropy residual hint.
            direction_hint: The direction hint.
            instability_hint: The instability hint.

        Returns:
            The image ``g(y)``, shape ``(B, 1, *grid)``, in the dtype of *latent*.
        """
        dtype = injected.dtype
        first = self.first
        convolve = CONVOLUTIONS[first.weight.ndim - 2]
        changing = torch.cat(
            [
                torch.tanh(latent).to(dtype),
                residual_hint.to(dtype),
                direction_hint.to(dtype),
                instability_hint.to(dtype),
            ],
            dim=1,
        )
        weights = first.weight.dtype
        with torch.autocast(
            device_type=changing.device.type, dtype=dtype, enabled=dtype != weights
        ):
            h = convolve(
                changing,
                first.weight[:, self.hidden_dim :],
                None,
                padding=first.padding,
            )
            return self.net[1:](h + injected).to(latent.dtype)


@register_collision("entropic", method="native_deq")
class NativeDEQ(
    LearnedCollision[EntropicNativeDEQCollision],
    EntropicBGK[EntropicNativeDEQCollision],
):
    """
    The entropy-root DEQ surrogate for the ELBM scale, on the native solver.

    Args:
        config: The configuration of the model.
        context: The run's context.
        logger: The process log of the run.
        lattices: The velocity sets of the populations, by label.
        lattice_config: The configuration of the lattice, which the checkpoints
            record.
        site: Where the collision keeps its checkpoints. The default keeps none.
    """

    accepts_filter: ClassVar[bool] = False
    """The network couples the cells of the grid (a convolution, attention or a
    normalization over the grid), so it cannot skip a cell and refuses a filter."""

    compile_targets: ClassVar[tuple[str, ...]] = ("encoder", "update_block")

    supports_autocast = True

    @classmethod
    @override
    def variables(cls, D: int) -> tuple[VariableSpec, ...]:
        """Return the entropic scale, the pre-collision H and the fixed-point report."""
        return (*super().variables(D), *deq_variables(cls.__name__))

    def __init__(
        self,
        config: EntropicNativeDEQCollision,
        *,
        context: NeurdeContext,
        logger: NeurdeProcessLog,
        lattices: Mapping[str, Lattice] | None = None,
        lattice_config: LatticeConfig,
        site: CheckpointSite = NO_CHECKPOINTS,
    ) -> None:
        super().__init__(
            config,
            context=context,
            logger=logger,
            lattices=lattices,
            lattice_config=lattice_config,
            site=site,
        )
        cfg = self.config
        D = self.context.grid.D

        self.gains = HintGains(
            physics_hint=cfg.physics_hint,
            residual=cfg.residual_hint_gain,
            newton=cfg.newton_hint_gain,
            derivative=cfg.derivative_hint_gain,
        )
        activation_cls = ACTIVATIONS[cfg.activation]
        self.memory_format = CHANNELS_LAST.get(D, torch.contiguous_format)

        self.encoder = FeatureEncoder(
            self.input_feature_channels(),
            cfg.hidden_dim,
            n_dims=D,
            dtype=self.numeric.dtype,
            device=self.numeric.device,
            activation_cls=activation_cls,
            kernel_size=odd_kernel("encoder_kernel", cfg.encoder_kernel),
        )
        self.update_block = UpdateMap(
            cfg.hidden_dim,
            D,
            dtype=self.numeric.dtype,
            device=self.numeric.device,
            activation_cls=activation_cls,
            num_layers=cfg.num_layers,
            kernel_size=odd_kernel("update_kernel", cfg.update_kernel),
        )
        init_conservatively(self, keep=self.update_block.net[-1])
        self.to(memory_format=self.memory_format)

        logger.info(
            f"NativeDEQ: physics_hint={cfg.physics_hint}, hidden_dim={cfg.hidden_dim}, "
            f"layers={cfg.num_layers}, solver={cfg.solver.model_dump()}"
        )

    @override
    def entropic_scale(
        self,
        fields: Fields,
        *,
        features: torch.Tensor | None,
        cells: torch.Tensor | None,
    ) -> None:
        """
        Write ``entropic_scale`` as the projected root of the entropy balance.

        The method solves the latent fixed point with the native solver. It starts from the
        scale of the last step. It also writes ``h_pre`` and ``deq_info``, the report of
        the solve with a Jacobian probe.

        Args:
            fields: The run's fields.
            features: The features, before any normalization.
            cells: The cells that hold fluid, for the statistics of the
                normalization, or ``None`` for every cell.
        """
        assert features is not None  # a learned collision has features
        features = self.feature_normalize(features, cells=cells)

        # The solve stays out of compile; the feature normalization above does not.
        @torch.compiler.disable
        def solve_scale(features: Tensor) -> None:
            cfg = self.config
            problem = EntropyProblem.from_fields(
                fields,
                dist_label=self.input_spec.input_dists[0],
                lattice=self.lattice,
                numeric=self.numeric,
            )
            B, _, *spatial_grid = problem.F.shape

            features = features.to(dtype=self.precision.network).contiguous(
                memory_format=self.memory_format
            )
            with self.network_autocast():
                injected = self.update_block.inject(self.encoder(features))

            # Last step's scale, detached: the warm start of this step's solve.
            state_init = warm_start_state(self, fields, (B, 1, *spatial_grid))

            def alpha_of(latent: Tensor) -> Tensor:
                delta = self.feature_denormalize(latent)
                return bound_to_interval(delta, *self.config.scale_bounds)

            def map_of(
                problem: EntropyProblem, injected: Tensor
            ) -> Callable[[Tensor], Tensor]:
                def g(latent: Tensor) -> Tensor:
                    hints = problem.hints(
                        alpha_of(latent),
                        self.config.alpha_min,
                        self.gains,
                    )
                    return self.update_block(latent, injected, *hints)

                return g

            def on_rows(rows: Tensor) -> Callable[[Tensor], Tensor]:
                return map_of(problem.select(rows), injected[rows])

            state, info = solve(
                map_of(problem, injected), state_init, cfg.solver, restrict=on_rows
            )

            def held_map() -> Callable[[Tensor], Tensor]:
                hints = problem.hints(
                    alpha_of(state),
                    self.config.alpha_min,
                    self.gains,
                )
                return lambda y: self.update_block(y, injected, *hints)

            fields.mesoscopic["entropic_scale"] = problem.project(alpha_of(state))
            fields.mesoscopic["h_pre"] = problem.H_pre
            fields.mesoscopic["deq_info"] = attach_jacobian_probe(info, held_map, state)

        solve_scale(features)

    @override
    def network_flops(self, n_cells: int) -> int:
        """The FLOPs of one encode and of the update at each iteration of the solve."""
        return estimate_entropy_root_deq_forward_flops(
            in_channels=self.input_feature_channels(),
            hidden_dim=self.config.hidden_dim,
            num_layers=self.config.num_layers,
            n_spatial_points=n_cells,
            lattice_q=self.lattice.Q,
            deq_max_iterations=self.config.solver.max_iterations,
        )
