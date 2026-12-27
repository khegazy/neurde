# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Hold PaperEntropyRootDEQ, the entropy-root DEQ as the closure paper describes it.

The model follows [@LaraBenitez2026, App. C], with the hints and the
precision of [@LaraBenitez2026, Table 4]. It registers as ``paper_entropy_root_deq``, and
``collisions/plugins.py`` imports this file. It is a separate file so that a reader can
compare it with
:class:`~neurde.solver.lbm.collisions.entropic.learned.entropy_root_deq.EntropyRootDEQ`
and :class:`~neurde.solver.lbm.collisions.entropic.learned.native_deq.NativeDEQ`, which grew
out of it.

* The DEQ state is ``α`` itself. One update is ``α_{k+1} = 2 + tanh(g_θ(z, α_k − 2, h_k))``.
  So ``α`` stays in ``[1, 3]`` and the map is centred on BGK. There is no damping, and
  no output to denormalize (``denormalize_output`` is ``False``). Every iterate is
  clamped to ``[alpha_min, alpha_max]``.
* The encoder and the update block are convolution stacks. They have ``GroupNorm`` before
  the first convolution and after every one [@LaraBenitez2026, Table 3]. The features
  reach the encoder as they are. Compose the model with ``feature_normalization.type: none``
  (``models/entropic_paper_entropy_root_deq.yaml``), because the group norm scales them.
* The model computes three physics hints from the current ``α`` without a graph:

  * The entropy residual ``G = H(α) − H_pre`` enters as ``sign(G) log(1 + 1e10 |G|)``.
  * The Newton step ``−G / H'``, clamped to ``±1``, enters as ``tanh(1e3 · step)``. The
    gains are ``residual_hint_gain`` and ``newton_hint_gain``.
  * The instability indicator is ``log(1 + 1 / (|H'| + 10⁻⁴))``, clamped to ``[0, 5]``.

* Every convolution starts from ``N(0, 0.01²)`` with zero bias.
* Under mixed precision (``precision.amp_enabled``) the network is float32 and only the
  encoder runs in the autocast dtype. The entropy balance, the hints, the solver and
  ``α`` stay in ``precision.dtype``. This follows [@LaraBenitez2026, Table 4], which uses float32 and a
  bfloat16 encoder only.

The positivity bound on the ``α`` that a hint uses is the projection toward BGK that the
other entropy models share (:meth:`EntropyProblem.project`). The entropy is the shared
implementation. The solver settings are the defaults of this model, and the model passes
them to the solver. They are Broyden forward and backward, 18 iterations, tolerance 1e-3
and the implicit gradient.

References:
  - [@Bai2019]
  - [@Ansumali2002]
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, ClassVar, override

import torch
import torch.nn as nn
from torch import Tensor
from torchdeq import get_deq

from neurde.checkpoints.site import NO_CHECKPOINTS, CheckpointSite
from neurde.config.collisions.entropic.learned.paper_entropy_root_deq import (
    EntropicPaperEntropyRootDEQCollision,
)
from neurde.config.common.lattice import LatticeConfig
from neurde.constants import ELBM_BGK_ALPHA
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
    UPDATE_HINT_CHANNELS,
    EntropyProblem,
    get_conv_cls,
    symlog,
)
from neurde.solver.lbm.collisions.entropic.numeric.entropy_root import (
    calculate_entropy_alpha,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

    from neurde.context.context import NeurdeContext
    from neurde.lattice import Lattice
    from neurde.logging import NeurdeProcessLog

NEWTON_DERIVATIVE_GUARD = 1e-6
"""
The guard on ``H'`` in the Newton step.

A ``|H'|`` below this value is replaced by ``−1e-6``. The value is that of the draft.
"""

NEWTON_STEP_LIMIT = 1.0
"""The Newton step is clamped to ``±1`` before its signed logarithm."""

INSTABILITY_GUARD = 1e-4
"""
The value added to ``|H'|`` in the instability indicator.

The indicator is ``log(1 + 1 / (|H'| + guard))``.
"""

INSTABILITY_CAP = 5.0
"""The instability indicator is clamped to ``[0, 5]``."""

INIT_STD = 0.01
"""The standard deviation of the initial weights of every convolution."""


def _groups(hidden_dim: int) -> int:
    return min(4, hidden_dim // 4)


class PaperFeatureEncoder(nn.Module):
    """
    The encoder ``z = φ₂(GN(φ₁(GN(x))))`` of the paper, which runs once per solve.

    It applies ``GroupNorm`` to the input. Then two 3×3 convolutions follow, each with a
    ``GroupNorm`` and an activation.

    Args:
        in_channels: The number of input channels.
        hidden_dim: The number of channels of the output ``z``.
        n_dims: The number of spatial dimensions.
        dtype: The precision of the weights.
        device: The device of the weights.
        activation_cls: The class of the activation after each convolution.
    """

    net: nn.Sequential

    def __init__(
        self,
        in_channels: int,
        hidden_dim: int,
        n_dims: int,
        *,
        dtype: torch.dtype,
        device: torch.device,
        activation_cls: type[nn.Module],
    ) -> None:
        super().__init__()
        conv_cls = get_conv_cls(n_dims)
        groups = _groups(hidden_dim)
        self.net = nn.Sequential(
            nn.GroupNorm(1, in_channels, device=device, dtype=dtype),
            conv_cls(in_channels, hidden_dim, 3, padding=1, device=device, dtype=dtype),
            nn.GroupNorm(groups, hidden_dim, device=device, dtype=dtype),
            activation_cls(),
            conv_cls(hidden_dim, hidden_dim, 3, padding=1, device=device, dtype=dtype),
            nn.GroupNorm(groups, hidden_dim, device=device, dtype=dtype),
            activation_cls(),
        )

    def forward(self, x: Tensor) -> Tensor:
        """
        Encode the features *x*.

        Args:
            x: The input features, shape ``(B, in_channels, *grid)``.

        Returns:
            The latent context ``z``, shape ``(B, hidden_dim, *grid)``.
        """
        return self.net(x)


class PaperUpdateBlock(nn.Module):
    """
    The DEQ map ``α_{k+1} = 2 + tanh(g_θ([z, α_k − 2, h_k]))`` of the paper.

    The network has these layers in order:

    * ``GroupNorm`` of the concatenated input.
    * A 3×3 convolution to ``hidden_dim``, with a ``GroupNorm`` and an activation.
    * ``num_layers − 3`` more of those, at the same width.
    * A 3×3 convolution to ``hidden_dim / 2``, with a ``GroupNorm`` and an activation.
    * A 1×1 convolution to one channel, and a ``tanh``.

    Args:
        hidden_dim: The number of channels of the injection and of the hidden layers.
        n_dims: The number of spatial dimensions.
        dtype: The precision of the weights.
        device: The device of the weights.
        activation_cls: The class of the activation after each layer.
        num_layers: The number of layers of the update network.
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
    ) -> None:
        super().__init__()
        conv_cls = get_conv_cls(n_dims)
        groups = _groups(hidden_dim)
        in_channels = hidden_dim + UPDATE_HINT_CHANNELS

        def conv_block(i: int, o: int, norm_groups: int) -> list[nn.Module]:
            return [
                conv_cls(i, o, 3, padding=1, device=device, dtype=dtype),
                nn.GroupNorm(norm_groups, o, device=device, dtype=dtype),
                activation_cls(),
            ]

        layers: list[nn.Module] = [
            nn.GroupNorm(1, in_channels, device=device, dtype=dtype),
            *conv_block(in_channels, hidden_dim, groups),
        ]
        for _ in range(max(0, num_layers - 3)):
            layers.extend(conv_block(hidden_dim, hidden_dim, groups))
        layers.extend(conv_block(hidden_dim, hidden_dim // 2, groups // 2))
        layers.extend(
            [
                conv_cls(hidden_dim // 2, 1, 1, device=device, dtype=dtype),
                nn.Tanh(),
            ]
        )
        self.net = nn.Sequential(*layers)

    def forward(
        self,
        alpha: Tensor,
        injection: Tensor,
        residual_hint: Tensor,
        newton_hint: Tensor,
        instability_hint: Tensor,
    ) -> Tensor:
        """
        Apply one update of the map to *alpha*.

        The block stays in the dtype of its weights, which is float32 under mixed
        precision. Only the encoder runs in the autocast dtype.

        Args:
            alpha: The current scale, shape ``(B, 1, *grid)``.
            injection: The latent context ``z``, shape ``(B, hidden_dim, *grid)``.
            residual_hint: The entropy residual hint.
            newton_hint: The Newton step hint.
            instability_hint: The instability hint.

        Returns:
            The updated scale, in ``[1, 3]``, in the dtype of *alpha*.
        """
        dtype = next(self.net.parameters()).dtype
        # The update block stays in its weights' dtype (float32 under mixed precision):
        # only the encoder is in the autocast dtype.
        with torch.autocast(device_type="cuda", enabled=False):
            inp = torch.cat(
                [
                    injection.to(dtype=dtype),
                    (alpha - ELBM_BGK_ALPHA).to(dtype=dtype),
                    residual_hint.to(dtype=dtype),
                    newton_hint.to(dtype=dtype),
                    instability_hint.to(dtype=dtype),
                ],
                dim=1,
            )
            update = self.net(inp)
        return ELBM_BGK_ALPHA + update.to(dtype=alpha.dtype)


@register_collision("entropic", method="paper_entropy_root_deq")
class PaperEntropyRootDEQ(
    LearnedCollision[EntropicPaperEntropyRootDEQCollision],
    EntropicBGK[EntropicPaperEntropyRootDEQCollision],
):
    """
    The entropy-root DEQ of the entropic learned closure paper.

    The scale ``α`` is the DEQ state. Torchdeq solves for it with detached physics hints.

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
        config: EntropicPaperEntropyRootDEQCollision,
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
        self.hidden_dim = cfg.hidden_dim
        self.num_layers = cfg.num_layers
        self.max_iterations = cfg.deq_max_iterations
        activation_cls = ACTIVATIONS[cfg.activation]
        n_dims = self.context.grid.D

        self.encoder = PaperFeatureEncoder(
            self.input_feature_channels(),
            cfg.hidden_dim,
            n_dims,
            dtype=self.numeric.dtype,
            device=self.numeric.device,
            activation_cls=activation_cls,
        )
        self.update_block = PaperUpdateBlock(
            cfg.hidden_dim,
            n_dims,
            dtype=self.numeric.dtype,
            device=self.numeric.device,
            activation_cls=activation_cls,
            num_layers=cfg.num_layers,
        )
        for module in self.modules():
            if isinstance(module, (nn.Conv1d, nn.Conv2d, nn.Conv3d)):
                nn.init.normal_(module.weight, 0.0, INIT_STD)
                assert module.bias is not None
                nn.init.zeros_(module.bias)

        self.deq_solver = get_deq(
            f_solver=cfg.f_solver,
            b_solver=cfg.b_solver,
            f_max_iter=cfg.deq_max_iterations,
            b_max_iter=cfg.deq_max_iterations,
            f_tol=cfg.deq_tol,
            b_tol=cfg.deq_tol,
            ift=cfg.ift,
        )
        logger.info(
            f"PaperEntropyRootDEQ: hidden_dim={cfg.hidden_dim}, "
            f"layers={cfg.num_layers}, max_iterations={cfg.deq_max_iterations}, "
            f"solver={cfg.f_solver}/{cfg.b_solver}, ift={cfg.ift}"
        )

    @torch.no_grad()
    def hints(
        self, problem: EntropyProblem, alpha: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        """
        Compute the residual, Newton and instability hints at *alpha*, off the graph.

        Args:
            problem: The entropy balance of the batch.
            alpha: The scale at which to evaluate the hints.

        Returns:
            A tuple of three tensors. They are the residual hint, the Newton hint and the
            instability hint.
        """
        alpha = problem.project(torch.clamp(alpha, min=self.config.alpha_min))
        H_alpha, dH_dalpha = calculate_entropy_alpha(
            problem.F, problem.F_eq, problem.weights, alpha
        )
        residual = torch.nan_to_num(H_alpha - problem.H_pre, 0.0)
        derivative = torch.where(
            torch.abs(dH_dalpha) > NEWTON_DERIVATIVE_GUARD,
            dH_dalpha,
            torch.full_like(dH_dalpha, -NEWTON_DERIVATIVE_GUARD),
        )
        step = torch.clamp(
            -residual / derivative, -NEWTON_STEP_LIMIT, NEWTON_STEP_LIMIT
        )
        instability = torch.log1p(1.0 / (torch.abs(dH_dalpha) + INSTABILITY_GUARD))
        cfg = self.config
        return (
            symlog(residual, cfg.residual_hint_gain),
            torch.tanh(step * cfg.newton_hint_gain),
            torch.clamp(instability, 0.0, INSTABILITY_CAP),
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
        Write ``entropic_scale`` as the fixed point of the paper map.

        The solve starts from the scale of the last step. The method also writes ``h_pre``
        and ``deq_info``, the report of the solve with a Jacobian probe.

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
            # The features are in the run's precision; the cast to the network's dtype is the
            # last step. The entropy balance stays in the run's precision, out of autocast.
            features = features.to(dtype=self.precision.network)
            with torch.autocast(device_type="cuda", enabled=False):
                problem = EntropyProblem.from_fields(
                    fields,
                    dist_label=self.input_spec.input_dists[0],
                    lattice=self.lattice,
                    numeric=self.numeric,
                )
            B, _, *spatial_grid = problem.F.shape
            # Only the encoder runs in the autocast dtype, and its output stays in it.
            with self.network_autocast():
                injection = self.encoder(features)

            # Last step's scale, detached, is this step's warm start.
            previous = fields.mesoscopic.get("entropic_scale")
            if previous is not None and previous.shape[0] == B:
                alpha_init = previous.detach()
            else:
                alpha_init = self.numeric.full((B, 1, *spatial_grid), cfg.alpha_init)
            alpha_init = torch.clamp(alpha_init, cfg.alpha_min, cfg.alpha_max)

            def func(alpha: Tensor) -> Tensor:
                updated = self.update_block(
                    alpha, injection, *self.hints(problem, alpha)
                )
                return torch.clamp(updated, cfg.alpha_min, cfg.alpha_max)

            # The fixed-point solve stays out of any autocast region the trainer wraps the
            # forward in.
            with torch.autocast(device_type="cuda", enabled=False):
                solved, info = self.deq_solver(func, alpha_init)
                alpha = solved[0] if isinstance(solved, list) else solved
            alpha = torch.clamp(alpha, cfg.alpha_min, cfg.alpha_max)

            def held_map() -> Callable[[Tensor], Tensor]:
                hints = self.hints(problem, alpha)
                return lambda a: self.update_block(a, injection, *hints)

            fields.mesoscopic["entropic_scale"] = alpha
            fields.mesoscopic["h_pre"] = problem.H_pre
            fields.mesoscopic["deq_info"] = attach_jacobian_probe(info, held_map, alpha)

        solve_scale(features)

    @override
    def network_flops(self, n_cells: int) -> int:
        """The FLOPs of one encode and of the update at each iteration of the solve."""
        return estimate_entropy_root_deq_forward_flops(
            in_channels=self.input_feature_channels(),
            hidden_dim=self.hidden_dim,
            num_layers=self.num_layers,
            n_spatial_points=n_cells,
            lattice_q=self.lattice.Q,
            deq_max_iterations=self.max_iterations,
        )
