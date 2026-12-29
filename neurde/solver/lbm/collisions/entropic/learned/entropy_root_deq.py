# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Hold EntropyRootDEQ, the learned surrogate for the ELBM entropy root ``α⋆``.

The root solves ``H(f + α(f_eq - f)) − H(f_pre) = 0``. The model finds the fixed point
with torchdeq. It registers as ``entropy_root_deq``.
:mod:`~neurde.solver.lbm.collisions.entropic.learned.native_deq` is the same model on a
native solver. Both models build from ``entropy_root_core.py``, and
``collisions/plugins.py`` imports this file.

The forward design has seven parts:

1. The ``FeatureEncoder`` runs once and gives the latent context ``z``, the injection.
2. The DEQ state is an unconstrained latent ``y``. The model maps ``y`` onto the full
   configured interval ``[α_min, α_max]`` around ``α_init``, and ``tanh(y)`` feeds the
   update block.
3. Each iteration uses the damped map ``y_{k+1} = (1−λ) y_k + λ f_θ(z, tanh(y_k), h_k)``.
   The damping conditions longer-horizon training. It does not change the fixed point.
4. The public ``α`` is rebuilt in the precision of the run (``precision.dtype``). So
   autocast cannot round small residuals away.
5. With mixed precision, only the encoder uses the autocast dtype. The weights of the
   ``UpdateBlock`` are float32. The entropy ``H``, ``H'`` and the solver stay in the
   precision of the run.
6. A conservative zero-bias head initialization starts the model near BGK. Gradients
   still reach every layer at once.
7. The features are log-compressed, and the hints are symlog with a high gain.

References:
- [@Bai2019]: the deep equilibrium model.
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
from neurde.config.collisions.entropic.learned.entropy_root_deq import (
    EntropicEntropyRootDEQCollision,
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
from neurde.utils.ml.layers import bound_to_interval

if TYPE_CHECKING:
    from collections.abc import Mapping

    from neurde.context.context import NeurdeContext
    from neurde.lattice import Lattice
    from neurde.logging import NeurdeProcessLog


class UpdateBlock(nn.Module):
    """
    The damped latent DEQ update ``y_{k+1} = (1 − λ) y_k + λ f_θ(z, tanh(y_k), h_k)``.

    For every ``λ > 0`` the fixed point remains ``y⋆ = f_θ(...)``. Ablations show that
    ``λ ≈ 0.1`` is needed for longer-horizon training. The block stays float32 under AMP.

    Args:
        hidden_dim: The number of channels of the injection and of the hidden layers.
        n_dims: The number of spatial dimensions.
        dtype: The precision of the weights.
        device: The device of the weights.
        activation_cls: The class of the activation after each layer.
        num_layers: The number of layers of the update network.
        damping: The damping ``λ``, in ``(0, 1]``.
        kernel_size: The size of the convolution kernel. It must be odd and positive.

    Raises:
        ValueError: If *damping* is not in ``(0, 1]``.
    """

    damping: float
    net: nn.Sequential

    def __init__(
        self,
        hidden_dim: int,
        n_dims: int = 2,
        *,
        dtype: torch.dtype,
        device: torch.device,
        activation_cls: type[nn.Module] = nn.GELU,
        num_layers: int = 3,
        damping: float = 0.1,
        kernel_size: int = 3,
    ) -> None:
        super().__init__()
        self.damping = damping
        if not 0.0 < self.damping <= 1.0:
            raise ValueError(f"damping must be in (0, 1], got {self.damping}")
        self.net = update_net(
            hidden_dim,
            n_dims,
            dtype=dtype,
            device=device,
            activation_cls=activation_cls,
            num_layers=num_layers,
            kernel_size=kernel_size,
        )

    def candidate(
        self,
        latent: Tensor,
        injection: Tensor,
        residual_hint: Tensor,
        direction_hint: Tensor,
        instability_hint: Tensor,
    ) -> Tensor:
        """
        Apply the undamped map ``f_θ(z, tanh y, h)``, whose root is the fixed point.

        The map stays in the dtype of its weights, which is float32 under mixed precision.

        Args:
            latent: The latent state ``y``, shape ``(B, 1, *grid)``.
            injection: The latent context ``z``, shape ``(B, hidden_dim, *grid)``.
            residual_hint: The entropy residual hint.
            direction_hint: The direction hint.
            instability_hint: The instability hint.

        Returns:
            The candidate state, shape ``(B, 1, *grid)``.
        """
        dtype = next(self.net.parameters()).dtype
        # UpdateBlock stays in its weights' dtype (float32 under mixed precision).
        with torch.autocast(device_type="cuda", enabled=False):
            inp = torch.cat(
                [
                    injection.to(dtype=dtype),
                    torch.tanh(latent.to(dtype=dtype)),
                    residual_hint.to(dtype=dtype),
                    direction_hint.to(dtype=dtype),
                    instability_hint.to(dtype=dtype),
                ],
                dim=1,
            )
            return self.net(inp)

    def forward(
        self,
        latent: Tensor,
        injection: Tensor,
        residual_hint: Tensor,
        direction_hint: Tensor,
        instability_hint: Tensor,
    ) -> Tensor:
        """
        Apply one damped update to *latent*.

        Args:
            latent: The latent state ``y``, shape ``(B, 1, *grid)``.
            injection: The latent context ``z``, shape ``(B, hidden_dim, *grid)``.
            residual_hint: The entropy residual hint.
            direction_hint: The direction hint.
            instability_hint: The instability hint.

        Returns:
            The updated state, in the dtype of the weights.
        """
        state_model = latent.to(dtype=next(self.net.parameters()).dtype)
        candidate = self.candidate(
            latent, injection, residual_hint, direction_hint, instability_hint
        )
        return (1.0 - self.damping) * state_model + self.damping * candidate


@register_collision("entropic", method="entropy_root_deq")
class EntropyRootDEQ(
    LearnedCollision[EntropicEntropyRootDEQCollision],
    EntropicBGK[EntropicEntropyRootDEQCollision],
):
    """
    The entropy-root DEQ surrogate for the ELBM ``entropic_scale``.

    The model encodes the features once. It solves a damped latent fixed point with
    detached physics hints. It then maps the latent onto the interval of the scale, in
    the precision of the run.

    The option ``physics_hint`` selects the direction channel. The value ``newton`` is the
    default and gives a safeguarded Newton step from ``(G, H')``. The value
    ``derivative`` gives a high-gain symlog of ``H'`` itself.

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
        config: EntropicEntropyRootDEQCollision,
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

        self.hidden_dim = cfg.hidden_dim if cfg.hidden_dim is not None else 64
        self.num_layers = cfg.num_layers if cfg.num_layers is not None else 5
        self.encoder_kernel = odd_kernel(
            "encoder_kernel",
            cfg.encoder_kernel if cfg.encoder_kernel is not None else 3,
        )
        self.update_kernel = odd_kernel(
            "update_kernel",
            cfg.update_kernel if cfg.update_kernel is not None else 3,
        )
        self.max_iterations = (
            cfg.deq_max_iterations if cfg.deq_max_iterations is not None else 18
        )
        activation_cls = ACTIVATIONS[cfg.activation]
        self.tol = cfg.deq_tol if cfg.deq_tol is not None else 1e-3
        self.gains = HintGains(
            physics_hint=cfg.physics_hint if cfg.physics_hint is not None else "newton",
            residual=(
                cfg.residual_hint_gain if cfg.residual_hint_gain is not None else 1e10
            ),
            newton=cfg.newton_hint_gain if cfg.newton_hint_gain is not None else 1e3,
            derivative=(
                cfg.derivative_hint_gain
                if cfg.derivative_hint_gain is not None
                else 1e5
            ),
        )
        self.deq_damping = cfg.deq_damping if cfg.deq_damping is not None else 0.1

        self.encoder = FeatureEncoder(
            self.input_feature_channels(),
            self.hidden_dim,
            n_dims=self.context.grid.D,
            dtype=self.numeric.dtype,
            device=self.numeric.device,
            activation_cls=activation_cls,
            kernel_size=self.encoder_kernel,
        )
        self.update_block = UpdateBlock(
            self.hidden_dim,
            n_dims=self.context.grid.D,
            dtype=self.numeric.dtype,
            device=self.numeric.device,
            activation_cls=activation_cls,
            num_layers=self.num_layers,
            damping=self.deq_damping,
            kernel_size=self.update_kernel,
        )

        use_fixed_iter = cfg.use_fixed_iter if cfg.use_fixed_iter is not None else False
        if use_fixed_iter:
            f_solver = "fixed_point_iter"
            b_solver = "fixed_point_iter"
        else:
            f_solver = cfg.f_solver if cfg.f_solver is not None else "broyden"
            b_solver = cfg.b_solver if cfg.b_solver is not None else "broyden"
        ift = cfg.ift if cfg.ift is not None else True
        self.deq_solver = get_deq(
            f_solver=f_solver,
            b_solver=b_solver,
            f_max_iter=self.max_iterations,
            b_max_iter=self.max_iterations,
            f_tol=self.tol,
            b_tol=self.tol,
            ift=ift,
        )
        logger.info(
            "EntropyRootDEQ: torchdeq "
            f"f_solver={f_solver}, b_solver={b_solver}, "
            f"ift={ift}, use_fixed_iter={use_fixed_iter}, "
            f"f_max_iter={self.max_iterations}, f_tol={self.tol}"
        )

        init_conservatively(self, keep=self.update_block.net[-1])

        logger.info(
            "EntropyRootDEQ: damped full-range latent α map "
            f"(physics_hint={self.gains.physics_hint}, "
            f"deq_damping={self.deq_damping:g}, "
            f"hidden_dim={self.hidden_dim}, layers={self.num_layers}, "
            f"encoder_kernel={self.encoder_kernel}, "
            f"update_kernel={self.update_kernel}, "
            f"max_iterations={self.max_iterations}, "
            f"residual_hint_gain={self.gains.residual:g})"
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

        The method solves the latent fixed point from the scale of the last step. It also
        writes ``h_pre`` and ``deq_info``, the report of the solve with a Jacobian probe.
        It does not write ``F_collided``. The physical ELBM collision is
        ``F + αβ(Feq−F)`` with ``β = 1/(2τ)``, and ``τ`` is not on the batch of the
        standalone training. The value ``F + α(Feq−F)`` is the entropy-root mirror and not
        a collision.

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
            # The features are in the run's precision; the cast to the network's
            # dtype is the last step.
            features = features.to(dtype=self.precision.network)
            # Entropy / root geometry stay in the run's precision; do not let bf16
            # autocast touch H / H' / Broyden — that freezes training.
            with torch.autocast(device_type="cuda", enabled=False):
                problem = EntropyProblem.from_fields(
                    fields,
                    dist_label=self.input_spec.input_dists[0],
                    lattice=self.lattice,
                    numeric=self.numeric,
                )
            B, _, *spatial_grid = problem.F.shape

            # Only the encoder convolutions use AMP. Leave injection in the
            # encoder's output dtype (bf16 under AMP) — casting to float32 here
            # zeros learning via the DEQ/IFT path.
            with self.network_autocast():
                injection = self.encoder(features)

            # Last step's scale, detached: see the note in `deq.py`.
            state_init = warm_start_state(self, fields, (B, 1, *spatial_grid))

            def alpha_of(latent: Tensor) -> Tensor:
                delta = self.feature_denormalize(latent)
                return bound_to_interval(delta, *self.config.scale_bounds)

            def func(latent: Tensor) -> Tensor:
                alpha = alpha_of(latent)
                return self.update_block(
                    latent,
                    injection,
                    *problem.hints(alpha, self.config.alpha_min, self.gains),
                )

            # Keep the DEQ fixed-point solver out of any autocast region the trainer
            # wraps the forward in.
            with torch.autocast(device_type="cuda", enabled=False):
                state_out, info = self.deq_solver(func, state_init)
                state = state_out[0] if isinstance(state_out, list) else state_out

            alpha = problem.project(alpha_of(state))

            def held_map() -> Callable[[Tensor], Tensor]:
                hints = problem.hints(
                    alpha_of(state),
                    self.config.alpha_min,
                    self.gains,
                )
                return lambda y: self.update_block.candidate(y, injection, *hints)

            # Do not emit F_collided here: physical ELBM collision is
            # F + αβ(Feq−F) with β=1/(2τ), and τ is not on the standalone training
            # batch. Returning F+α(Feq−F) is the entropy-root mirror, not collision.
            fields.mesoscopic["entropic_scale"] = alpha
            fields.mesoscopic["h_pre"] = problem.H_pre
            fields.mesoscopic["deq_info"] = attach_jacobian_probe(info, held_map, state)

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
