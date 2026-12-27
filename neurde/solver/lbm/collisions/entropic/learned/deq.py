# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Hold DEQ, the learned entropic collision that finds ``alpha`` as a fixed point.

The model is a Deep Equilibrium Model [@Bai2019]. Its fixed-point
iteration computes the entropy balance residual ``H(f_new) - H(f_pre)`` at each step. The
network learns to update ``alpha`` from the current entropy violation. It learns a
generalized Newton method for the root-finding problem. The solve uses the torchdeq
library, with Anderson or Broyden acceleration and implicit differentiation. The model
registers as ``deq``.

The file is one of the DEQ models under ``learned/``. ``collisions/plugins.py`` imports
it. The entropy-root models and ``native_deq.py`` build the same kind of model on other
parts.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any, ClassVar, override

import torch
from torch import Tensor, nn
from torchdeq import get_deq

from neurde.checkpoints.site import NO_CHECKPOINTS, CheckpointSite
from neurde.config.collisions.entropic.learned.deq import EntropicDEQCollision
from neurde.config.common.lattice import LatticeConfig
from neurde.constants import ELBM_BGK_ALPHA
from neurde.fields import Fields
from neurde.fields.variables.spec import VariableSpec
from neurde.kinetic.entropy import boltzmann_h
from neurde.simulation.flop_formulas import estimate_deq_forward_flops
from neurde.solver.base.compile_layout import CompileLayout
from neurde.solver.lbm.collisions.common.collision_registry import register_collision
from neurde.solver.lbm.collisions.common.learned_collision import LearnedCollision
from neurde.solver.lbm.collisions.entropic.entropic import EntropicBGK
from neurde.solver.lbm.collisions.entropic.learned.deq_jac import (
    attach_jacobian_probe,
    deq_variables,
)
from neurde.solver.lbm.collisions.entropic.learned.entropy_root_core import ACTIVATIONS
from neurde.solver.lbm.collisions.entropic.numeric.entropy_root import (
    calculate_entropy_alpha,
    project_alpha_positive_populations,
)
from neurde.utils.ml.layers import resolve_layer_widths
from neurde.utils.newton.direction import scalar_newton_direction
from neurde.utils.tensor import dtype_eps

if TYPE_CHECKING:
    from collections.abc import Mapping

    from neurde.context.context import NeurdeContext
    from neurde.lattice import Lattice
    from neurde.logging import NeurdeProcessLog


class DEQFunction(nn.Module):
    """
    The fixed-point function for the DEQ prediction of ``alpha``.

    The module wraps the update network and the physics computations into one callable
    that torchdeq can iterate on. The call is ``f(z) -> z_new`` with ``z`` the scale
    ``alpha``. The caller injects every other input as an attribute before the solve:
    ``features``, ``F``, ``Feq``, ``lattice_weights`` and ``H_pre``. These are the frozen
    physics hints.

    Args:
        update_net: The update network. Its input is the concatenation along the channel
            axis of the features, ``alpha - 2`` and two entropy hints. Its output lies in
            ``[-1, 1]``.
        alpha_min: The lower end of the range of ``alpha``.
        alpha_max: The upper end of the range onto which the network output
            maps. The range is fixed.
        step_size: The weight of the network prediction in the blend with the current
            ``alpha``. It is in ``(0, 1]``.
        floor: The positivity floor of the populations, from ``Numeric.floor``.
    """

    def __init__(
        self,
        update_net: nn.Module,
        alpha_min: float,
        alpha_max: float,
        step_size: float,
        *,
        floor: float,
    ) -> None:
        super().__init__()
        self.update_net: Callable[..., Any] = update_net
        self.update_net_eager: Callable[..., Any] | None = None
        self.alpha_min = alpha_min
        self.alpha_max = alpha_max
        self.step_size = step_size
        self.floor = floor

        # Injected per-forward (FROZEN physics hints)
        self.features: torch.Tensor | None = None
        self.alpha_init = 2.0  # For NaN recovery
        self.F: torch.Tensor | None = None
        self.Feq: torch.Tensor | None = None
        self.lattice_weights: torch.Tensor | None = None
        self.H_pre: torch.Tensor | None = None

    def compile_update_net(self) -> None:
        """
        Run the update network under ``torch.compile``, keeping the eager one.

        A second call compiles the eager network again, not the compiled one.
        """
        if self.update_net_eager is None:
            self.update_net_eager = self.update_net
        self.update_net = torch.compile(self.update_net_eager)

    @torch.no_grad()
    def hints(
        self,
        alpha: torch.Tensor,
        F: torch.Tensor,
        Feq: torch.Tensor,
        lattice_weights: torch.Tensor,
        H_pre: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Compute the entropy residual and the Newton step at *alpha*, as features.

        The method runs without a graph. It compresses each value with
        ``sign(x) log(1 + |x|)``.

        Args:
            alpha: The current scale.
            F: The populations.
            Feq: The equilibrium of the populations.
            lattice_weights: The weights of the lattice at the temperature of the cells.
            H_pre: The pre-collision H.

        Returns:
            Two tensors: the compressed residual ``H(alpha) - H_pre`` and the compressed
            Newton step.
        """
        H_new, dH_dalpha = calculate_entropy_alpha(F, Feq, lattice_weights, alpha)
        H_new = torch.nan_to_num(H_new, 0.0)
        dH_dalpha = torch.nan_to_num(dH_dalpha, 0.0)

        # Residual G = H(alpha) - H_pre
        residual = H_new - H_pre
        direction, _ = scalar_newton_direction(
            residual,
            dH_dalpha,
            derivative_floor=dtype_eps(residual),
        )
        newton_step = -direction
        return (
            torch.sign(residual) * torch.log1p(torch.abs(residual)),
            torch.sign(newton_step) * torch.log1p(torch.abs(newton_step)),
        )

    def candidate(
        self,
        alpha: torch.Tensor,
        features: torch.Tensor,
        res_feat: torch.Tensor,
        ns_feat: torch.Tensor,
    ) -> torch.Tensor:
        """
        Predict ``alpha`` with the network, before the blend with the current one.

        The network output in ``[-1, 1]`` maps linearly onto
        ``[alpha_min, alpha_max]``.

        Args:
            alpha: The current scale.
            features: The encoded input features.
            res_feat: The compressed entropy residual from :meth:`hints`.
            ns_feat: The compressed Newton step from :meth:`hints`.

        Returns:
            The predicted scale, same shape as *alpha*.
        """
        update_input = torch.cat([features, alpha - 2.0, res_feat, ns_feat], dim=1)
        # Network outputs in [-1, 1], map to FIXED range
        raw_output = self.update_net(update_input)
        alpha_range = self.alpha_max - self.alpha_min
        return self.alpha_min + (raw_output + 1.0) * 0.5 * alpha_range

    def forward(self, alpha: torch.Tensor) -> torch.Tensor:
        """
        Apply one damped update to *alpha*, with the physics hints detached.

        The method replaces NaN and infinite values from the solver, then clamps *alpha* to
        its range. It blends the network prediction with the current ``alpha`` and projects
        the result onto the scales that keep the populations positive.

        Args:
            alpha: The current scale.

        Returns:
            The updated scale, within ``[alpha_min, alpha_max]``.

        Raises:
            RuntimeError: If the caller has not injected the physics.
        """
        # Handle NaN from Anderson solver
        alpha = torch.nan_to_num(
            alpha,
            nan=self.alpha_init,
            posinf=self.alpha_max,
            neginf=self.alpha_min,
        )
        alpha = torch.clamp(alpha, self.alpha_min, self.alpha_max)

        features, F, Feq = self.features, self.F, self.Feq
        lattice_weights, H_pre = self.lattice_weights, self.H_pre
        if F is None or Feq is None or features is None:
            raise RuntimeError(
                "the DEQ function is called before its physics is injected"
            )
        if lattice_weights is None or H_pre is None:
            raise RuntimeError(
                "the DEQ function is called before its physics is injected"
            )

        # 1. Physics hints per iteration, outside the graph; 2. the network's prediction
        hints = self.hints(alpha, F, Feq, lattice_weights, H_pre)
        alpha_pred = self.candidate(alpha, features, *hints)

        # Contractive blend
        alpha_new = (1.0 - self.step_size) * alpha + self.step_size * alpha_pred

        # Discrete positivity (no explicit α_max); head box still applies below.
        alpha_new = torch.clamp(alpha_new, min=self.alpha_min)
        alpha_ref = torch.full_like(alpha_new, ELBM_BGK_ALPHA)
        alpha_new, _ = project_alpha_positive_populations(
            F,
            Feq,
            alpha_new,
            alpha_ref=alpha_ref,
            floor=self.floor,
        )
        alpha_new = torch.clamp(alpha_new, min=self.alpha_min, max=self.alpha_max)

        # G. Handle NaNs
        if torch.isnan(alpha_new).any():
            alpha_new = torch.where(torch.isnan(alpha_new), alpha, alpha_new)

        return alpha_new


@register_collision("entropic", method="deq")
class DEQ(LearnedCollision[EntropicDEQCollision], EntropicBGK[EntropicDEQCollision]):
    """
    The physics-informed deep equilibrium model that predicts the scale ``alpha``.

    The model learns to update ``alpha`` from the current entropy violations.

    Args:
        config: The configuration of the DEQ model.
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

    @override
    def compile_core(self) -> CompileLayout:
        """Compile the update net of the fixed-point function."""
        self.deq_func.compile_update_net()
        return CompileLayout(arm="learned_network", compiled=["deq_func.update_net"])

    @classmethod
    @override
    def variables(cls, D: int) -> tuple[VariableSpec, ...]:
        """Return the entropic scale, the pre-collision H and the fixed-point report."""
        return (*super().variables(D), *deq_variables(cls.__name__))

    def __init__(
        self,
        config: EntropicDEQCollision,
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

        # Build update network
        layer_widths = resolve_layer_widths(
            cfg.layer_widths,
            self.input_feature_channels() + 3,
        )

        # Pointwise (kernel size 1) convolutions with normalization, as in entropy_root_deq.
        layers = []

        # 1. Input Normalization (GroupNorm=1 -> LayerNorm for 2D)
        layers.append(
            nn.GroupNorm(
                1, layer_widths[0], device=self.numeric.device, dtype=self.numeric.dtype
            )
        )

        activation_cls = ACTIVATIONS[cfg.activation]

        conv_cls = {1: nn.Conv1d, 2: nn.Conv2d, 3: nn.Conv3d}.get(
            self.context.grid.D, nn.Conv2d
        )

        for i in range(len(layer_widths) - 1):
            # Spectral Norm for Lipschitz continuity
            layers.append(
                nn.utils.spectral_norm(
                    conv_cls(
                        layer_widths[i],
                        layer_widths[i + 1],
                        kernel_size=1,
                        device=self.numeric.device,
                        dtype=self.numeric.dtype,
                    )
                )
            )

            # Activation (the last layer uses Tanh)
            if i < len(layer_widths) - 2:
                layers.append(activation_cls())
            else:
                layers.append(nn.Tanh())

        update_net = nn.Sequential(*layers)

        # DEQ solver config
        self.max_iterations = (
            cfg.deq_max_iterations if cfg.deq_max_iterations is not None else 30
        )
        self.tol = cfg.deq_tol if cfg.deq_tol is not None else 1e-3
        self.alpha_init = cfg.alpha_init

        # Alpha output range configuration
        self.alpha_min = cfg.alpha_min
        self.alpha_max = cfg.alpha_max

        # Step size for update
        self.step_size = cfg.step_size

        # Create the DEQ function module (holds update_net)
        self.deq_func = DEQFunction(
            update_net,
            self.alpha_min,
            self.alpha_max,
            self.step_size,
            floor=self.numeric.floor,
        )
        self.deq_func.alpha_init = self.alpha_init

        # Solver configuration
        f_solver = cfg.f_solver if cfg.f_solver is not None else "anderson"
        b_solver = cfg.b_solver if cfg.b_solver is not None else "anderson"

        self.deq_solver = get_deq(
            f_solver=f_solver,
            b_solver=b_solver,
            f_max_iter=self.max_iterations,
            b_max_iter=self.max_iterations,
            f_tol=self.tol,
            b_tol=self.tol,
        )
        logger.info(
            f"DEQ: Using torchdeq with f_solver={f_solver}, b_solver={b_solver}"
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
        Write ``entropic_scale`` as the fixed point of the update network.

        The method uses the Anderson or Broyden solver of torchdeq. Implicit
        differentiation gives gradients in ``O(1)`` memory during training. The solve
        starts from the scale of the last step. The method also writes ``h_pre`` and
        ``deq_info``, the report of the solve with a Jacobian probe.

        Args:
            fields: The run's fields.
            features: The features, before any normalization.
            cells: The cells that hold fluid, for the statistics of the
                normalization, or ``None`` for every cell.
        """
        assert features is not None  # a learned collision has features
        features = self.feature_normalize(features, cells=cells)
        # 2. Pre-compute physics quantities
        dist_label = self.input_spec.input_dists[0]
        F = fields.dists[dist_label]
        Feq = fields.dists[dist_label + "eq"]
        # For isothermal (weakly compressible) flows, temperature is not in observables.
        # Use scalar reference_temperature to avoid shape mismatch with static weights.
        temperature = fields.observables.get(
            "temperature", F.new_tensor(self.lattice.reference_temperature)
        )
        # Ensure temperature has at least 2D for lattice.weights compatibility (works for 2D/3D)
        if len(temperature.shape) < 2:
            temperature = temperature.view(*([1, 1] + [1] * self.context.grid.D))
        lattice_weights = self.lattice.weights(temperature)
        H_pre = boltzmann_h(F, self.lattice, temperature)
        H_pre = torch.nan_to_num(H_pre, 0.0)

        # 3. Initialize alpha
        # Last step's scale is this step's warm start. Detached: the field it
        # reads is the one this model wrote with its graph attached, and under
        # `train_component` of the collision an undetached warm start chains autograd across every
        # step of the rollout.
        previous = fields.mesoscopic.get("entropic_scale")
        if previous is not None:
            alpha_init = previous.detach()
        else:
            alpha_init = torch.full_like(
                H_pre, self.alpha_init, dtype=self.numeric.dtype
            )
        alpha_init = torch.clamp(alpha_init, min=self.alpha_min, max=self.alpha_max)

        # 4. Inject physics tensors into DEQ function
        self.deq_func.features = features
        self.deq_func.F = F
        self.deq_func.Feq = Feq
        self.deq_func.lattice_weights = lattice_weights
        self.deq_func.H_pre = H_pre

        # 5. Solve for fixed point using torchdeq
        # torchdeq returns a list of states; take the final one
        z_out, info = self.deq_solver(self.deq_func, alpha_init)
        alpha = z_out[0] if isinstance(z_out, list) else z_out

        # 6. Final clamp to alpha range (fallback) - both scalars, safe to use clamp
        alpha = alpha.clamp(min=self.alpha_min, max=self.alpha_max)

        def held_map() -> Callable[[Tensor], Tensor]:
            hints = self.deq_func.hints(alpha, F, Feq, lattice_weights, H_pre)
            return lambda a: self.deq_func.candidate(a, features, *hints)

        fields.mesoscopic["entropic_scale"] = alpha
        fields.mesoscopic["h_pre"] = H_pre
        fields.mesoscopic["deq_info"] = attach_jacobian_probe(info, held_map, alpha)

    @override
    def network_flops(self, n_cells: int) -> int:
        """The FLOPs of the update network at each iteration of the solve."""
        # The update network reads the features and the three hints.
        return estimate_deq_forward_flops(
            resolve_layer_widths(
                self.config.layer_widths, self.input_feature_channels() + 3
            ),
            n_spatial_points=n_cells,
            lattice_q=self.lattice.Q,
            deq_max_iterations=self.max_iterations,
        )
