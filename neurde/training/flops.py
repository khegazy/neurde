# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The analytical FLOP estimate of one training step and its running totals.

``TrainingFlopEstimator`` composes the formula kernels of
``neurde.simulation.flop_formulas`` into the FLOPs of one optimizer step.
``FlopBreakdown`` holds one estimate and ``FlopAccumulator`` totals them.

It is a separate file because ``flop_tracking.py`` is its only caller in the package and
adds the run state to it. The formulas stay in ``neurde.simulation.flop_formulas``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel

from neurde.config.collisions.entropic.learned.deq import EntropicDEQCollision
from neurde.config.collisions.entropic.learned.entropy_root_deq import (
    EntropicEntropyRootDEQCollision,
)
from neurde.config.collisions.entropic.learned.mlp import EntropicMLPCollision
from neurde.config.collisions.entropic.learned.native_deq import (
    EntropicNativeDEQCollision,
)
from neurde.config.collisions.entropic.learned.paper_entropy_root_deq import (
    EntropicPaperEntropyRootDEQCollision,
)
from neurde.config.collisions.kbc.learned.mlp import KBCMLPCollision
from neurde.config.components.closure_base import ClosureConfig
from neurde.config.components.training import FlopEstimateConfig
from neurde.equilibrium_closures.base_equilibrium import BaseEquilibrium
from neurde.equilibrium_closures.learned.equilibrium import LearnedEquilibrium
from neurde.simulation.access import solver_of
from neurde.simulation.flop_formulas import (
    branch_flop_log_metrics,
    count_parameters,
    dense_net_flops,
    dense_scale_flops,
    estimate_deq_forward_flops,
    estimate_entropy_root_deq_forward_flops,
    learned_closure_cfg_with_resolved_vit_channels,
    learned_closure_forward_flops,
)
from neurde.solver.base import KineticSolver
from neurde.solver.lbm.collisions.common.base_collision import BaseCollision
from neurde.solver.lbm.collisions.entropic.entropic import LearnedEntropicBGK
from neurde.solver.lbm.collisions.entropic.learned.entropy_root_deq import (
    EntropyRootDEQ,
)
from neurde.solver.lbm.collisions.entropic.learned.native_deq import NativeDEQ
from neurde.solver.lbm.collisions.entropic.learned.paper_entropy_root_deq import (
    PaperEntropyRootDEQ,
)
from neurde.solver.lbm.collisions.kbc.kbc import LearnedKBC
from neurde.solver.lbm.collisions.learned.corbetta import Corbetta, LearnedRelaxation
from neurde.solver.lbm.solver import LBMSolver
from neurde.solver.surrogate.network import NetworkSurrogate

if TYPE_CHECKING:
    from neurde import DistributedNeurdeModel
    from neurde.solver.base import BaseSolver


@dataclass(frozen=True)
class FlopBreakdown:
    """
    The FLOPs of one training optimizer step.

    Args:
        forward: The FLOPs of the forward passes.
        backward: The FLOPs of the backward pass.
        train_step: The FLOPs of the whole step. It is ``forward + backward``, scaled by
            the optimizer overhead when the config includes it.
        components: The FLOPs of the learned components, by component name.
    """

    forward: int
    backward: int
    train_step: int
    components: dict[str, int] = field(default_factory=dict)


@dataclass
class FlopAccumulator:
    """
    The running totals of the FLOPs over optimizer steps.

    Args:
        forward: The total FLOPs of the forward passes.
        backward: The total FLOPs of the backward passes.
        train_step: The total FLOPs of the steps.
        components: The total FLOPs by component name.
    """

    forward: int = 0
    backward: int = 0
    train_step: int = 0
    components: dict[str, int] = field(default_factory=dict)

    def add(self, breakdown: FlopBreakdown) -> None:
        """
        Add the FLOPs of one step to the totals.

        Args:
            breakdown: The estimate of the step.
        """
        self.forward += breakdown.forward
        self.backward += breakdown.backward
        self.train_step += breakdown.train_step
        for key, value in breakdown.components.items():
            self.components[key] = self.components.get(key, 0) + value

    def state_dict(self) -> dict[str, Any]:
        """
        Return the totals for a checkpoint.

        Returns:
            The totals as a dictionary of integers, with ``components`` as a dictionary.
        """
        return {
            "forward": self.forward,
            "backward": self.backward,
            "train_step": self.train_step,
            "components": dict(self.components),
        }

    def load_state_dict(self, state: dict[str, Any] | None) -> None:
        """
        Restore the totals from a checkpoint.

        Args:
            state: The dictionary that :meth:`state_dict` returned. None or an empty
                dictionary changes nothing.
        """
        if not state:
            return
        self.forward = int(state.get("forward", 0))
        self.backward = int(state.get("backward", 0))
        self.train_step = int(state.get("train_step", 0))
        raw_components = state.get("components")
        self.components = (
            {str(k): int(v) for k, v in raw_components.items()}
            if isinstance(raw_components, dict)
            else {}
        )

    def as_log_dict(self, prefix: str = "flops") -> dict[str, float]:
        """
        Return the cumulative FLOP metrics, aligned to the step.

        Args:
            prefix: The tracker prefix of the metric names. Default ``"flops"``.

        Returns:
            The cumulative forward, backward, train-step and component FLOPs under
            ``<prefix>/cumulative_*``, and the branch metrics of the components.
        """
        metrics: dict[str, float] = {
            f"{prefix}/cumulative_forward": float(self.forward),
            f"{prefix}/cumulative_backward": float(self.backward),
            f"{prefix}/cumulative_train_step": float(self.train_step),
        }
        for key, value in sorted(self.components.items()):
            metrics[f"{prefix}/cumulative_components/{key}"] = float(value)
        metrics.update(
            branch_flop_log_metrics(self.components, prefix=prefix, cumulative=True)
        )
        return metrics


# The probe reads whichever of several attributes a dataset carries.
def require_spatial_shape_from_dataset(dataset: object) -> tuple[int, ...]:
    """
    Return a positive spatial grid shape for the FLOP estimate.

    The function reads ``dataset.spatial_resolution``, the compose-time target grid. If
    that is empty, it reads the loaded discretization grid, then
    ``dataset.spatial_shape``. A run without data-tier overrides still has a valid shape
    that way.

    Args:
        dataset: The train dataset, or any object with one of those attributes.

    Returns:
        The number of cells along each spatial axis.

    Raises:
        ValueError: If no attribute gives a shape, or an entry is not positive.
    """
    spatial = getattr(dataset, "spatial_resolution", None)
    if not spatial:
        discretization = getattr(dataset, "discretization", None)
        spatial_cfg = getattr(discretization, "spatial", None)
        spatial = getattr(spatial_cfg, "grid", None)
    if not spatial:
        spatial = getattr(dataset, "spatial_shape", None)
    if not spatial:
        raise ValueError(
            "FLOP estimation requires a positive spatial grid shape. Set "
            "task.train.dataset.spatial_resolution (or case.data_tier) at compose "
            "time, or ensure dataset.discretization.spatial.grid or "
            "dataset.spatial_shape is available. "
            f"Got spatial_resolution={getattr(dataset, 'spatial_resolution', None)!r} "
            f"on {type(dataset).__name__}."
        )
    shape = tuple(int(x) for x in spatial)
    if not shape or any(dim <= 0 for dim in shape):
        raise ValueError(
            "dataset.spatial_resolution must be a list of positive integers; "
            f"got {spatial!r}."
        )
    return shape


def _lattice_q(model: DistributedNeurdeModel) -> int:
    """The velocities of the model's lattice, or 9 for a surrogate with none."""
    lattice = solver_of(model).lattice
    return 9 if lattice is None else lattice.Q


class TrainingFlopEstimator:
    """
    The FLOP estimator for one model type and one training batch.

    Call :meth:`update_pred_length` when the curriculum changes the rollout horizon.

    Args:
        model: The model the run trains, possibly wrapped in DDP.
        model_type: The kind of model the run trains.
        dataset: The train dataset. It supplies the spatial grid.
        batch_size: The samples per optimizer step on this rank.
        equilibrium_closures: The closure configs by population. A learned closure run uses
            them when the model carries none.
        population: The population that a closure task trains.
        pred_length: The rollout horizon in steps.
        flop_config: The ``loop.flops`` overrides. None uses the defaults.

    Raises:
        TypeError: If ``model`` is a ``ModuleDict`` of components, which has no single
            context to size.

    Attributes:
        model_type: The kind of model the run trains.
        batch_size: The samples per optimizer step on this rank.
        pred_length: The rollout horizon in steps.
        consecutive_map: The runs of the targets, set by :meth:`set_targets`.
        flop_config: The FLOP estimate config in use.
        equilibrium_closures: The closure configs by population.
        population: The population that a closure task trains.
        spatial_shape: The number of cells along each spatial axis.
        n_spatial_points: The cells of the batch: ``batch_size`` times the cells of one
            grid.
        lattice_q: The number of velocities of the lattice.
        spatial_dim: The number of spatial dimensions.
        n_parameters: The parameter count of the model.
    """

    def __init__(
        self,
        model: DistributedNeurdeModel,
        model_type: str,
        dataset: object,
        batch_size: int,
        *,
        equilibrium_closures: Mapping[str, ClosureConfig] | None = None,
        population: str | None = None,
        pred_length: int = 1,
        flop_config: FlopEstimateConfig | None = None,
    ) -> None:
        self.model_type = model_type
        self.batch_size = batch_size
        self.pred_length = pred_length
        self.consecutive_map: list[tuple[bool, int]] = []
        self.flop_config = flop_config or FlopEstimateConfig()
        self.equilibrium_closures = dict(equilibrium_closures or {})
        self.population = population
        core = model.module if isinstance(model, DistributedDataParallel) else model
        if isinstance(core, nn.ModuleDict):
            raise TypeError("a ModuleDict of components has no single context to size")
        self._core: BaseSolver | BaseEquilibrium[Any] | BaseCollision[Any] = core
        self.spatial_shape = require_spatial_shape_from_dataset(dataset)
        self.n_spatial_points = self.batch_size * math.prod(self.spatial_shape)
        self.lattice_q = _lattice_q(model)
        self.spatial_dim = self._core.context.grid.D
        self.n_parameters = count_parameters(self._core)

    def update_pred_length(self, pred_length: int) -> None:
        """
        Set the rollout horizon.

        Args:
            pred_length: The rollout horizon in steps.
        """
        self.pred_length = pred_length

    def set_targets(self, consecutive_map: Sequence[tuple[bool, int]]) -> None:
        """
        Set the runs of the targets of the batch.

        The estimate counts a consecutive run as differentiable steps and a spaced run
        as steps rolled without a graph.

        Args:
            consecutive_map: ``AccumulationPlan.consecutive_map``:
                ``(is_consecutive, run_length)`` pairs.
        """
        self.consecutive_map = list(consecutive_map)

    def step_counts(self) -> tuple[int, int]:
        """
        Return the differentiable and the graph-free solver steps of one batch.

        A consecutive run of ``n`` targets is ``n`` differentiable steps. A spaced run
        (IPTA) is rolled to without a graph, over the horizon that its consecutive runs
        do not cover. One more differentiable step scores each of its ``n`` targets
        (:mod:`neurde.training.grad_strategies.chunked`). With no targets known, the
        whole horizon is differentiable.

        Returns:
            The number of differentiable steps and the number of graph-free steps.
        """
        horizon = max(1, self.pred_length)
        if not self.consecutive_map:
            return horizon, 0
        dense = sum(n for is_consecutive, n in self.consecutive_map if is_consecutive)
        spaced = sum(
            n for is_consecutive, n in self.consecutive_map if not is_consecutive
        )
        return dense + spaced, max(0, horizon - dense) if spaced else 0

    def set_batch_size(self, batch_size: int) -> None:
        """
        Set the samples per rank, after the gradient-accumulation plan.

        Args:
            batch_size: The samples per optimizer step on this rank.
        """
        self.batch_size = batch_size
        self.n_spatial_points = self.batch_size * math.prod(self.spatial_shape)

    def _learned_forward(self) -> tuple[int, dict[str, int]]:
        components: dict[str, int] = {}
        total = 0
        core = self._core

        if self.model_type == "learned_closure":
            equilibrium = core if isinstance(core, BaseEquilibrium) else None
            learned_closure_cfg = (
                None if equilibrium is None else equilibrium.model_config
            )
            if learned_closure_cfg is None:
                dist = self.population
                if dist is None or dist not in self.equilibrium_closures:
                    return 0, components
                learned_closure_cfg = self.equilibrium_closures[dist]
            dist = self.population or (
                "F" if equilibrium is None else equilibrium.label
            )
            f, suffix, extras = learned_closure_forward_flops(
                learned_closure_cfg_with_resolved_vit_channels(
                    learned_closure_cfg, core
                ),
                n_spatial_points=self.n_spatial_points,
                spatial_shape=self.spatial_shape,
                batch_size=self.batch_size,
                lattice_q=self.lattice_q,
                spatial_dim=self.spatial_dim,
            )
            if suffix is not None:
                components[f"learned_closure_{dist}_{suffix}"] = f
                for key, value in extras.items():
                    components[f"learned_closure_{dist}_{key}"] = value
                total += f
            return total, components

        solver = solver_of(core)
        if self.model_type == "solver" and isinstance(solver, KineticSolver):
            for label, equilibrium in solver.equilibria.items():
                if not isinstance(equilibrium, LearnedEquilibrium):
                    continue
                f, suffix, extras = learned_closure_forward_flops(
                    learned_closure_cfg_with_resolved_vit_channels(
                        equilibrium.model_config, equilibrium
                    ),
                    n_spatial_points=self.n_spatial_points,
                    spatial_shape=self.spatial_shape,
                    batch_size=self.batch_size,
                    lattice_q=self.lattice_q,
                    spatial_dim=self.spatial_dim,
                )
                if suffix is None:
                    continue
                components[f"learned_closure_{label}_{suffix}"] = f
                for key, value in extras.items():
                    components[f"learned_closure_{label}_{key}"] = value
                total += f
            collision = solver.collision if isinstance(solver, LBMSolver) else None
            f, collision_components = self._learned_collision_forward(collision)
            components.update(collision_components)
            total += f
            return total, components

        if self.model_type == "collision":
            return self._learned_collision_forward(core)

        if self.model_type == "surrogate" and isinstance(solver, NetworkSurrogate):
            total = self.batch_size * solver.network_forward_flops(self.spatial_shape)
            components["surrogate_network"] = total

        return total, components

    def _learned_collision_forward(self, core: object) -> tuple[int, dict[str, int]]:
        components: dict[str, int] = {}
        if isinstance(core, Corbetta):
            # The network of each population runs on every cell once per isometry it
            # averages over. The averaging and the moment correction are not counted.
            f = 0
            for network in core.networks.values():
                assert isinstance(network, LearnedRelaxation)
                n_images, n_nodes = network.perms.shape
                f += dense_net_flops(
                    [n_nodes, *core.config.hidden, n_nodes],
                    n_samples=self.n_spatial_points * n_images,
                )
            components["collision/corbetta"] = f
            return f, components
        if not isinstance(core, LearnedEntropicBGK | LearnedKBC):
            return 0, components

        cfg = core.config
        if isinstance(core, EntropyRootDEQ | PaperEntropyRootDEQ) and isinstance(
            cfg, EntropicEntropyRootDEQCollision | EntropicPaperEntropyRootDEQCollision
        ):
            # The module resolved the config's defaults when it was built.
            f = estimate_entropy_root_deq_forward_flops(
                in_channels=core.input_feature_channels(),
                hidden_dim=core.hidden_dim,
                num_layers=core.num_layers,
                n_spatial_points=self.n_spatial_points,
                lattice_q=self.lattice_q,
                deq_max_iterations=core.max_iterations,
            )
            components["collision/entropic_entropy_root_deq"] = f
            return f, components

        if isinstance(core, NativeDEQ) and isinstance(cfg, EntropicNativeDEQCollision):
            f = estimate_entropy_root_deq_forward_flops(
                in_channels=core.input_feature_channels(),
                hidden_dim=cfg.hidden_dim,
                num_layers=cfg.num_layers,
                n_spatial_points=self.n_spatial_points,
                lattice_q=self.lattice_q,
                deq_max_iterations=cfg.solver.max_iterations,
            )
            components["collision/entropic_native_deq"] = f
            return f, components

        if isinstance(cfg, EntropicDEQCollision):
            widths = list(cfg.layer_widths)
            in_ch = widths[0]
            if in_ch == -1:
                # Classic DEQ concatenates three physics hints onto features.
                in_ch = core.input_feature_channels() + 3
            layers = [in_ch, *list(widths[1:])]
            f = estimate_deq_forward_flops(
                layers,
                n_spatial_points=self.n_spatial_points,
                lattice_q=self.lattice_q,
                deq_max_iterations=int(
                    cfg.deq_max_iterations if cfg.deq_max_iterations is not None else 10
                ),
            )
            components["collision/entropic_deq"] = f
            return f, components

        if isinstance(cfg, EntropicMLPCollision | KBCMLPCollision):
            widths = list(cfg.layer_widths)
            in_ch = widths[0]
            if in_ch == -1:
                in_ch = core.input_feature_channels()
            layers = [in_ch, *list(widths[1:])]
            f = dense_scale_flops(layers, n_samples=self.n_spatial_points)
            key = (
                "collision/kbc_mlp"
                if isinstance(cfg, KBCMLPCollision)
                else "collision/entropic_mlp"
            )
            components[key] = f
            return f, components

        return 0, components

    def estimate(self) -> FlopBreakdown:
        """
        Estimate the FLOPs of one optimizer step.

        A learned closure or collision run evaluates the trained component once. A solver run
        evaluates the learned components at each step, plus the optional physics
        baseline. A surrogate run evaluates its network at each step. A step with a graph costs ``train_step_forward_multiplier`` forward
        passes. A step without a graph costs one plain forward pass. The backward pass
        costs ``backward_multiplier`` forward passes of the learned components for each
        differentiable step. The optimizer overhead scales the total when the config
        includes it.

        Returns:
            The FLOPs of the step.
        """
        cfg = self.flop_config
        learned_fwd, components = self._learned_forward()

        if self.model_type in ("learned_closure", "collision"):
            # One evaluation of the component being trained.
            grad_steps = 1
            forward = int(learned_fwd * cfg.train_step_forward_multiplier)
        else:
            # Solver: Learned closure each step + optional physics baseline per step; a step with
            # a graph costs the forward multiplier, one without it a plain forward.
            grad_steps, graph_free_steps = self.step_counts()
            per_step = learned_fwd + (cfg.physics_forward_per_step or 0)
            forward = int(
                (grad_steps * cfg.train_step_forward_multiplier + graph_free_steps)
                * per_step
            )
        backward = int(learned_fwd * grad_steps * cfg.backward_multiplier)
        train_step = forward + backward
        if cfg.include_optimizer_overhead:
            train_step = int(train_step * cfg.optimizer_overhead_multiplier)

        return FlopBreakdown(
            forward=forward,
            backward=backward,
            train_step=train_step,
            components=components,
        )
