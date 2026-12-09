# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Estimate the analytical training FLOPs of one optimizer step of a scaling point.

``FlopPlan`` records the estimate. ``estimate_for_campaign_point`` asks the family for
the estimate and applies the calibration factor of the campaign.

This is a separate file because the step planner and the manifest import ``FlopPlan``.
The families import it only inside their methods, because this file imports the family
table.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from neurde.campaigns.scaling.campaign_schema import CampaignSpec, TrainingConfig
from neurde.campaigns.scaling.families import DeqScalePoint, get_family
from neurde.campaigns.scaling.learned_closure_capacity import (
    ScalePoint,
    learned_closure_mlp_param_count,
)
from neurde.config.components.learned_closure import LearnedClosure, MLPMethodConfig
from neurde.config.components.training import FlopEstimateConfig
from neurde.simulation.flop_formulas import (
    ForwardFlopBreakdown,
    learned_closure_forward_flops,
    mlp_learned_closure_forward_flop_breakdown,
)

__all__ = [
    "FlopPlan",
    "ForwardFlopBreakdown",
    "estimate_for_campaign_point",
    "estimate_learned_closure_flops_per_optimizer_step",
    "mlp_learned_closure_forward_flop_breakdown",
]


@dataclass(frozen=True)
class FlopPlan:
    """
    The FLOP estimate of one optimizer step.

    Args:
        flops_per_optimizer_step: The training FLOPs of one optimizer step.
        n_spatial_points: The spatial points that one rank processes in a step.
        n_parameters: The parameter count of the learned network.
        forward_breakdown: The forward FLOPs split between the coefficient and the basis
            network. ``None`` for a family without that split.
    """

    flops_per_optimizer_step: int
    n_spatial_points: int
    n_parameters: int
    forward_breakdown: ForwardFlopBreakdown | None = None


def estimate_learned_closure_flops_per_optimizer_step(
    point: ScalePoint,
    training: TrainingConfig,
    *,
    world_size: int = 1,
    backward_multiplier: float = 2.0,
    train_step_forward_multiplier: float = 1.0,
    gradient_accumulation_steps: int = 1,
) -> FlopPlan:
    """
    Estimate the training FLOPs of one optimizer step of a learned closure width point.

    The estimate matches ``TrainingFlopEstimator`` for ``model_type=learned_closure`` with a
    fixed ``pred_length`` and no physics baseline. ``training.global_batch_size`` is the
    batch across all ranks. The per-rank batch is that size divided by ``world_size``
    times ``gradient_accumulation_steps``.

    A step counts the forward FLOPs times ``train_step_forward_multiplier``. It adds the
    forward FLOPs times ``pred_length`` and ``backward_multiplier``. The sum is
    multiplied by ``gradient_accumulation_steps``.

    Args:
        point: The point.
        training: The training shape.
        world_size: The number of ranks. Values below 1 count as 1.
        backward_multiplier: The backward FLOPs as a multiple of the forward FLOPs.
        train_step_forward_multiplier: The factor on the forward FLOPs of a step.
        gradient_accumulation_steps: The micro-batches of one optimizer step.

    Returns:
        The estimate.

    Raises:
        ValueError: If the global batch is too small for the world size and the
            accumulation.
    """
    spatial_shape = tuple(int(x) for x in training.spatial_shape)
    world = max(1, int(world_size))
    accum = max(1, int(gradient_accumulation_steps))
    per_rank_batch = int(training.global_batch_size) // (world * accum)
    if per_rank_batch < 1:
        raise ValueError(
            f"global_batch_size={training.global_batch_size} is too small for "
            f"world_size={world} and gradient_accumulation_steps={accum}"
        )
    n_sites = math.prod(spatial_shape)
    n_spatial_points = per_rank_batch * n_sites
    mlp = MLPMethodConfig(
        activation="relu",
        coeff_layers=list(point.coeff_layers),
        basis_layers=list(point.basis_layers),
    )
    learned_closure_cfg = LearnedClosure(
        type="learned_equilibrium",
        method=mlp,
        renormalization=training.renormalization,
    )
    breakdown = mlp_learned_closure_forward_flop_breakdown(
        mlp,
        n_spatial_points=n_spatial_points,
        lattice_q=int(training.lattice_q),
    )
    learned_fwd, _, _ = learned_closure_forward_flops(
        learned_closure_cfg,
        n_spatial_points=n_spatial_points,
        spatial_shape=spatial_shape,
        batch_size=per_rank_batch,
        lattice_q=int(training.lattice_q),
        spatial_dim=int(training.spatial_dim),
    )
    pred_length = max(1, int(training.pred_length))
    cfg = FlopEstimateConfig(
        backward_multiplier=float(backward_multiplier),
        train_step_forward_multiplier=float(train_step_forward_multiplier),
    )
    forward = int(learned_fwd * cfg.train_step_forward_multiplier)
    backward = int(learned_fwd * pred_length * cfg.backward_multiplier)
    train_step = forward + backward
    passes = max(1, int(gradient_accumulation_steps))

    return FlopPlan(
        flops_per_optimizer_step=int(train_step * passes),
        n_spatial_points=n_spatial_points,
        n_parameters=learned_closure_mlp_param_count(point),
        forward_breakdown=breakdown,
    )


def estimate_for_campaign_point(
    point: ScalePoint | DeqScalePoint,
    campaign: CampaignSpec,
) -> FlopPlan:
    """
    Estimate the FLOPs of one step of a point, with the campaign calibration.

    The family gives the estimate. The calibration factor scales it, and the result is
    at least 1.

    Args:
        point: The point.
        campaign: The campaign spec.

    Returns:
        The calibrated estimate.

    Raises:
        ValueError: If ``compute.flop_calibration_factor`` is not positive.
    """
    family = get_family(campaign.family)
    plan = family.estimate_flops(point, campaign)
    scale = float(campaign.compute.flop_calibration_factor)
    if scale <= 0:
        raise ValueError("compute.flop_calibration_factor must be positive")
    if scale == 1.0:
        return plan
    scaled = int(round(plan.flops_per_optimizer_step * scale))
    return FlopPlan(
        flops_per_optimizer_step=max(1, scaled),
        n_spatial_points=plan.n_spatial_points,
        n_parameters=plan.n_parameters,
        forward_breakdown=plan.forward_breakdown,
    )
