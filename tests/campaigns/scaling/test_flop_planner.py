# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""`neurde.campaigns.scaling.flop_planner`: FLOPs per optimizer step of a learned closure scale
point."""

from __future__ import annotations

import pytest
from neurde.campaigns.scaling.campaign_schema import (
    TrainingConfig,
)
from neurde.campaigns.scaling.flop_planner import (
    estimate_learned_closure_flops_per_optimizer_step,
    mlp_learned_closure_forward_flop_breakdown,
)
from neurde.campaigns.scaling.learned_closure_capacity import scale_point_asymmetric
from neurde.config.components.learned_closure import MLPMethodConfig


def test_flops_per_step_increase_with_width() -> None:
    training = TrainingConfig(global_batch_size=16, spatial_shape=[64, 64])
    narrow = estimate_learned_closure_flops_per_optimizer_step(
        scale_point_asymmetric(32, 32), training
    )
    wide = estimate_learned_closure_flops_per_optimizer_step(
        scale_point_asymmetric(128, 128), training
    )
    assert wide.flops_per_optimizer_step > narrow.flops_per_optimizer_step
    assert wide.n_parameters > narrow.n_parameters


def test_coeff_branch_dominates_forward_flops_on_cylinder_grid() -> None:
    training = TrainingConfig(global_batch_size=32, spatial_shape=[500, 300])
    point = scale_point_asymmetric(128, 128)
    plan = estimate_learned_closure_flops_per_optimizer_step(
        point, training, world_size=8
    )
    assert plan.forward_breakdown is not None
    assert plan.forward_breakdown.coeff_fraction > 0.98
    assert plan.forward_breakdown.basis_fraction < 0.01


def test_basis_only_width_change_barely_moves_flops() -> None:
    training = TrainingConfig(global_batch_size=32, spatial_shape=[500, 300])
    narrow_basis = scale_point_asymmetric(128, 64, rank=64)
    wide_basis = scale_point_asymmetric(128, 256, rank=64)
    narrow = estimate_learned_closure_flops_per_optimizer_step(narrow_basis, training)
    wide = estimate_learned_closure_flops_per_optimizer_step(wide_basis, training)
    rel_diff = (
        abs(wide.flops_per_optimizer_step - narrow.flops_per_optimizer_step)
        / narrow.flops_per_optimizer_step
    )
    assert rel_diff < 1e-5


def test_flop_breakdown_matches_mlp_helper() -> None:
    model_config = MLPMethodConfig(
        activation="relu",
        coeff_layers=[4, 64, 128, 128, 128, 64],
        basis_layers=[2, 64, 128, 128, 128, 64],
    )
    breakdown = mlp_learned_closure_forward_flop_breakdown(
        model_config, n_spatial_points=10_000, lattice_q=9
    )
    assert breakdown.total_forward == (
        breakdown.coeff_forward
        + breakdown.basis_forward
        + breakdown.contraction_forward
        + breakdown.exp_forward
    )


def test_flops_per_step_scales_with_world_size() -> None:
    training = TrainingConfig(global_batch_size=32, spatial_shape=[64, 64])
    single = estimate_learned_closure_flops_per_optimizer_step(
        scale_point_asymmetric(128, 128), training, world_size=1
    )
    eight = estimate_learned_closure_flops_per_optimizer_step(
        scale_point_asymmetric(128, 128), training, world_size=8
    )
    assert eight.flops_per_optimizer_step * 8 == pytest.approx(
        single.flops_per_optimizer_step, rel=1e-3
    )
