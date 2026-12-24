# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""Tests for learned closure capacity ladders and Hydra overrides."""

from __future__ import annotations

import pytest
from neurde.campaigns.scaling import learned_closure_capacity as nc
from neurde.campaigns.scaling.campaign_schema import CampaignSpec, ReferenceConfig
from tests.support.campaigns import campaign_manifest, seed_entry


def test_mlp_layer_stack_matches_cylinder_reference():
    assert nc.mlp_layer_stack(128, input_dim=4) == [4, 64, 128, 128, 128, 64]
    assert nc.mlp_layer_stack(128, input_dim=2) == [2, 64, 128, 128, 128, 64]


def test_mlp_layer_stack_explicit_rank():
    assert nc.mlp_layer_stack(128, input_dim=4, rank=32) == [
        4,
        64,
        128,
        128,
        128,
        32,
    ]


def test_learning_rate_inv_width():
    assert nc.learning_rate_for_width(
        256, ref_width=128, ref_lr=5e-4, rule="inv_width"
    ) == pytest.approx(2.5e-4)
    assert nc.learning_rate_for_width(
        64, ref_width=128, ref_lr=5e-4, rule="inv_width"
    ) == pytest.approx(1e-3)


def test_scale_point_hydra_overrides():
    point = nc.scale_point_asymmetric(
        64, 64, ref_lr_width=128, ref_lr=5e-4, rule="inv_width"
    )
    overrides = nc.hydra_overrides_for_point(
        point, run_dir="outputs/scaling/cylinder_learned_closure_G/w64"
    )
    assert "data=[flow_around_objects/cylinder]" in overrides
    assert "task=train_component" in overrides
    assert "task.population=G" in overrides
    assert "optimizer.lr=0.001" in overrides
    assert "optimizer.adamw_lr=0.001" in overrides
    assert overrides.index("optimizer.lr=0.001") < overrides.index(
        "optimizer.adamw_lr=0.001"
    )
    assert (
        "model.equilibrium_closure.G.method.coeff_layers=[4, 32, 64, 64, 64, 32]"
        in overrides
    )
    assert "paths.run_dir=outputs/scaling/cylinder_learned_closure_G/w64" in overrides


def test_hydra_overrides_scaled_lrs_win_over_fixed_adamw_lr() -> None:
    point = nc.scale_point_asymmetric(
        256, 256, ref_lr_width=128, ref_lr=1e-3, rule="inv_width"
    )
    overrides = nc.hydra_overrides_for_point(
        point,
        extra=[
            "optimizer=muon",
            "optimizer.adamw_lr=1.0e-3",
            "optimizer.lr=9.9",
        ],
    )
    # inv_width: 1e-3 * 128/256 = 5e-4 for both Muon and AdamW branches.
    assert overrides[-2:] == ["optimizer.lr=0.0005", "optimizer.adamw_lr=0.0005"]
    assert sum(1 for o in overrides if o.startswith("optimizer.adamw_lr=")) == 2
    assert sum(1 for o in overrides if o.startswith("optimizer.lr=")) == 2


def test_asymmetric_scale_point_labels_and_shared_rank():
    point = nc.scale_point_asymmetric(128, 64, rank=64)
    assert point.coeff_width == 128
    assert point.basis_width == 64
    assert point.rank == 64
    assert point.coeff_layers[-1] == point.basis_layers[-1] == 64
    assert point.label == "cw128_bw64_p64"
    assert point.width == 128


def test_default_scale_label_respects_scaling_mode() -> None:
    assert nc.default_scale_label(128, 128, 64, scaling_mode="symmetric") == "w128"
    assert (
        nc.default_scale_label(128, 128, 64, scaling_mode="coeff_only")
        == "cw128_bw128_p64"
    )
    assert (
        nc.default_scale_label(128, 128, 64, scaling_mode="basis_only")
        == "cw128_bw128_p64"
    )
    assert (
        nc.default_scale_label(128, 128, 32, scaling_mode="rank_only")
        == "cw128_bw128_p32"
    )


def test_rank_only_campaign_fixes_widths() -> None:
    campaign = CampaignSpec.model_validate(
        {
            "name": "rank_only_test",
            "reference": {
                "width": 128,
                "coeff_width": 128,
                "basis_width": 128,
                "scaling_mode": "rank_only",
            },
            "axes": {"rank": [16, 32, 64]},
            "compute": {"flop_budgets": [1e15]},
            "training": {
                "global_batch_size": 32,
                "spatial_shape": [100, 80],
                "warmup_steps": 100,
            },
        }
    )
    points = nc.build_scale_points_from_campaign(campaign)
    assert [p.rank for p in points] == [16, 32, 64]
    assert all(p.coeff_width == 128 and p.basis_width == 128 for p in points)
    assert points[0].label == "cw128_bw128_p16"
    assert points[0].coeff_layers[-1] == 16
    assert points[0].basis_layers[-1] == 16
    assert points[0].width == 16
    assert points[-1].width == 64
    # Rank-only keeps reference LR (inv_width axis is fixed width).
    assert points[0].learning_rate == pytest.approx(5e-4)
    assert points[-1].learning_rate == pytest.approx(5e-4)


def test_coeff_only_campaign_builds_fixed_basis():
    campaign = CampaignSpec.model_validate(
        {
            "name": "coeff_only_test",
            "reference": {
                "width": 128,
                "basis_width": 128,
                "rank": 64,
                "scaling_mode": "coeff_only",
            },
            "axes": {"coeff_width": [64, 128]},
            "compute": {"flop_budgets": [1e15]},
            "training": {
                "global_batch_size": 32,
                "spatial_shape": [100, 80],
                "warmup_steps": 100,
            },
        }
    )
    points = nc.build_scale_points_from_campaign(campaign)
    assert len(points) == 2
    assert points[0].label == "cw64_bw128_p64"
    assert points[1].label == "cw128_bw128_p64"
    assert all(p.basis_width == 128 for p in points)
    assert all(p.rank == 64 for p in points)


def test_basis_only_campaign_uses_reference_lr():
    campaign = CampaignSpec.model_validate(
        {
            "name": "basis_only_test",
            "reference": {
                "coeff_width": 128,
                "rank": 64,
                "lr": 5e-4,
                "scaling_mode": "basis_only",
            },
            "axes": {"basis_width": [64, 128]},
            "compute": {"flop_budgets": [1e15]},
            "training": {
                "global_batch_size": 32,
                "spatial_shape": [100, 80],
                "warmup_steps": 100,
            },
        }
    )
    points = nc.build_scale_points_from_campaign(campaign)
    assert len(points) == 2
    assert points[0].learning_rate == pytest.approx(5e-4)
    assert points[1].learning_rate == pytest.approx(5e-4)
    assert points[0].coeff_width == 128
    assert points[0].basis_width == 64
    assert points[0].label == "cw128_bw64_p64"
    assert points[1].label == "cw128_bw128_p64"


def test_scale_point_from_manifest_entry():
    manifest = campaign_manifest(
        reference=ReferenceConfig(
            width=128,
            basis_width=128,
            rank=64,
            lr=5e-4,
            lr_rule="inv_width",
            scaling_mode="coeff_only",
        )
    )
    entry = seed_entry(
        seed_id="cw64_bw128_p64", width=64, coeff_width=64, basis_width=128, rank=64
    )
    point = nc.scale_point_from_manifest_entry(entry, manifest)
    assert point.coeff_layers == tuple(nc.mlp_layer_stack(64, input_dim=4, rank=64))
    assert point.learning_rate == pytest.approx(1e-3)


def test_invalid_width_raises():
    with pytest.raises(ValueError, match="even integer"):
        nc.mlp_layer_stack(33, input_dim=4)
