# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""`neurde.campaigns.scaling.families.stabilizer_deq`: layer stack, FLOPs and input
requirements."""

from __future__ import annotations

from pathlib import Path

import pytest
from neurde.campaigns.scaling.campaign_schema import CampaignSpec
from neurde.campaigns.scaling.families.stabilizer_deq import (
    StabilizerDEQFamily,
    deq_layer_stack,
    deq_update_net_param_count,
    scale_point_deq,
)
from neurde.simulation.flop_formulas import estimate_deq_forward_flops
from tests.support.campaigns import write_resume_run_dir


def test_deq_layer_stack_matches_default_shape() -> None:
    assert deq_layer_stack(64, input_dim=16) == [16, 64, 32, 1]


def test_deq_flops_scale_with_width_and_iters() -> None:
    narrow = estimate_deq_forward_flops(
        deq_layer_stack(32, input_dim=16),
        n_spatial_points=1000,
        lattice_q=9,
        deq_max_iterations=10,
    )
    wide = estimate_deq_forward_flops(
        deq_layer_stack(128, input_dim=16),
        n_spatial_points=1000,
        lattice_q=9,
        deq_max_iterations=10,
    )
    more_iters = estimate_deq_forward_flops(
        deq_layer_stack(32, input_dim=16),
        n_spatial_points=1000,
        lattice_q=9,
        deq_max_iterations=20,
    )
    assert wide > narrow
    assert more_iters == 2 * narrow
    assert deq_update_net_param_count(deq_layer_stack(64, input_dim=16)) > 0


def test_stabilizer_deq_requires_feature_channels() -> None:
    with pytest.raises(ValueError, match="stabilizer_feature_channels"):
        CampaignSpec.model_validate(
            {
                "name": "deq_bad",
                "family": "stabilizer_deq",
                "task": "train_collision",
                "axes": {"hidden_width": [64]},
                "compute": {"flop_budgets": [1e15]},
                "training": {
                    "global_batch_size": 8,
                    "spatial_shape": [64, 64],
                    "warmup_steps": 50,
                },
            }
        )


def test_a_resume_run_of_another_width_is_refused_naming_the_layers(
    tmp_path: Path,
) -> None:
    family = StabilizerDEQFamily()
    stored = scale_point_deq(32, input_dim=16)
    resume_root = write_resume_run_dir(
        tmp_path / "w32",
        family.hydra_overrides_for_point(
            stored,
            case="taylor_green_vortex/Re-50k_Ma-1en1",
            model="stabilizer_deq_mlp",
            task="train_collision",
            population="",
        ),
    )

    family.assert_resume_matches(resume_root, stored)
    with pytest.raises(ValueError, match="layer_widths"):
        family.assert_resume_matches(resume_root, scale_point_deq(64, input_dim=16))
