# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""`neurde.campaigns.scaling.step_planner`: how many steps a FLOP budget buys, and when
it buys none."""

from __future__ import annotations

import pytest
from neurde.campaigns.scaling.campaign_schema import CampaignSpec
from neurde.campaigns.scaling.flop_planner import (
    FlopPlan,
    estimate_learned_closure_flops_per_optimizer_step,
)
from neurde.campaigns.scaling.learned_closure_capacity import scale_point_asymmetric
from neurde.campaigns.scaling.manifest import build_manifest
from neurde.campaigns.scaling.step_planner import (
    REASON_BELOW_MIN_STEPS,
    REASON_BELOW_SINGLE_STEP,
    REASON_INSUFFICIENT_SPAN,
    InfeasibleBudgetPlanError,
    format_flop_budget_label,
    plan_cooldown_steps,
)
from pydantic import ValidationError
from tests.support.campaigns import minimal_campaign


def test_g_to_scales_inversely_with_flops_per_step() -> None:
    campaign = minimal_campaign()
    narrow = estimate_learned_closure_flops_per_optimizer_step(
        scale_point_asymmetric(32, 32), campaign.training
    )
    wide = estimate_learned_closure_flops_per_optimizer_step(
        scale_point_asymmetric(128, 128), campaign.training
    )
    budget = 1e18
    plan_n = plan_cooldown_steps(budget, narrow, campaign)
    plan_w = plan_cooldown_steps(budget, wide, campaign)
    assert plan_w.cooldown_to_step < plan_n.cooldown_to_step


def test_large_width_skips_small_budgets_keeps_large_ones() -> None:
    campaign = minimal_campaign(
        compute={
            "flop_budgets": [1e12, 1e18],
            "min_steps": 100,
        },
        training={
            "global_batch_size": 32,
            "spatial_shape": [200, 200],
            "warmup_steps": 50,
        },
        axes={"width": [32, 256]},
    )
    manifest = build_manifest(campaign)
    w256_cools = [c for c in manifest.cooldown_points if c.seed_id == "w256"]
    w256_skips = [s for s in manifest.skipped_cooldowns if s.seed_id == "w256"]
    assert w256_cools
    assert any(s.reason_code == REASON_BELOW_SINGLE_STEP for s in w256_skips)
    assert any(c.flop_budget >= 1e18 for c in w256_cools)
    w32_cools = [c for c in manifest.cooldown_points if c.seed_id == "w32"]
    assert w32_cools


def test_below_single_step_raises_infeasible() -> None:
    campaign = minimal_campaign(
        compute={"flop_budgets": [1e18]},
        training={
            "global_batch_size": 32,
            "spatial_shape": [100, 80],
            "warmup_steps": 10,
        },
    )
    wide = estimate_learned_closure_flops_per_optimizer_step(
        scale_point_asymmetric(256, 256), campaign.training
    )
    with pytest.raises(InfeasibleBudgetPlanError) as exc:
        plan_cooldown_steps(100.0, wide, campaign)
    assert exc.value.code == REASON_BELOW_SINGLE_STEP


def test_planned_flops_do_not_exceed_budget() -> None:
    campaign = minimal_campaign(
        compute={"flop_budgets": [1e14, 1e15], "min_steps": 100},
        training={
            "global_batch_size": 32,
            "spatial_shape": [100, 80],
            "warmup_steps": 50,
        },
    )
    manifest = build_manifest(campaign)
    for cool in manifest.cooldown_points:
        assert cool.flops_projected_total <= cool.flop_budget * 1.001


def _campaign(
    warmup: int, budgets: tuple[float, ...] = (1e5,), **compute: object
) -> CampaignSpec:
    return minimal_campaign(
        compute={"flop_budgets": list(budgets), "min_steps": 1, **compute},
        training={
            "global_batch_size": 32,
            "spatial_shape": [100, 80],
            "warmup_steps": warmup,
        },
    )


# Ten FLOPs a step, so a budget of B FLOPs allows B / 10 steps.
_TEN_FLOPS_A_STEP = FlopPlan(
    flops_per_optimizer_step=10, n_spatial_points=1, n_parameters=1
)


def test_a_max_steps_cap_holds_when_the_warmup_leaves_less_than_the_span() -> None:
    campaign = _campaign(warmup=1000, max_steps=1100)

    plan = plan_cooldown_steps(1e5, _TEN_FLOPS_A_STEP, campaign)

    assert plan.cooldown_to_step == 1100
    assert plan.cooldown_from_step == 1000


def test_a_max_steps_cap_inside_the_warmup_leaves_no_cooldown() -> None:
    campaign = _campaign(warmup=1000, max_steps=500)

    with pytest.raises(InfeasibleBudgetPlanError) as exc:
        plan_cooldown_steps(1e5, _TEN_FLOPS_A_STEP, campaign)

    assert exc.value.code == REASON_INSUFFICIENT_SPAN


def test_a_max_steps_below_min_steps_is_refused_when_the_campaign_loads() -> None:
    with pytest.raises(ValidationError, match="max_steps=300 is below.*min_steps=500"):
        _campaign(warmup=50, max_steps=300, min_steps=500)


def test_a_max_steps_equal_to_min_steps_is_accepted() -> None:
    assert _campaign(warmup=50, max_steps=500, min_steps=500).compute.max_steps == 500


def test_a_budget_below_min_steps_has_its_own_reason() -> None:
    campaign = _campaign(warmup=50, min_steps=500)

    with pytest.raises(InfeasibleBudgetPlanError) as exc:
        plan_cooldown_steps(2000.0, _TEN_FLOPS_A_STEP, campaign)

    assert exc.value.code == REASON_BELOW_MIN_STEPS


def test_different_budgets_get_different_labels() -> None:
    budgets = [1e14, 1.5e14, 2e14, 2.4e14, 9.6e13, 9.99e13, 1e-5, 5e13]

    labels = [format_flop_budget_label(budget) for budget in budgets]

    assert len(set(labels)) == len(budgets)


def test_a_budget_with_a_whole_mantissa_keeps_its_short_label() -> None:
    assert format_flop_budget_label(5e13) == "b5e13"
    assert format_flop_budget_label(1e14) == "b1e14"
    assert format_flop_budget_label(1.5e14) == "b1.5e14"


def test_the_cooldown_scheduler_gets_the_campaign_cooldown_fraction() -> None:
    campaign = _campaign(warmup=50, budgets=(1e15,), scheduler_cooldown_fraction=0.5)

    manifest = build_manifest(campaign)

    for cool in manifest.cooldown_points:
        assert "scheduler.cooldown_fraction=0.5" in cool.hydra_overrides


@pytest.mark.parametrize("fraction", [0.0, 1.5])
def test_a_cooldown_fraction_outside_the_scheduler_interval_is_refused(
    fraction: float,
) -> None:
    with pytest.raises(ValueError, match="scheduler_cooldown_fraction"):
        _campaign(warmup=50, scheduler_cooldown_fraction=fraction)
