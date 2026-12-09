# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""`neurde.campaigns.scaling.manifest`: the seed runs and cooldown branches a campaign
plans, including the stabilizer-DEQ family and the planning CLI."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from neurde.campaigns.scaling.campaign_schema import (
    CampaignSpec,
)
from neurde.campaigns.scaling.capacity import DeqCapacity, LearnedClosureCapacity
from neurde.campaigns.scaling.families import get_family
from neurde.campaigns.scaling.flop_planner import (
    estimate_learned_closure_flops_per_optimizer_step,
)
from neurde.campaigns.scaling.learned_closure_capacity import scale_point_asymmetric
from neurde.campaigns.scaling.manifest import CampaignManifest, build_manifest
from tests.support.campaigns import minimal_campaign


def test_stabilizer_deq_manifest_plans() -> None:
    campaign = CampaignSpec.model_validate(
        {
            "name": "deq_test",
            "family": "stabilizer_deq",
            "case": "taylor_green_vortex/Re-50k_Ma-1en1",
            "model": "stabilizer_deq",
            "task": "train_collision",
            "population": "",
            "reference": {"width": 64, "lr": 5e-4, "lr_rule": "inv_width"},
            "axes": {"hidden_width": [32, 64]},
            "compute": {"flop_budgets": [1e16], "min_steps": 100},
            "training": {
                "global_batch_size": 8,
                "spatial_shape": [64, 64],
                "warmup_steps": 50,
                "stabilizer_feature_channels": 13,
                "deq_max_iterations": 10,
            },
            "launcher": {"nodes": 1, "gpus_per_node": 1},
            "fixed_overrides": ["model.stabilizer.type=deq"],
        }
    )
    manifest = build_manifest(campaign)
    assert manifest.family == "stabilizer_deq"
    assert {s.seed_id for s in manifest.seed_runs} == {"hw32", "hw64"}
    for seed in manifest.seed_runs:
        assert seed.hidden_width == seed.width
        assert isinstance(seed.capacity, DeqCapacity)
        assert seed.capacity.deq_max_iterations == 10
        assert seed.capacity.layer_widths[-1] == 1
        joined = "\n".join(seed.hydra_overrides)
        assert "task=train_collision" in joined
        assert "model.stabilizer.layer_widths=" in joined
        assert "task.population=" not in joined
        assert seed.n_parameters > 0
        assert seed.flops_per_step > 0
    assert len(manifest.cooldown_points) == 2


def test_rank_only_manifest_labels() -> None:
    campaign = CampaignSpec.model_validate(
        {
            "name": "rank_only_manifest",
            "family": "learned_closure_mlp",
            "reference": {
                "width": 128,
                "coeff_width": 128,
                "basis_width": 128,
                "scaling_mode": "rank_only",
            },
            "axes": {"rank": [32, 64]},
            "compute": {"flop_budgets": [1e18]},
            "training": {
                "global_batch_size": 32,
                "spatial_shape": [100, 80],
                "warmup_steps": 100,
            },
        }
    )
    manifest = build_manifest(campaign)
    assert manifest.family == "learned_closure_mlp"
    assert {s.seed_id for s in manifest.seed_runs} == {
        "cw128_bw128_p32",
        "cw128_bw128_p64",
    }
    for seed in manifest.seed_runs:
        assert seed.coeff_width == 128
        assert seed.rank in (32, 64)
        assert seed.width == seed.rank
        assert isinstance(seed.capacity, LearnedClosureCapacity)
        assert seed.capacity.rank == seed.rank


def test_manifest_uses_launcher_world_size_for_flops() -> None:
    campaign = minimal_campaign(
        launcher={"nodes": 1, "gpus_per_node": 8},
        training={
            "global_batch_size": 32,
            "spatial_shape": [100, 80],
            "warmup_steps": 100,
        },
    )
    manifest = build_manifest(campaign)
    w128 = next(s for s in manifest.seed_runs if s.seed_id == "w128")
    distributed = estimate_learned_closure_flops_per_optimizer_step(
        scale_point_asymmetric(128, 128), campaign.training, world_size=8
    )
    assert w128.flops_per_step == distributed.flops_per_optimizer_step


def test_manifest_coeff_only_seed_labels() -> None:
    campaign = minimal_campaign(
        reference={
            "width": 128,
            "basis_width": 128,
            "rank": 64,
            "scaling_mode": "coeff_only",
        },
        axes={"coeff_width": [64, 128]},
    )
    manifest = build_manifest(campaign)
    assert {s.seed_id for s in manifest.seed_runs} == {
        "cw64_bw128_p64",
        "cw128_bw128_p64",
    }
    for seed in manifest.seed_runs:
        assert seed.basis_width == 128
        assert seed.coeff_forward_fraction is not None
        assert seed.coeff_forward_fraction > 0.9


def test_manifest_one_seed_many_cooldowns() -> None:
    campaign = minimal_campaign()
    manifest = build_manifest(campaign)
    assert len(manifest.seed_runs) == 2
    assert len(manifest.cooldown_points) == 4
    by_seed: dict[str, int] = {}
    for cool in manifest.cooldown_points:
        by_seed[cool.seed_id] = by_seed.get(cool.seed_id, 0) + 1
    assert by_seed == {"w32": 2, "w128": 2}


def test_seed_milestones_union_of_branch_steps() -> None:
    campaign = minimal_campaign()
    manifest = build_manifest(campaign)
    w128 = next(s for s in manifest.seed_runs if s.seed_id == "w128")
    branch = sorted(
        c.cooldown_from_step for c in manifest.cooldown_points if c.seed_id == "w128"
    )
    assert branch
    assert set(branch).issubset(set(w128.milestone_steps))
    assert w128.max_steps == max(branch)


def test_cooldown_manifest_uses_branch_checkpoint_not_seed_resume() -> None:
    campaign = minimal_campaign()
    manifest = build_manifest(campaign)
    for cool in manifest.cooldown_points:
        joined = "\n".join(cool.hydra_overrides)
        assert "paths.resume_from=" not in joined
        assert "task.train.resume_scheduler=false" in joined
        assert "task.train.resume_tracker=false" in joined
        assert cool.paths_run_dir.endswith(f"/cooldown/{cool.budget_label}")
        assert cool.seed_paths_run_dir.endswith("/seed")


def test_cooldown_branch_starts_after_warmup() -> None:
    campaign = minimal_campaign()
    manifest = build_manifest(campaign)
    warmup = campaign.training.warmup_steps
    for cool in manifest.cooldown_points:
        assert cool.cooldown_from_step >= warmup
    for seed in manifest.seed_runs:
        assert seed.max_steps >= warmup
        assert all(s >= warmup for s in seed.milestone_steps)


def test_plan_campaign_cli_writes_the_cylinder_manifest(tmp_path: Path) -> None:
    repo = Path(__file__).resolve().parents[3]
    out = tmp_path / "campaign_manifest.json"

    result = subprocess.run(
        [
            sys.executable,
            str(repo / "scripts/campaigns/scaling/plan_campaign.py"),
            "--output",
            str(out),
        ],
        cwd=repo,
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    data = json.loads(out.read_text())
    assert len(data["seed_runs"]) == 5
    assert len(data["cooldown_points"]) == 29
    for cool in data["cooldown_points"]:
        assert cool["flops_projected_total"] <= cool["flop_budget"] * 1.001


def test_a_written_manifest_loads_back_and_rebuilds_its_points(tmp_path: Path) -> None:
    campaign = minimal_campaign()
    manifest = build_manifest(campaign)

    loaded = CampaignManifest.load(manifest.write_json(tmp_path / "manifest.json"))

    assert loaded == manifest
    family = get_family(loaded.family)
    expected = {point.run_suffix: point for point in family.build_points(campaign)}
    for entry in [*loaded.seed_runs, *loaded.cooldown_points]:
        assert (
            family.point_from_manifest_entry(entry, loaded) == expected[entry.seed_id]
        )
