# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""`neurde.campaigns.scaling.analysis.report`: inspecting a seed run against its plan and
summarising a campaign."""

from __future__ import annotations

from pathlib import Path

from neurde.campaigns.scaling.analysis.report import (
    build_campaign_report,
    inspect_seed_run,
)
from neurde.campaigns.scaling.analysis.wandb_export import CooldownExportRow
from tests.support.campaigns import (
    campaign_manifest,
    hydra_run_dir,
    seed_entry,
    touch_checkpoint,
)


def test_inspect_seed_run_complete_with_milestones(tmp_path: Path) -> None:
    root = tmp_path / "w128" / "seed"
    hydra = hydra_run_dir(root)
    touch_checkpoint(hydra / "checkpoints" / "train", 500, kind="milestone")
    touch_checkpoint(hydra / "checkpoints" / "train", 500)
    entry = seed_entry(
        seed_id="w128",
        width=128,
        max_steps=500,
        milestone_steps=[500],
        paths_run_dir=str(root),
    )
    status = inspect_seed_run(entry)
    assert status.status == "ok"
    assert status.milestones_present == [500]


def test_build_campaign_report_summary(tmp_path: Path) -> None:
    manifest = campaign_manifest(
        seed_runs=[
            seed_entry(milestone_steps=[100], paths_run_dir=str(tmp_path / "missing"))
        ]
    )
    cool = CooldownExportRow(
        cooldown_id="w128_b1e15",
        seed_id="w128",
        width=128,
        budget_label="b1e15",
        flop_budget=1e15,
        cooldown_from_step=50,
        cooldown_to_step=200,
        n_parameters_planned=1000,
        flops_per_step_planned=1,
        flops_projected_total=1,
        paths_run_dir="out",
        status="ok",
        global_step=200,
        valid_loss=0.2,
        cumulative_flops=1.01e15,
        flop_rel_error=0.01,
    )
    report = build_campaign_report(
        manifest,
        manifest_path=tmp_path / "campaign_manifest.json",
        cooldown_rows=[cool],
    )
    assert report.summary["cooldown_ok"] == 1
    assert report.summary["cooldown_flop_out_of_band"] == 0
    written = report.write_json(tmp_path / "campaign_report.json")
    assert written.is_file()
