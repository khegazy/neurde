# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Check a scaling campaign: seed checkpoints, milestones and FLOP budgets.

``inspect_seed_run`` reads the checkpoints of a seed run. ``build_campaign_report``
joins the seed status with the export rows of the cooldowns into a ``CampaignReport``,
and ``print_campaign_report`` prints it.

This is a separate file because the verify script imports it, and ``qc.py`` and the plot
code import ``DEFAULT_FLOP_REL_ERR_BAND`` from it. It joins the manifest, the
checkpoints and the W&B rows, which no module below it does.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from neurde.campaigns.scaling.analysis.wandb_export import CooldownExportRow
from neurde.campaigns.scaling.campaign_continue import (
    find_best_hydra_run,
    milestone_checkpoint_path,
)
from neurde.utils.fs import PathLike, as_path, ensure_dir

if TYPE_CHECKING:
    from neurde.campaigns.scaling.manifest import CampaignManifest, SeedRunEntry

# Initial bands until a real campaign calibrates tighter tolerances.
DEFAULT_FLOP_REL_ERR_BAND = 0.05


@dataclass
class SeedRunStatus:
    """
    The state of one seed run on disk.

    Args:
        seed_id: The name of the seed run.
        width: The primary analysis width of the point.
        max_steps_planned: The last global step that the manifest plans.
        global_step: The latest global step among the checkpoints. ``None`` when there
            is no checkpoint.
        paths_run_dir: The run directory of the seed.
        hydra_run_dir: The Hydra run directory with the latest checkpoint. ``None`` when
            there is none.
        milestone_steps_planned: The global steps at which the seed saves a milestone.
        milestones_present: The planned milestones whose checkpoint exists.
        status: ``not_started`` (no checkpoint), ``incomplete`` (below the planned last
            step), ``milestones_missing`` or ``ok``.
        status_detail: A line that explains the status.
    """

    seed_id: str
    width: int
    max_steps_planned: int
    global_step: int | None
    paths_run_dir: str
    hydra_run_dir: str | None = None
    milestone_steps_planned: list[int] = field(default_factory=list)
    milestones_present: list[int] = field(default_factory=list)
    status: str = "not_started"
    status_detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        """
        Convert the status to a plain dictionary.

        Returns:
            The dictionary.
        """
        return asdict(self)


@dataclass
class CampaignReport:
    """
    The state of a campaign: its seed runs and its cooldowns.

    Args:
        campaign: The name of the campaign.
        manifest_path: The manifest file that the report reads.
        flop_rel_err_band: The largest accepted ``|F_actual / F_budget - 1|`` of a
            cooldown.
        seed_runs: The state of each seed run.
        cooldown_points: The export row of each cooldown, as a dictionary.
        summary: The counts of the report: seeds and cooldowns in total and ``ok``, the
            cooldowns out of the FLOP band, the band, and ``ready_for_vpnls``.
    """

    campaign: str
    manifest_path: str
    flop_rel_err_band: float = DEFAULT_FLOP_REL_ERR_BAND
    seed_runs: list[SeedRunStatus] = field(default_factory=list)
    cooldown_points: list[dict[str, Any]] = field(default_factory=list)
    summary: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """
        Convert the report to a plain dictionary.

        Returns:
            The dictionary.
        """
        return asdict(self)

    def write_json(self, path: PathLike) -> Path:
        """
        Write the report as JSON and create the directory above it.

        Args:
            path: The file to write.

        Returns:
            The path written.
        """
        out = as_path(path)
        ensure_dir(out.parent)
        out.write_text(json.dumps(self.to_dict(), indent=2) + "\n")
        return out


def inspect_seed_run(entry: SeedRunEntry) -> SeedRunStatus:
    """
    Read the checkpoints of a seed run and rate its state.

    Args:
        entry: The seed run entry of the manifest.

    Returns:
        The state. The status is ``not_started`` without a checkpoint, ``incomplete``
        below the planned last step, ``milestones_missing`` when a planned milestone is
        absent, and ``ok`` otherwise.
    """
    seed_id = entry.seed_id
    target = entry.max_steps
    milestones = list(entry.milestone_steps)
    run_root = as_path(entry.paths_run_dir)
    hydra_dir, step = find_best_hydra_run(run_root)

    status = SeedRunStatus(
        seed_id=seed_id,
        width=entry.width,
        max_steps_planned=target,
        global_step=step,
        paths_run_dir=str(run_root),
        hydra_run_dir=str(hydra_dir) if hydra_dir else None,
        milestone_steps_planned=milestones,
    )

    if hydra_dir is None or step is None:
        status.status = "not_started"
        status.status_detail = "no checkpoints under paths_run_dir"
        return status

    present: list[int] = []
    missing: list[int] = []
    for ms in milestones:
        if milestone_checkpoint_path(hydra_dir, ms) is not None:
            present.append(ms)
        else:
            missing.append(ms)
    status.milestones_present = present

    if step < target:
        status.status = "incomplete"
        status.status_detail = f"step {step} < max_steps {target}"
    elif missing:
        status.status = "milestones_missing"
        status.status_detail = f"missing milestones: {missing}"
    else:
        status.status = "ok"
    return status


def build_campaign_report(
    manifest: CampaignManifest,
    *,
    manifest_path: str | Path,
    cooldown_rows: list[CooldownExportRow] | None = None,
    flop_rel_err_band: float = DEFAULT_FLOP_REL_ERR_BAND,
) -> CampaignReport:
    """
    Build the report of a campaign.

    A report is ready for the VPNLS fit when at least two cooldowns exist and all of
    them are ``ok``.

    Args:
        manifest: The campaign manifest.
        manifest_path: The manifest file, recorded in the report.
        cooldown_rows: The export rows of the cooldowns. ``None`` leaves the cooldowns
            out.
        flop_rel_err_band: The largest accepted ``|F_actual / F_budget - 1|`` of a
            cooldown.

    Returns:
        The report.
    """
    report = CampaignReport(
        campaign=manifest.campaign,
        manifest_path=str(manifest_path),
        flop_rel_err_band=flop_rel_err_band,
    )

    report.seed_runs = [inspect_seed_run(entry) for entry in manifest.seed_runs]

    if cooldown_rows is not None:
        report.cooldown_points = [row.to_dict() for row in cooldown_rows]

    seed_ok = sum(1 for s in report.seed_runs if s.status == "ok")
    cool_ok = sum(1 for c in report.cooldown_points if c.get("status") == "ok")
    cool_flop_warn = 0
    for c in report.cooldown_points:
        rel = c.get("flop_rel_error")
        if rel is None:
            continue
        if abs(float(rel)) > flop_rel_err_band:
            cool_flop_warn += 1

    report.summary = {
        "seed_total": len(report.seed_runs),
        "seed_ok": seed_ok,
        "cooldown_total": len(report.cooldown_points),
        "cooldown_ok": cool_ok,
        "cooldown_flop_out_of_band": cool_flop_warn,
        "flop_rel_err_band": flop_rel_err_band,
        "ready_for_vpnls": cool_ok >= 2 and cool_ok == len(report.cooldown_points),
    }
    return report


def print_campaign_report(report: CampaignReport) -> None:
    """
    Print the report as a summary and tables of seed runs and cooldowns.

    Args:
        report: The report to print.
    """
    print(f"Campaign: {report.campaign}")
    print(
        f"  seeds: {report.summary.get('seed_ok', 0)}/"
        f"{report.summary.get('seed_total', 0)} ok"
    )
    if report.cooldown_points:
        print(
            f"  cooldowns: {report.summary.get('cooldown_ok', 0)}/"
            f"{report.summary.get('cooldown_total', 0)} ok "
            f"(FLOP band ±{100 * report.flop_rel_err_band:.0f}%: "
            f"{report.summary.get('cooldown_flop_out_of_band', 0)} out of band)"
        )
    print()
    print(
        f"{'seed':>8} {'width':>6} {'step':>10} {'target':>10} "
        f"{'milestones':>12} {'status':>18}"
    )
    for seed in report.seed_runs:
        ms = f"{len(seed.milestones_present)}/{len(seed.milestone_steps_planned)}"
        step = seed.global_step if seed.global_step is not None else "-"
        print(
            f"{seed.seed_id:>8} {seed.width:>6} {step!s:>10} "
            f"{seed.max_steps_planned:>10} {ms:>12} {seed.status:>18}"
        )

    if report.cooldown_points:
        print()
        print(
            f"{'cooldown':>16} {'budget':>10} {'step':>8} {'F_actual':>12} "
            f"{'F_rel':>8} {'valid_loss':>12} {'status':>16}"
        )
        for cool in report.cooldown_points:
            step = cool.get("global_step", "-")
            flops = cool.get("cumulative_flops")
            flops_s = f"{flops:.3e}" if flops is not None else "-"
            rel = cool.get("flop_rel_error")
            rel_s = f"{100 * rel:+.1f}%" if rel is not None else "-"
            loss = cool.get("valid_loss")
            loss_s = f"{loss:.4e}" if loss is not None else "-"
            print(
                f"{cool['cooldown_id']:>16} {cool['budget_label']:>10} "
                f"{step!s:>8} {flops_s:>12} {rel_s:>8} {loss_s:>12} "
                f"{cool.get('status', ''):>16}"
            )
