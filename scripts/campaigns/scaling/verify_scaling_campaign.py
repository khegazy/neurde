#!/usr/bin/env python3
# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Verify the seeds, milestones and cooldown endpoints of a scaling campaign.

The seed check reads the local filesystem for the checkpoints and the milestones. The
cooldown check reads the endpoint metrics from W&B and compares the FLOPs of each run
with its budget. ``--skip-wandb`` runs the seed check only. The script writes the report
to ``--output``, which defaults to ``<run_root>/campaign_report.json``, and prints it.

The script is a command-line entry in ``scripts/`` over the report builder of
``neurde.campaigns.scaling.analysis.report``. ``docs/campaigns/scaling.qmd`` gives its
command.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from neurde.campaigns.scaling.analysis.report import (
    DEFAULT_FLOP_REL_ERR_BAND,
    build_campaign_report,
    print_campaign_report,
)
from neurde.campaigns.scaling.analysis.wandb_export import (
    default_wandb_entity,
    default_wandb_project,
    export_cooldown_rows,
)
from neurde.campaigns.scaling.manifest import CampaignManifest


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        required=True,
        help="campaign_manifest.json from plan_campaign.py",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="JSON report (default: <run_root>/campaign_report.json)",
    )
    parser.add_argument(
        "--flop-rel-err-band",
        type=float,
        default=DEFAULT_FLOP_REL_ERR_BAND,
        help=f"acceptable |F_actual/F_budget - 1| (default: {DEFAULT_FLOP_REL_ERR_BAND})",
    )
    parser.add_argument(
        "--skip-wandb",
        action="store_true",
        help="filesystem seed/milestone checks only (no cooldown metrics)",
    )
    parser.add_argument("--wandb-entity", default=None)
    parser.add_argument("--wandb-project", default=None)
    parser.add_argument("--group", default=None)
    parser.add_argument(
        "--scaling-tag",
        default=None,
        help="optional W&B tag filter (omit for pre-tag campaign runs)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """
    Build and print the campaign report.

    Args:
        argv: The command-line arguments. None reads ``sys.argv``.

    Returns:
        The exit status. It is 0 when every seed is ok and, unless ``--skip-wandb`` is
        set, every cooldown is ok and none is out of the FLOP band. It is 1 otherwise.
        It is 2 when the manifest is missing or no W&B entity is set.
    """
    args = _parse_args(argv)
    manifest_path = args.manifest.expanduser().resolve()
    if not manifest_path.is_file():
        print(f"Manifest not found: {manifest_path}", file=sys.stderr)
        return 2

    manifest = CampaignManifest.load(manifest_path)
    cooldown_rows = None

    if not args.skip_wandb:
        entity = args.wandb_entity or default_wandb_entity()
        project = args.wandb_project or default_wandb_project()
        if not entity:
            print(
                "Set --wandb-entity or WANDB_ENTITY, or pass --skip-wandb.",
                file=sys.stderr,
            )
            return 2
        cooldown_rows, wandb_meta = export_cooldown_rows(
            manifest,
            entity=entity,
            project=project,
            group=args.group,
            scaling_tag=args.scaling_tag,
        )
        print(
            f"W&B query: {wandb_meta.entity}/{wandb_meta.project} "
            f"group={wandb_meta.group!r} "
            f"tag={wandb_meta.scaling_tag!r} -> {wandb_meta.runs_fetched} runs"
        )
        if wandb_meta.run_names_sample:
            print(f"  sample run names: {', '.join(wandb_meta.run_names_sample)}")

    report = build_campaign_report(
        manifest,
        manifest_path=manifest_path,
        cooldown_rows=cooldown_rows,
        flop_rel_err_band=args.flop_rel_err_band,
    )
    print_campaign_report(report)

    out = args.output
    if out is None:
        out = manifest.run_root(manifest_path) / "campaign_report.json"
    written = report.write_json(out)
    print(f"\nWrote report: {written.resolve()}")

    seeds_ok = report.summary.get("seed_ok", 0) == report.summary.get("seed_total", 0)
    if args.skip_wandb:
        return 0 if seeds_ok else 1

    cools_ok = report.summary.get("cooldown_ok", 0) == report.summary.get(
        "cooldown_total", 0
    )
    flop_oob = int(report.summary.get("cooldown_flop_out_of_band", 0))
    if not seeds_ok or not cools_ok or flop_oob > 0:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
