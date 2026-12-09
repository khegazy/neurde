#!/usr/bin/env python3
# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Export the isoflop cooldown metrics of a scaling campaign from W&B to CSV.

The script reads the manifest and queries W&B for the runs of its group. It writes one
row for each cooldown point to ``--output``, which defaults to
``<run_root>/isoflop_points.csv``. With ``--fit-vpnls`` it also fits the VPNLS surface
to the rows and writes ``vpnls_fit.json`` beside the CSV.

The script is a command-line entry in ``scripts/`` over ``export_cooldown_rows`` of
``neurde.campaigns.scaling.analysis.wandb_export``. ``docs/campaigns/scaling.qmd`` gives
its command. Its CSV is the input of the fit and plot scripts.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from neurde.campaigns.scaling.analysis.vpnls_fit import fit_surface_from_rows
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
        help="CSV path (default: <run_root>/isoflop_points.csv)",
    )
    parser.add_argument("--wandb-entity", default=None, help="default: WANDB_ENTITY")
    parser.add_argument(
        "--wandb-project",
        default=None,
        help="default: WANDB_PROJECT or neurde",
    )
    parser.add_argument(
        "--group",
        default=None,
        help="W&B group filter (default: manifest launcher.tracker_group)",
    )
    parser.add_argument(
        "--scaling-tag",
        default=None,
        help="optional W&B tag filter (omit for pre-tag campaign runs)",
    )
    parser.add_argument(
        "--fit-vpnls",
        action="store_true",
        help="fit VPNLS surface after export (requires scaling extra)",
    )
    parser.add_argument(
        "--vpnls-method",
        choices=("grid", "scipy", "jax"),
        default="grid",
    )
    parser.add_argument(
        "--vpnls-output",
        type=Path,
        default=None,
        help="JSON path for VPNLS fit (default: beside CSV as vpnls_fit.json)",
    )
    return parser.parse_args(argv)


def _write_csv(path: Path, rows: list[dict]) -> None:
    """Write the rows to a CSV file, with the keys of the first row as the columns."""
    if not rows:
        raise ValueError("no rows to write")
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main(argv: list[str] | None = None) -> int:
    """
    Export the cooldown rows and optionally fit the VPNLS surface.

    Args:
        argv: The command-line arguments. None reads ``sys.argv``.

    Returns:
        The exit status. It is 0 when every row has status ``ok``. It is 1 when a row
        does not or when the VPNLS fit is skipped. It is 2 when the manifest is missing
        or no W&B entity is set.
    """
    args = _parse_args(argv)
    manifest_path = args.manifest.expanduser().resolve()
    if not manifest_path.is_file():
        print(f"Manifest not found: {manifest_path}", file=sys.stderr)
        return 2

    manifest = CampaignManifest.load(manifest_path)
    entity = args.wandb_entity or default_wandb_entity()
    project = args.wandb_project or default_wandb_project()
    if not entity:
        print(
            "Set --wandb-entity or WANDB_ENTITY for W&B export.",
            file=sys.stderr,
        )
        return 2

    rows, wandb_meta = export_cooldown_rows(
        manifest,
        entity=entity,
        project=project,
        group=args.group,
        scaling_tag=args.scaling_tag,
    )
    dict_rows = [row.to_dict() for row in rows]
    print(
        f"W&B: {wandb_meta.runs_fetched} runs in group={wandb_meta.group!r} "
        f"(project={wandb_meta.project})"
    )

    out = args.output
    if out is None:
        out = manifest.run_root(manifest_path) / "isoflop_points.csv"
    out = out.expanduser().resolve()
    _write_csv(out, dict_rows)

    ok = sum(1 for r in dict_rows if r.get("status") == "ok")
    print(f"Wrote {len(dict_rows)} cooldown rows ({ok} ok) to {out}")

    if args.fit_vpnls:
        try:
            fit = fit_surface_from_rows(dict_rows, method=args.vpnls_method)
        except ValueError as exc:
            print(f"VPNLS fit skipped: {exc}", file=sys.stderr)
            return 1
        fit_path = args.vpnls_output or out.with_name("vpnls_fit.json")
        fit_path.write_text(json.dumps(fit.to_dict(), indent=2) + "\n")
        print(
            f"VPNLS ({fit.method}): alpha={fit.alpha:.4f} beta={fit.beta:.4f} "
            f"E={fit.E:.4f} RSS={fit.rss:.4e} -> {fit_path}"
        )

    return 0 if ok == len(dict_rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
