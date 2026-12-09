#!/usr/bin/env python3
# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Summarize the analysis artifacts of a scaling campaign: QC, Approach 2 and VPNLS.

The script looks in the run root of the manifest for ``approach2_fit.json``,
``vpnls_fit.json`` and ``campaign_report.json``. It records which artifacts exist, the
optimum and QC result of each Approach 2 budget, the VPNLS exponents and the verify
summary. It writes the result to ``--output``, which defaults to
``<run_root>/scaling_analysis_summary.json``. A missing artifact is recorded as absent.

The script is a command-line entry in ``scripts/`` that reads the JSON files of the
other scripts of this directory and imports only the manifest.
``docs/campaigns/scaling.qmd`` gives its command.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from neurde.campaigns.scaling.manifest import CampaignManifest


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        required=True,
        help="campaign_manifest.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="JSON summary (default: <run_root>/scaling_analysis_summary.json)",
    )
    return parser.parse_args(argv)


def _load_json(path: Path) -> dict | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text())


def main(argv: list[str] | None = None) -> int:
    """
    Collect the artifacts of the campaign into one summary.

    Args:
        argv: The command-line arguments. None reads ``sys.argv``.

    Returns:
        The exit status: 0 when the summary is written, 2 when the manifest is missing.
    """
    args = _parse_args(argv)
    manifest_path = args.manifest.expanduser().resolve()
    if not manifest_path.is_file():
        print(f"Manifest not found: {manifest_path}", file=sys.stderr)
        return 2

    manifest = CampaignManifest.load(manifest_path)
    run_root = manifest.run_root(manifest_path)

    approach2 = _load_json(run_root / "approach2_fit.json")
    vpnls = _load_json(run_root / "vpnls_fit.json")
    report = _load_json(run_root / "campaign_report.json")

    summary: dict = {
        "campaign": manifest.campaign,
        "run_root": str(run_root),
        "artifacts": {
            "isoflop_points_csv": (run_root / "isoflop_points.csv").is_file(),
            "approach2_fit_json": approach2 is not None,
            "vpnls_fit_json": vpnls is not None,
            "campaign_report_json": report is not None,
        },
    }

    if approach2:
        curves = approach2.get("curves", [])
        summary["approach2"] = {
            "n_budgets": len(curves),
            "n_qc_pass": sum(1 for c in curves if c.get("qc", {}).get("qc_pass")),
            "optima": [
                {
                    "budget_label": c["budget_label"],
                    "vertex_n_parameters": c.get("vertex_n_parameters"),
                    "vertex_width": c.get("vertex_width"),
                    "vertex_loss": c.get("vertex_loss"),
                    "qc_pass": c.get("qc", {}).get("qc_pass"),
                    "qc_flags": c.get("qc", {}).get("qc_flags", []),
                }
                for c in curves
            ],
        }

    if vpnls:
        summary["vpnls"] = {
            "alpha": vpnls.get("alpha"),
            "beta": vpnls.get("beta"),
            "E": vpnls.get("E"),
            "rss": vpnls.get("rss"),
            "n_points": vpnls.get("n_points"),
        }

    if report:
        summary["verify"] = report.get("summary", {})

    out = args.output or (run_root / "scaling_analysis_summary.json")
    out.write_text(json.dumps(summary, indent=2) + "\n")

    print(f"Campaign: {summary.get('campaign')}")
    if approach2:
        a2 = summary["approach2"]
        print(f"Approach 2: {a2['n_qc_pass']}/{a2['n_budgets']} budgets passed QC")
    if vpnls:
        print(
            f"VPNLS: alpha={vpnls.get('alpha')} beta={vpnls.get('beta')} "
            f"RSS={vpnls.get('rss')}"
        )
    print(f"Wrote {out.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
