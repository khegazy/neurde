#!/usr/bin/env python3
# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Plan a scaling campaign and write its manifest JSON.

The script loads the campaign YAML, which defaults to
``campaigns/scaling/cylinder_learned_closure_g.yaml``. It turns the FLOP budgets into steps and
milestones with ``build_manifest``. It writes the manifest to ``--output``, which
defaults to ``<run_root>/campaign_manifest.json``, and prints a summary. It runs
offline.

The script is a command-line entry in ``scripts/`` over the library of
``neurde.campaigns.scaling``. ``docs/campaigns/scaling.qmd`` and the campaign YAMLs give
its command. Its manifest is the input of every other script of this directory.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from neurde.campaigns.scaling.campaign_schema import load_campaign_spec
from neurde.campaigns.scaling.manifest import build_manifest, print_manifest_summary

_REPO_ROOT = Path(__file__).resolve().parents[3]


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--campaign",
        type=Path,
        default=_REPO_ROOT / "campaigns/scaling/cylinder_learned_closure_g.yaml",
        help="Campaign YAML (default: campaigns/scaling/cylinder_learned_closure_g.yaml)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Manifest JSON path (default: <run_root>/campaign_manifest.json)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """
    Plan the campaign and write the manifest.

    Args:
        argv: The command-line arguments. None reads ``sys.argv``.

    Returns:
        The exit status: 0 when the manifest is written, 2 when the campaign file is
        missing.
    """
    args = _parse_args(argv)
    campaign_path = args.campaign.expanduser().resolve()
    if not campaign_path.is_file():
        print(f"Campaign file not found: {campaign_path}", file=sys.stderr)
        return 2

    campaign = load_campaign_spec(campaign_path)
    manifest = build_manifest(campaign)
    out = args.output
    if out is None:
        out = Path(campaign.run_root) / "campaign_manifest.json"
    written = manifest.write_json(out)
    print_manifest_summary(manifest)
    print()
    print(f"Wrote manifest: {written.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
