#!/usr/bin/env python3
# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Compute the marginal statistics of a rollout to calibrate a synthetic sampling profile.

The script reads a grouped neurde rollout (``.h5`` or ``.bp``) and summarizes each
requested field with ``neurde.io.rollout.compute_rollout_marginal_stats``. It prints the
statistics and, with ``--output``, also writes them as YAML or JSON.

It is a script and not part of the package because a person runs it by hand. The command
is in ``docs/tutorials/random-pretraining.qmd``. ``neurde.apps.check`` writes the panel
of a synthetic run in the layout that this script reads.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml
from neurde.io.rollout import compute_rollout_marginal_stats


def _build_parser() -> argparse.ArgumentParser:
    """Build the argument parser of the script."""
    parser = argparse.ArgumentParser(
        description="Compute macroscopic marginals from a neurde rollout (.h5 or .bp)."
    )
    parser.add_argument(
        "rollout_path",
        type=Path,
        help="Path to simulation rollout file (.h5 or .bp).",
    )
    parser.add_argument(
        "--fields",
        nargs="+",
        default=["density", "velocity", "temperature"],
        help="Observables to summarize.",
    )
    parser.add_argument(
        "--max-time-steps",
        type=int,
        default=None,
        help="Optional cap on time axis when summarizing fields.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path to write YAML/JSON output.",
    )
    parser.add_argument(
        "--format",
        choices=("yaml", "json"),
        default="yaml",
        help="Output format when --output is set.",
    )
    return parser


def main() -> None:
    """Parse the command line, summarize the rollout and print the statistics."""
    args = _build_parser().parse_args()
    stats = compute_rollout_marginal_stats(
        args.rollout_path,
        fields=tuple(args.fields),
        max_time_steps=args.max_time_steps,
    )
    rendered = (
        yaml.safe_dump(stats, sort_keys=False)
        if args.format == "yaml"
        else json.dumps(stats, indent=2)
    )
    if args.output is not None:
        args.output.write_text(rendered)
    print(rendered)


if __name__ == "__main__":
    main()
