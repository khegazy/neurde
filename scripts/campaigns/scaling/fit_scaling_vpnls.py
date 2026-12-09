#!/usr/bin/env python3
# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Fit a VPNLS scaling law to the exported isoflop CSV.

The script reads the CSV of ``export_scaling_csv.py`` and fits the surface
``L(N,D) = E + A/N^alpha + B/D^beta`` with
``neurde.campaigns.scaling.analysis.vpnls_fit``. Here ``N`` is the parameter count and
``D`` the global training step at the isoflop endpoint. It writes the fit to
``--output``, which defaults to ``vpnls_fit.json`` beside the CSV, and prints the
exponents. The ``scaling`` extra provides the fitting dependencies.

The script is a command-line entry in ``scripts/`` over the library of
``neurde.campaigns.scaling``. ``docs/campaigns/scaling.qmd`` gives its command.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from neurde.campaigns.scaling.analysis.vpnls_fit import fit_surface_from_rows


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--csv",
        type=Path,
        required=True,
        help="isoflop_points.csv from export_scaling_csv.py",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="JSON output (default: vpnls_fit.json beside CSV)",
    )
    parser.add_argument(
        "--method",
        choices=("grid", "scipy", "jax"),
        default="grid",
    )
    parser.add_argument("--resolution", type=float, default=0.01)
    return parser.parse_args(argv)


def _load_csv(path: Path) -> list[dict]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def main(argv: list[str] | None = None) -> int:
    """
    Fit the surface to the CSV and write the fit.

    Args:
        argv: The command-line arguments. None reads ``sys.argv``.

    Returns:
        The exit status: 0 when the fit is written, 2 when the CSV is missing.
    """
    args = _parse_args(argv)
    csv_path = args.csv.expanduser().resolve()
    if not csv_path.is_file():
        print(f"CSV not found: {csv_path}", file=sys.stderr)
        return 2

    rows = _load_csv(csv_path)
    fit = fit_surface_from_rows(
        rows,
        method=args.method,
        resolution=args.resolution,
    )
    out = args.output or csv_path.with_name("vpnls_fit.json")
    out.write_text(json.dumps(fit.to_dict(), indent=2) + "\n")
    print(
        f"VPNLS ({fit.method}, n={fit.n_points}): "
        f"alpha={fit.alpha:.4f} beta={fit.beta:.4f} "
        f"E={fit.E:.4f} A={fit.A:.4g} B={fit.B:.4g} RSS={fit.rss:.4e}"
    )
    print(f"Wrote {out.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
