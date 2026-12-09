#!/usr/bin/env python3
# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Fit the Approach 2 parabolic isoflop curves for each compute budget.

The script reads the CSV of ``export_scaling_csv.py`` and fits a parabola of the loss in
``log10(N)`` to each budget. ``N`` is the parameter count. ``--x-axis log10_width`` fits
the loss in ``log10`` of the width instead. It writes the vertex of each
parabola and its QC flags to ``--output``, which defaults to ``approach2_fit.json``
beside the CSV. It prints one line for each budget.

The script is a command-line entry in ``scripts/`` over ``fit_approach2_from_rows`` of
``neurde.campaigns.scaling.analysis.approach2_fit``. ``docs/campaigns/scaling.qmd`` gives
its command.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import get_args

from neurde.campaigns.scaling.analysis.approach2_fit import (
    XAxis,
    fit_approach2_from_rows,
)
from neurde.campaigns.scaling.analysis.qc import DEFAULT_MIN_R_SQUARED
from neurde.campaigns.scaling.analysis.report import DEFAULT_FLOP_REL_ERR_BAND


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
        help="JSON output (default: approach2_fit.json beside CSV)",
    )
    parser.add_argument(
        "--loss-key",
        choices=("valid", "train"),
        default="valid",
    )
    parser.add_argument(
        "--x-axis",
        choices=get_args(XAxis),
        default="log10_n_parameters",
        help="quantity whose logarithm is the abscissa of the parabola",
    )
    parser.add_argument(
        "--min-r-squared",
        type=float,
        default=DEFAULT_MIN_R_SQUARED,
    )
    parser.add_argument(
        "--flop-rel-err-band",
        type=float,
        default=DEFAULT_FLOP_REL_ERR_BAND,
    )
    return parser.parse_args(argv)


def _load_csv(path: Path) -> list[dict]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def main(argv: list[str] | None = None) -> int:
    """
    Fit the budgets of the CSV and write the fit.

    Args:
        argv: The command-line arguments. None reads ``sys.argv``.

    Returns:
        The exit status: 0 when every budget passes QC, 1 when one fails, 2 when the CSV
        is missing.
    """
    args = _parse_args(argv)
    csv_path = args.csv.expanduser().resolve()
    if not csv_path.is_file():
        print(f"CSV not found: {csv_path}", file=sys.stderr)
        return 2

    rows = _load_csv(csv_path)
    fit = fit_approach2_from_rows(
        rows,
        loss_key=args.loss_key,
        x_axis=args.x_axis,
        flop_rel_err_band=args.flop_rel_err_band,
        min_r_squared=args.min_r_squared,
    )
    out = args.output or csv_path.with_name("approach2_fit.json")
    out.write_text(json.dumps(fit.to_dict(), indent=2) + "\n")

    n_pass = sum(1 for curve in fit.curves if curve.qc.qc_pass)
    print(
        f"Approach 2: {len(fit.curves)} isoflop budgets, "
        f"{n_pass}/{len(fit.curves)} passed QC"
    )
    for curve in fit.curves:
        flags = ",".join(curve.qc.qc_flags) if curve.qc.qc_flags else "ok"
        width_note = (
            f"w≈{curve.vertex_width:.0f}" if curve.vertex_width is not None else "w=?"
        )
        print(
            f"  {curve.budget_label}: R²={curve.r_squared:.3f} "
            f"N*={curve.vertex_n_parameters:.3g} ({width_note}) "
            f"L*={curve.vertex_loss:.3e} [{flags}]"
        )
    print(f"Wrote {out.resolve()}")
    return 0 if n_pass == len(fit.curves) else 1


if __name__ == "__main__":
    raise SystemExit(main())
