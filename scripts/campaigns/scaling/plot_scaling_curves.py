#!/usr/bin/env python3
# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Plot the isoflop curves and the FLOP QC of a campaign from its CSV.

The script reads the CSV from ``--csv``, or from ``<run_root>/isoflop_points.csv`` when
it gets only ``--manifest``. With only a manifest it also picks up ``vpnls_fit.json``
and ``approach2_fit.json`` from the run root as overlays. It writes the figures to
``--output-dir``, which defaults to ``<run_root>/plots``, with the matplotlib or the
plotly backend.

The script is a command-line entry in ``scripts/`` over ``plot_scaling_curves`` of
``neurde.campaigns.scaling.analysis.plots``. ``docs/campaigns/scaling.qmd`` gives its
commands.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from neurde.campaigns.scaling.analysis.plots import (
    plot_scaling_curves,
)
from neurde.campaigns.scaling.analysis.plots.prepared import (
    prepare_scaling_plot_from_csv,
)
from neurde.campaigns.scaling.analysis.report import DEFAULT_FLOP_REL_ERR_BAND
from neurde.campaigns.scaling.manifest import CampaignManifest


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--csv",
        type=Path,
        default=None,
        help="isoflop_points.csv from export_scaling_csv.py",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="campaign_manifest.json (default CSV: <run_root>/isoflop_points.csv)",
    )
    parser.add_argument(
        "--vpnls-fit",
        type=Path,
        default=None,
        help="optional vpnls_fit.json for dashed surface overlay",
    )
    parser.add_argument(
        "--approach2-fit",
        type=Path,
        default=None,
        help="optional approach2_fit.json for parabolic overlay + vertices",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="directory for PNG outputs (default: <run_root>/plots)",
    )
    parser.add_argument(
        "--backend",
        choices=("matplotlib", "plotly"),
        default="matplotlib",
        help="plotting backend (default: matplotlib)",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="plotly only: also write .html beside each PNG",
    )
    parser.add_argument(
        "--loss-key",
        choices=("valid", "train"),
        default="valid",
        help="loss column to plot (default: valid)",
    )
    parser.add_argument(
        "--flop-rel-err-band",
        type=float,
        default=DEFAULT_FLOP_REL_ERR_BAND,
        help=f"QC band for FLOP rel error plot (default: {DEFAULT_FLOP_REL_ERR_BAND})",
    )
    parser.add_argument(
        "--prefix",
        default="",
        help="optional filename prefix for outputs",
    )
    parser.add_argument(
        "--isoflop-x-axis",
        choices=("parameters", "width"),
        default="parameters",
        help="x-axis for isoflop plot (default: parameters, log-log)",
    )
    parser.add_argument(
        "--no-annotate-width",
        action="store_true",
        help="omit w96/w128 labels on parameter-axis ticks",
    )
    parser.add_argument(
        "--no-vpnls",
        action="store_true",
        help="omit VPNLS dashed overlay on isoflop plot",
    )
    parser.add_argument(
        "--no-approach2",
        action="store_true",
        help="omit Approach 2 parabolic overlay on isoflop plot",
    )
    return parser.parse_args(argv)


def _resolve_csv_and_output(
    args: argparse.Namespace,
) -> tuple[Path, Path, Path | None, Path | None]:
    """Resolve the CSV, the output directory and the fit files from the arguments."""
    manifest_path = args.manifest.expanduser().resolve() if args.manifest else None
    vpnls_path = args.vpnls_fit.expanduser().resolve() if args.vpnls_fit else None
    approach2_path = (
        args.approach2_fit.expanduser().resolve() if args.approach2_fit else None
    )

    if args.csv is not None:
        csv_path = args.csv.expanduser().resolve()
        if args.output_dir is not None:
            out_dir = args.output_dir.expanduser().resolve()
        elif manifest_path is not None:
            manifest = CampaignManifest.load(manifest_path)
            out_dir = manifest.run_root(manifest_path) / "plots"
        else:
            out_dir = csv_path.parent / "plots"
        return csv_path, out_dir, vpnls_path, approach2_path

    if manifest_path is None:
        raise ValueError("pass --csv or --manifest")

    manifest = CampaignManifest.load(manifest_path)
    run_root = manifest.run_root(manifest_path)
    csv_path = run_root / "isoflop_points.csv"
    out_dir = (
        args.output_dir.expanduser().resolve()
        if args.output_dir is not None
        else run_root / "plots"
    )
    if vpnls_path is None:
        candidate = run_root / "vpnls_fit.json"
        if candidate.is_file():
            vpnls_path = candidate
    if approach2_path is None:
        candidate = run_root / "approach2_fit.json"
        if candidate.is_file():
            approach2_path = candidate
    return csv_path, out_dir, vpnls_path, approach2_path


def main(argv: list[str] | None = None) -> int:
    """
    Plot the figures and print the files written.

    Args:
        argv: The command-line arguments. None reads ``sys.argv``.

    Returns:
        The exit status: 0 when the figures are written, 2 when neither ``--csv`` nor
        ``--manifest`` is given or the CSV is missing.
    """
    args = _parse_args(argv)
    try:
        csv_path, out_dir, vpnls_path, approach2_path = _resolve_csv_and_output(args)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    if not csv_path.is_file():
        print(f"CSV not found: {csv_path}", file=sys.stderr)
        return 2

    prepared = prepare_scaling_plot_from_csv(
        csv_path,
        vpnls_fit_path=vpnls_path,
        approach2_fit_path=approach2_path,
        loss_key=args.loss_key,
        flop_rel_err_band=args.flop_rel_err_band,
    )

    # plotter = get_scaling_plotter(args.backend)
    extra_kwargs = {}
    if args.backend == "plotly":
        extra_kwargs["write_html"] = args.interactive

    outputs = plot_scaling_curves(
        prepared,
        out_dir,
        backend=args.backend,
        prefix=args.prefix,
        isoflop_x_axis=args.isoflop_x_axis,
        show_vpnls=not args.no_vpnls,
        show_approach2=not args.no_approach2,
        annotate_width=not args.no_annotate_width,
        **extra_kwargs,
    )

    n_curves = len(prepared.isoflop_curves)
    n_points = sum(len(c.points) for c in prepared.isoflop_curves)
    fit_note = f" VPNLS overlay from {vpnls_path.name}" if prepared.fit else ""
    a2_note = (
        f" Approach 2 overlay from {approach2_path.name}" if prepared.approach2 else ""
    )
    print(
        f"Plotted {n_points} ok points across {n_curves} isoflop budgets "
        f"({args.backend} backend).{fit_note}{a2_note}"
    )
    for name, path in outputs.items():
        print(f"  {name}: {path.resolve()}")
    if args.backend == "plotly" and args.interactive:
        print("  (companion .html files written)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
