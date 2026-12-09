# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""`neurde.campaigns.scaling.analysis.plots.matplotlib`: the backend writes its PNGs."""

from __future__ import annotations

import csv
from pathlib import Path

from neurde.campaigns.scaling.analysis.approach2_fit import fit_approach2_from_rows
from neurde.campaigns.scaling.analysis.plots.matplotlib import plot_scaling_curves
from neurde.campaigns.scaling.analysis.plots.prepared import (
    prepare_scaling_plot,
    prepare_scaling_plot_from_csv,
)
from neurde.campaigns.scaling.analysis.vpnls_fit import VpnlsFitResult
from tests.support.campaigns import sample_rows


def test_matplotlib_plot_scaling_curves_writes_pngs(tmp_path: Path):
    csv_path = tmp_path / "isoflop_points.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=list(sample_rows("power_law")[0].keys())
        )
        writer.writeheader()
        writer.writerows(sample_rows("power_law"))

    prepared = prepare_scaling_plot_from_csv(csv_path)
    out_dir = tmp_path / "plots"
    outputs = plot_scaling_curves(prepared, out_dir)
    assert len(outputs) == 3
    for path in outputs.values():
        assert path.is_file()
        assert path.suffix == ".png"
        assert path.stat().st_size > 0


def test_qc_plot_highlights_out_of_band(tmp_path: Path):
    rows = sample_rows("power_law")
    rows[0]["flop_rel_error"] = "0.20"
    prepared = prepare_scaling_plot(rows, flop_rel_err_band=0.05)
    out_dir = tmp_path / "plots"
    qc_path = plot_scaling_curves(prepared, out_dir)["flop_rel_error_qc"]
    assert qc_path.is_file()


def test_matplotlib_isoflop_with_overlays(tmp_path: Path):
    rows = sample_rows("power_law")
    approach2 = fit_approach2_from_rows(rows)
    fit = VpnlsFitResult(
        alpha=0.5,
        beta=0.5,
        E=1e-6,
        A=1.0,
        B=1.0,
        rss=0.0,
        method="grid",
        n_points=3,
        n_parameters_scale=1e6,
        n_steps_scale=1.0,
    )
    prepared = prepare_scaling_plot(rows, fit=fit, approach2=approach2)
    out_dir = tmp_path / "plots"
    path = plot_scaling_curves(
        prepared,
        out_dir,
        isoflop_x_axis="parameters",
        show_vpnls=True,
        show_approach2=True,
    )["isoflop_loss_vs_params"]
    assert path.stat().st_size > 0
