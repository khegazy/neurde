# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Draw the scaling campaign figures with Plotly and write them as PNG files.

The figures are the isoflop loss against the parameter count and the loss against the
cumulative FLOPs for each width. A third figure shows the FLOP error of each cooldown. A
caller can ask for an HTML file too. The PNG export needs Kaleido, and a failed export
raises a ``RuntimeError``.

This is a separate file from ``matplotlib.py`` because ``plots/__init__.py`` imports it
only for the Plotly backend. Plotly and Kaleido stay optional.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Literal

import numpy as np
import plotly.graph_objects as go

from neurde.campaigns.scaling.analysis.plots.isoflop_figure import (
    APPROACH2_FAIL_COLOR,
    IsoflopPlotConfig,
    approach2_parabola_y,
    approach2_vertex_x,
    budget_legend_label,
    dense_isoflop_x_values,
    isoflop_subtitle,
    isoflop_title,
    isoflop_x_label,
    isoflop_x_values,
    parameter_width_tick_labels,
    vpnls_overlay_y,
)
from neurde.campaigns.scaling.analysis.plots.prepared import ScalingPlotPrepared
from neurde.utils.fs import PathLike, ensure_dir
from neurde.viz.kaleido import ensure_kaleido


def _write_png(fig: go.Figure, out_path: Path, *, scale: int = 2) -> None:
    """Write a figure as a PNG through Kaleido, or raise a RuntimeError."""
    try:
        ensure_kaleido()
        fig.write_image(str(out_path), scale=scale)
    except Exception as exc:
        raise RuntimeError(
            "Plotly could not write a static PNG (Kaleido export). "
            "Use --backend matplotlib, or install/configure Kaleido."
        ) from exc


def _save_figure(
    fig: go.Figure,
    save_dir: PathLike,
    filename: str,
    *,
    write_html: bool = False,
) -> Path:
    """Write a figure as PNG, and as HTML on request, and return the PNG path."""
    out_dir = ensure_dir(save_dir)
    stem = filename.removesuffix(".png")
    png_path = out_dir / f"{stem}.png"
    _write_png(fig, png_path)
    if write_html:
        fig.write_html(str(out_dir / f"{stem}.html"), include_plotlyjs="cdn")
    return png_path


def _palette(name: str, n: int) -> list[str]:
    """Sample ``n`` colours from the Viridis or Plasma scale."""
    if name == "viridis":
        samples = np.linspace(0.15, 0.85, max(n, 1))
    else:
        samples = np.linspace(0.10, 0.90, max(n, 1))
    import plotly.express as px

    cmap = px.colors.sample_colorscale(
        "Viridis" if name == "viridis" else "Plasma",
        [float(x) for x in samples],
    )
    return cmap


def _isoflop_style_annotation(
    *,
    has_vpnls: bool,
    has_a2_pass: bool,
    has_a2_fail: bool,
) -> str:
    """Build the legend text that explains the line styles."""
    lines = ["— data"]
    if has_vpnls:
        lines.append("╌ VPNLS")
    if has_a2_pass or has_a2_fail:
        lines.append("··· Approach 2")
    if has_a2_pass:
        lines.append("★ vertex (QC pass)")
    if has_a2_fail:
        lines.append("··· gray = QC fail")
    return "<br>".join(lines)


def plot_isoflop_loss_vs_params(
    prepared: ScalingPlotPrepared,
    save_dir: str | Path,
    filename: str = "isoflop_loss_vs_params",
    *,
    write_html: bool = False,
    isoflop_config: IsoflopPlotConfig | None = None,
) -> Path:
    """
    Draw the isoflop curves, with the VPNLS and Approach 2 overlays when they are set.

    Args:
        prepared: The prepared figure data.
        save_dir: The directory for the figure. The function creates it.
        filename: The file name. The function adds ``.png``.
        write_html: If true, also write an HTML file with the same stem.
        isoflop_config: The options of the figure. ``None`` uses the defaults.

    Returns:
        The path of the PNG file.
    """
    config = isoflop_config or IsoflopPlotConfig()
    fig = go.Figure()
    colors = _palette("viridis", len(prepared.isoflop_curves))
    has_vpnls = False
    has_a2_pass = False
    has_a2_fail = False
    x_type = "linear" if config.x_axis == "width" else "log"

    for color, curve in zip(colors, prepared.isoflop_curves, strict=False):
        x = isoflop_x_values(curve, config.x_axis)
        loss = [p.loss for p in curve.points]
        label = budget_legend_label(curve)
        fig.add_trace(
            go.Scatter(
                x=x.tolist(),
                y=loss,
                mode="lines+markers",
                name=label,
                legendgroup=curve.budget_label,
                line={"color": color, "width": 2},
                marker={"size": 7},
            )
        )

        if config.show_vpnls and prepared.fit is not None:
            pred = vpnls_overlay_y(prepared.fit, curve)
            fig.add_trace(
                go.Scatter(
                    x=x.tolist(),
                    y=pred.tolist(),
                    mode="lines",
                    showlegend=False,
                    legendgroup=curve.budget_label,
                    line={"color": color, "width": 1.5, "dash": "dash"},
                    opacity=0.75,
                )
            )
            has_vpnls = True

        if config.show_approach2 and prepared.approach2 is not None:
            fit = prepared.approach2.by_budget().get(curve.budget_label)
            if fit is not None:
                x_dense = dense_isoflop_x_values(curve, config.x_axis)
                parabola = approach2_parabola_y(fit, curve, x_dense, config.x_axis)
                qc_pass = fit.qc.qc_pass
                overlay_color = color if qc_pass else APPROACH2_FAIL_COLOR
                fig.add_trace(
                    go.Scatter(
                        x=x_dense.tolist(),
                        y=parabola.tolist(),
                        mode="lines",
                        showlegend=False,
                        legendgroup=curve.budget_label,
                        line={
                            "color": overlay_color,
                            "width": 1.5,
                            "dash": "dot",
                        },
                        opacity=0.55 if not qc_pass else 0.9,
                    )
                )
                vertex_x = approach2_vertex_x(fit, config.x_axis)
                if qc_pass and fit.vertex_loss > 0 and vertex_x is not None:
                    has_a2_pass = True
                    fig.add_trace(
                        go.Scatter(
                            x=[vertex_x],
                            y=[fit.vertex_loss],
                            mode="markers",
                            showlegend=False,
                            legendgroup=curve.budget_label,
                            marker={"color": color, "size": 12, "symbol": "star"},
                        )
                    )
                elif not qc_pass:
                    has_a2_fail = True

    subtitle = isoflop_subtitle(prepared)
    xaxis = {
        "title": isoflop_x_label(config.x_axis),
        "type": x_type,
    }
    if config.x_axis == "parameters" and config.annotate_width:
        tick_x, tick_labels = parameter_width_tick_labels(prepared)
        xaxis["tickmode"] = "array"
        xaxis["tickvals"] = tick_x
        xaxis["ticktext"] = [text.replace("\n", "<br>") for text in tick_labels]
        xaxis["range"] = [
            math.log10(min(tick_x) * 0.88),
            math.log10(max(tick_x) * 1.12),
        ]
    layout = {
        "title": {
            "text": isoflop_title(prepared),
            "x": 0.5,
            "xanchor": "center",
        },
        "xaxis": xaxis,
        "yaxis_title": f"{prepared.loss_label} loss",
        "yaxis_type": "log",
        "template": "plotly_white",
        "legend": {
            "font": {"size": 10},
            "orientation": "h",
            "yanchor": "top",
            "y": -0.22,
            "xanchor": "center",
            "x": 0.5,
        },
        "margin": {"b": 120 if subtitle else 90},
        "annotations": [
            {
                "text": _isoflop_style_annotation(
                    has_vpnls=has_vpnls,
                    has_a2_pass=has_a2_pass,
                    has_a2_fail=has_a2_fail,
                ),
                "xref": "paper",
                "yref": "paper",
                "x": 0.01,
                "y": 0.99,
                "xanchor": "left",
                "yanchor": "top",
                "showarrow": False,
                "font": {"size": 10},
                "bgcolor": "rgba(255,255,255,0.85)",
                "bordercolor": "#cccccc",
                "borderwidth": 1,
            }
        ],
    }
    fig.update_layout(**layout)
    return _save_figure(fig, save_dir, filename, write_html=write_html)


def plot_loss_vs_flops(
    prepared: ScalingPlotPrepared,
    save_dir: str | Path,
    filename: str = "loss_vs_flops",
    *,
    write_html: bool = False,
) -> Path:
    """
    Draw the loss against the cumulative FLOPs, one curve for each width.

    Args:
        prepared: The prepared figure data.
        save_dir: The directory for the figure. The function creates it.
        filename: The file name. The function adds ``.png``.
        write_html: If true, also write an HTML file with the same stem.

    Returns:
        The path of the PNG file.
    """
    fig = go.Figure()
    colors = _palette("plasma", len(prepared.width_curves))

    for color, curve in zip(colors, prepared.width_curves, strict=False):
        flops = [p.cumulative_flops for p in curve.points]
        loss = [p.loss for p in curve.points]
        fig.add_trace(
            go.Scatter(
                x=flops,
                y=loss,
                mode="lines+markers",
                name=f"w{curve.width}",
                line={"color": color, "width": 2},
                marker={"size": 7},
            )
        )

    fig.update_layout(
        title="Loss vs compute by width",
        xaxis_title="Cumulative train FLOPs",
        yaxis_title=f"{prepared.loss_label} loss",
        xaxis_type="log",
        yaxis_type="log",
        template="plotly_white",
        legend={"font": {"size": 10}},
    )
    return _save_figure(fig, save_dir, filename, write_html=write_html)


def plot_flop_rel_error_qc(
    prepared: ScalingPlotPrepared,
    save_dir: str | Path,
    filename: str = "flop_rel_error_qc",
    *,
    write_html: bool = False,
) -> Path:
    """
    Draw the FLOP error of each cooldown against the accepted band.

    Args:
        prepared: The prepared figure data.
        save_dir: The directory for the figure. The function creates it.
        filename: The file name. The function adds ``.png``.
        write_html: If true, also write an HTML file with the same stem.

    Returns:
        The path of the PNG file.

    Raises:
        ValueError: If the data has no row with a FLOP error.
    """
    if not prepared.qc_rows:
        raise ValueError("no QC rows with flop_rel_error to plot")

    labels = [row.cooldown_id for row in prepared.qc_rows]
    rel_err_pct = [100.0 * row.flop_rel_error for row in prepared.qc_rows]
    band_pct = 100.0 * prepared.flop_rel_err_band
    colors = ["#c0392b" if abs(val) > band_pct else "#2980b9" for val in rel_err_pct]

    fig = go.Figure(
        go.Bar(
            x=rel_err_pct,
            y=labels,
            orientation="h",
            marker={"color": colors},
        )
    )
    fig.add_vline(x=band_pct, line_dash="dash", line_color="#e67e22")
    fig.add_vline(x=-band_pct, line_dash="dash", line_color="#e67e22")
    fig.add_vline(x=0.0, line_color="#7f8c8d", line_width=1)
    fig.update_layout(
        title="Isoflop FLOP accounting QC",
        xaxis_title="F_actual / F_budget − 1 (%)",
        yaxis={"tickfont": {"size": 9}, "autorange": "reversed"},
        template="plotly_white",
        height=max(450, 28 * len(labels)),
    )
    return _save_figure(fig, save_dir, filename, write_html=write_html)


def plot_scaling_curves(
    prepared: ScalingPlotPrepared,
    save_dir: str | Path,
    *,
    prefix: str = "",
    write_html: bool = False,
    isoflop_x_axis: Literal["parameters", "width"] = "parameters",
    show_vpnls: bool = True,
    show_approach2: bool = True,
    annotate_width: bool = True,
) -> dict[str, Path]:
    """
    Write the three scaling figures to a directory.

    The VPNLS overlay needs a fit in ``prepared``, and the Approach 2 overlay needs the
    Approach 2 fits. The width labels apply only to the parameter axis.

    Args:
        prepared: The prepared figure data.
        save_dir: The directory for the figures. The function creates it.
        prefix: A prefix for the file names, joined with an underscore. Empty adds none.
        write_html: If true, also write an HTML file for each figure.
        isoflop_x_axis: The quantity on the x axis of the isoflop figure.
        show_vpnls: If true and a fit exists, draw the VPNLS fit.
        show_approach2: If true and Approach 2 fits exist, draw the parabolas.
        annotate_width: If true, label the parameter axis with the widths.

    Returns:
        The path of each figure, keyed by ``isoflop_loss_vs_params``, ``loss_vs_flops``
        and ``flop_rel_error_qc``.
    """
    isoflop_config = IsoflopPlotConfig(
        x_axis=isoflop_x_axis,
        show_vpnls=show_vpnls and prepared.fit is not None,
        show_approach2=show_approach2 and prepared.approach2 is not None,
        annotate_width=annotate_width and isoflop_x_axis == "parameters",
    )
    stem = f"{prefix}_" if prefix else ""
    return {
        "isoflop_loss_vs_params": plot_isoflop_loss_vs_params(
            prepared,
            save_dir,
            f"{stem}isoflop_loss_vs_params",
            write_html=write_html,
            isoflop_config=isoflop_config,
        ),
        "loss_vs_flops": plot_loss_vs_flops(
            prepared,
            save_dir,
            f"{stem}loss_vs_flops",
            write_html=write_html,
        ),
        "flop_rel_error_qc": plot_flop_rel_error_qc(
            prepared,
            save_dir,
            f"{stem}flop_rel_error_qc",
            write_html=write_html,
        ),
    }
