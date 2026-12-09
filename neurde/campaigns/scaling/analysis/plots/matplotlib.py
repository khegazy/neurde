# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Draw the scaling campaign figures with Matplotlib and write them as PNG files.

The figures are the isoflop loss against the parameter count and the loss against the
cumulative FLOPs for each width. A third figure shows the FLOP error of each cooldown.
The module selects the ``Agg`` backend when it is imported.

This is a separate file from ``plotly.py`` because ``plots/__init__.py`` imports it as
the default backend. ``plotly.py`` loads only when a caller asks for Plotly.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedFormatter, FixedLocator, NullFormatter, NullLocator

from neurde.campaigns.scaling.analysis.plots.isoflop_figure import (
    APPROACH2_FAIL_COLOR,
    IsoflopPlotConfig,
    approach2_parabola_y,
    approach2_vertex_x,
    budget_legend_label,
    dense_isoflop_x_values,
    isoflop_title,
    isoflop_x_label,
    isoflop_x_values,
    parameter_width_tick_labels,
    vpnls_overlay_y,
)
from neurde.campaigns.scaling.analysis.plots.prepared import ScalingPlotPrepared
from neurde.utils.fs import PathLike, ensure_dir

_DEFAULT_DPI = 200
_ISO_FIGSIZE = (8.5, 5.2)


def _save_figure(fig: plt.Figure, save_dir: PathLike, filename: str) -> Path:
    out_dir = ensure_dir(save_dir)
    stem = filename.removesuffix(".png")
    out_path = out_dir / f"{stem}.png"
    fig.savefig(out_path, dpi=_DEFAULT_DPI, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _sequential_colors(n: int, cmap_name: str) -> list[tuple[float, ...]]:
    """*n* colours spread along a colormap (its midpoint for a single curve)."""
    cmap = plt.get_cmap(cmap_name)
    if n <= 1:
        return [cmap(0.55)]
    return [cmap(i / (n - 1)) for i in range(n)]


def _plot_isoflop_axes(
    ax: plt.Axes,
    prepared: ScalingPlotPrepared,
    config: IsoflopPlotConfig,
) -> tuple[list[Line2D], list[str], bool, bool, bool]:
    """Draw the isoflop curves and return the budget legend handles and labels."""
    colors = _sequential_colors(len(prepared.isoflop_curves), "viridis")
    budget_handles: list[Line2D] = []
    budget_labels: list[str] = []
    has_vpnls = False
    has_a2_pass = False
    has_a2_fail = False

    plot_fn = ax.semilogy if config.x_axis == "width" else ax.loglog

    for color, curve in zip(colors, prepared.isoflop_curves, strict=False):
        x = isoflop_x_values(curve, config.x_axis)
        loss = np.array([p.loss for p in curve.points], dtype=np.float64)
        label = budget_legend_label(curve)
        (line,) = plot_fn(
            x,
            loss,
            "o-",
            color=color,
            lw=2.0,
            ms=6,
            label=label,
        )
        budget_handles.append(line)
        budget_labels.append(label)

        if config.show_vpnls and prepared.fit is not None:
            pred = vpnls_overlay_y(prepared.fit, curve)
            plot_fn(
                x,
                pred,
                "--",
                color=color,
                lw=1.4,
                alpha=0.75,
            )
            has_vpnls = True

        if config.show_approach2 and prepared.approach2 is not None:
            fit = prepared.approach2.by_budget().get(curve.budget_label)
            if fit is not None:
                x_dense = dense_isoflop_x_values(curve, config.x_axis)
                parabola = approach2_parabola_y(fit, curve, x_dense, config.x_axis)
                qc_pass = fit.qc.qc_pass
                overlay_color = color if qc_pass else APPROACH2_FAIL_COLOR
                plot_fn(
                    x_dense,
                    parabola,
                    ":",
                    color=overlay_color,
                    lw=1.6,
                    alpha=0.55 if not qc_pass else 0.9,
                )
                if qc_pass:
                    has_a2_pass = True
                    vertex_x = approach2_vertex_x(fit, config.x_axis)
                    vertex_y = float(fit.vertex_loss)
                    if vertex_y > 0 and vertex_x is not None:
                        ax.scatter(
                            [vertex_x],
                            [vertex_y],
                            marker="*",
                            s=120,
                            color=color,
                            zorder=5,
                        )
                else:
                    has_a2_fail = True

    ax.set_xlabel(isoflop_x_label(config.x_axis))
    ax.set_ylabel(f"{prepared.loss_label} loss")
    ax.set_title(isoflop_title(prepared), fontsize=11)
    ax.grid(True, which="both", alpha=0.25)
    if config.x_axis == "parameters" and config.annotate_width:
        tick_x, tick_labels = parameter_width_tick_labels(prepared)
        ax.set_xlim(min(tick_x) * 0.88, max(tick_x) * 1.12)
        ax.xaxis.set_major_locator(FixedLocator(tick_x))
        ax.xaxis.set_major_formatter(FixedFormatter(tick_labels))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_minor_formatter(NullFormatter())
        for label in ax.get_xticklabels():
            label.set_fontsize(7)
            label.set_linespacing(0.9)
    return budget_handles, budget_labels, has_vpnls, has_a2_pass, has_a2_fail


def _style_legend_handles(
    *,
    has_vpnls: bool,
    has_a2_pass: bool,
    has_a2_fail: bool,
) -> list[Line2D]:
    handles = [
        Line2D([0], [0], color="k", lw=2.0, marker="o", ms=5, label="Data"),
    ]
    if has_vpnls:
        handles.append(Line2D([0], [0], color="k", lw=1.4, ls="--", label="VPNLS fit"))
    if has_a2_pass or has_a2_fail:
        handles.append(
            Line2D(
                [0],
                [0],
                color="k",
                lw=1.6,
                ls=":",
                label="Approach 2 parabola",
            )
        )
    if has_a2_pass:
        handles.append(
            Line2D(
                [0],
                [0],
                color="k",
                marker="*",
                ls="",
                ms=10,
                label="Vertex (QC pass)",
            )
        )
    if has_a2_fail:
        handles.append(
            Line2D(
                [0],
                [0],
                color=APPROACH2_FAIL_COLOR,
                lw=1.6,
                ls=":",
                label="Parabola (QC fail)",
            )
        )
    return handles


def plot_isoflop_loss_vs_params(
    prepared: ScalingPlotPrepared,
    save_dir: str | Path,
    filename: str = "isoflop_loss_vs_params",
    *,
    isoflop_config: IsoflopPlotConfig | None = None,
) -> Path:
    """
    Draw the isoflop curves, with the VPNLS and Approach 2 overlays when they are set.

    Args:
        prepared: The prepared figure data.
        save_dir: The directory for the figure. The function creates it.
        filename: The file name. The function adds ``.png``.
        isoflop_config: The options of the figure. ``None`` uses the defaults.

    Returns:
        The path of the PNG file.
    """
    config = isoflop_config or IsoflopPlotConfig()
    fig, ax = plt.subplots(figsize=_ISO_FIGSIZE)
    budget_handles, budget_labels, has_vpnls, has_a2_pass, has_a2_fail = (
        _plot_isoflop_axes(ax, prepared, config)
    )

    style_handles = _style_legend_handles(
        has_vpnls=has_vpnls,
        has_a2_pass=has_a2_pass,
        has_a2_fail=has_a2_fail,
    )
    style_leg = ax.legend(
        handles=style_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.15),
        ncol=min(4, len(style_handles)),
        fontsize=7,
        frameon=False,
    )
    ax.add_artist(style_leg)
    ax.legend(
        handles=budget_handles,
        labels=budget_labels,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.22),
        ncol=min(3, max(len(budget_labels), 1)),
        fontsize=8,
        frameon=False,
    )
    fig.subplots_adjust(bottom=0.26 if config.annotate_width else 0.22, top=0.88)
    return _save_figure(fig, save_dir, filename)


def plot_loss_vs_flops(
    prepared: ScalingPlotPrepared,
    save_dir: str | Path,
    filename: str = "loss_vs_flops",
) -> Path:
    """
    Draw the loss against the cumulative FLOPs, one curve for each width.

    Args:
        prepared: The prepared figure data.
        save_dir: The directory for the figure. The function creates it.
        filename: The file name. The function adds ``.png``.

    Returns:
        The path of the PNG file.
    """
    fig, ax = plt.subplots(figsize=(7.2, 4.8), constrained_layout=True)
    colors = _sequential_colors(len(prepared.width_curves), "plasma")

    for color, curve in zip(colors, prepared.width_curves, strict=False):
        flops = np.array([p.cumulative_flops for p in curve.points], dtype=np.float64)
        loss = np.array([p.loss for p in curve.points], dtype=np.float64)
        ax.loglog(
            flops,
            loss,
            "o-",
            color=color,
            lw=2.0,
            ms=6,
            label=f"w{curve.width}",
        )

    ax.set_xlabel("Cumulative train FLOPs")
    ax.set_ylabel(f"{prepared.loss_label} loss")
    ax.set_title("Loss vs compute by width")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=8, loc="best")
    return _save_figure(fig, save_dir, filename)


def plot_flop_rel_error_qc(
    prepared: ScalingPlotPrepared,
    save_dir: str | Path,
    filename: str = "flop_rel_error_qc",
) -> Path:
    """
    Draw the FLOP error of each cooldown against the accepted band.

    Args:
        prepared: The prepared figure data.
        save_dir: The directory for the figure. The function creates it.
        filename: The file name. The function adds ``.png``.

    Returns:
        The path of the PNG file.

    Raises:
        ValueError: If the data has no row with a FLOP error.
    """
    if not prepared.qc_rows:
        raise ValueError("no QC rows with flop_rel_error to plot")

    labels = [row.cooldown_id for row in prepared.qc_rows]
    rel_err_pct = np.array(
        [100.0 * row.flop_rel_error for row in prepared.qc_rows],
        dtype=np.float64,
    )
    band_pct = 100.0 * prepared.flop_rel_err_band
    out_of_band = np.abs(rel_err_pct) > band_pct

    fig_h = max(4.0, 0.22 * len(labels) + 1.5)
    fig, ax = plt.subplots(figsize=(8.5, fig_h), constrained_layout=True)
    y_pos = np.arange(len(labels))
    colors = ["#c0392b" if bad else "#2980b9" for bad in out_of_band]
    ax.barh(y_pos, rel_err_pct, color=colors, alpha=0.85)
    ax.axvline(
        band_pct, color="#e67e22", ls="--", lw=1.2, label=f"+{band_pct:.1f}% band"
    )
    ax.axvline(
        -band_pct, color="#e67e22", ls="--", lw=1.2, label=f"-{band_pct:.1f}% band"
    )
    ax.axvline(0.0, color="#7f8c8d", lw=0.8)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=7)
    ax.set_xlabel("F_actual / F_budget − 1 (%)")
    ax.set_title("Isoflop FLOP accounting QC")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(True, axis="x", alpha=0.25)
    return _save_figure(fig, save_dir, filename)


def plot_scaling_curves(
    prepared: ScalingPlotPrepared,
    save_dir: str | Path,
    *,
    prefix: str = "",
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
    outputs = {
        "isoflop_loss_vs_params": plot_isoflop_loss_vs_params(
            prepared,
            save_dir,
            f"{stem}isoflop_loss_vs_params",
            isoflop_config=isoflop_config,
        ),
        "loss_vs_flops": plot_loss_vs_flops(prepared, save_dir, f"{stem}loss_vs_flops"),
        "flop_rel_error_qc": plot_flop_rel_error_qc(
            prepared, save_dir, f"{stem}flop_rel_error_qc"
        ),
    }
    return outputs
