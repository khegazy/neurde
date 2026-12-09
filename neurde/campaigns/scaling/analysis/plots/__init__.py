# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Choose the backend of the scaling figures and plot a campaign with it.

``get_scaling_plotter`` returns the Matplotlib module, or the Plotly module on the first
request for it. ``plot_scaling_curves`` plots the figures with the chosen backend.
"""

from __future__ import annotations

from pathlib import Path
from types import ModuleType
from typing import Any, Literal, TypedDict, Unpack

from neurde.utils.validate import require_choice

from . import matplotlib as _matplotlib
from .prepared import ScalingPlotPrepared

_SUPPORTED_BACKENDS = ("matplotlib", "plotly")
_plotly_module: Any = None


def get_scaling_plotter(backend: str = "matplotlib") -> ModuleType:
    """
    Return the plot module of a backend.

    The Plotly module imports on the first request, so Plotly and Kaleido stay optional.
    An unknown backend raises ``ValueError``.

    Args:
        backend: The backend name, ``matplotlib`` or ``plotly``.

    Returns:
        The module that holds ``plot_scaling_curves``.
    """
    require_choice("scaling plot backend", backend, _SUPPORTED_BACKENDS)
    if backend == "matplotlib":
        return _matplotlib
    global _plotly_module
    if _plotly_module is None:
        from . import plotly as _pl

        _plotly_module = _pl
    return _plotly_module


class ScalingPlotKwargs(TypedDict, total=False):
    """
    The keywords of ``plot_scaling_curves`` in the backend modules.

    Only the Plotly backend takes ``write_html``.

    Attributes:
        prefix: The prefix of the file names.
        write_html: If true, also write an HTML file for each figure.
        isoflop_x_axis: The x axis of the isoflop figure.
        show_vpnls: If true, draw the VPNLS fit.
        show_approach2: If true, draw the Approach 2 parabolas.
        annotate_width: If true, label the parameter axis with the widths.
    """

    prefix: str
    write_html: bool
    isoflop_x_axis: Literal["parameters", "width"]
    show_vpnls: bool
    show_approach2: bool
    annotate_width: bool


def plot_scaling_curves(
    prepared: ScalingPlotPrepared,
    save_dir: str | Path,
    *,
    backend: str = "matplotlib",
    **kwargs: Unpack[ScalingPlotKwargs],
) -> dict[str, Path]:
    """
    Plot the scaling figures with a backend.

    Args:
        prepared: The prepared figure data.
        save_dir: The directory for the figures. The function creates it.
        backend: The backend name, ``matplotlib`` or ``plotly``.
        **kwargs: The keywords of ``plot_scaling_curves`` in the backend module.

    Returns:
        The path of each figure, keyed by figure name.
    """
    return get_scaling_plotter(backend).plot_scaling_curves(
        prepared,
        save_dir,
        **kwargs,
    )
