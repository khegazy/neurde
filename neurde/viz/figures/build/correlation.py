# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Spatial correlation maps of channel pairs, and the grid figure that shows them.

The maps give the contribution of each pixel to the correlation of two channels. The
figure is a compact grid with one map for each channel pair.

Only ``training.py`` imports it. The correlation figure colours its maps on a fixed
range. It lays them out in a compact grid, so it stays apart from the comparison figure.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import rankdata

from neurde.config.components.plots import CorrelationMethod
from neurde.viz.figures.layout import sized_figure
from neurde.viz.figures.scale import DIVERGING_CMAP, fixed
from neurde.viz.figures.spec import FigureSpec, HeatmapPanel, Panel, unit_edges

COLORBAR_LABEL = r"$z_i(x,y)\,z_j(x,y)$"


def _standardize_field(field: np.ndarray, *, method: CorrelationMethod) -> np.ndarray:
    arr = np.asarray(field, dtype=np.float64)
    if method == "spearman":
        arr = rankdata(arr.ravel()).reshape(arr.shape)
    std = float(np.std(arr))
    if std <= 0.0:
        return np.zeros_like(arr)
    return (arr - np.mean(arr)) / std


def spatial_correlation_map(
    field_a: np.ndarray,
    field_b: np.ndarray,
    *,
    method: CorrelationMethod = "pearson",
) -> np.ndarray:
    """
    Return the pixel-level contribution map of a Pearson or Spearman correlation.

    Each pixel holds the standardized product ``z_a(x, y) * z_b(x, y)``. The spatial
    mean equals the usual scalar correlation coefficient. The map shows where that
    correlation comes from in image space, not in lag space. Two equal fields give
    ``z_a ** 2``. Two equal constant fields give ones.

    Args:
        field_a: First 2-D field.
        field_b: Second 2-D field, the shape of ``field_a``.
        method: ``"pearson"``, or ``"spearman"`` to rank the values first.

    Returns:
        The map, the shape of the fields.

    Raises:
        ValueError: If a field is not 2-D, or the shapes differ.
    """
    a = np.asarray(field_a, dtype=np.float64)
    b = np.asarray(field_b, dtype=np.float64)
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError(f"fields must be 2-D, got shapes {a.shape} and {b.shape}")
    if a.shape != b.shape:
        raise ValueError(f"field shapes must match, got {a.shape} vs {b.shape}")

    z_a = _standardize_field(a, method=method)
    z_b = _standardize_field(b, method=method)
    if np.allclose(a, b):
        if np.allclose(z_a, 0.0):
            return np.ones_like(a)
        return z_a * z_a
    return z_a * z_b


def spatial_correlation_matrix(
    fields: np.ndarray,
    *,
    method: CorrelationMethod = "pearson",
) -> list[tuple[int, int, np.ndarray]]:
    """
    Return the unique upper-triangle correlation maps of a stack of fields.

    The function skips the diagonal (a channel with itself) and the symmetric lower
    triangle.

    Args:
        fields: Stack of 2-D fields, shape ``(K, H, W)``.
        method: ``"pearson"`` or ``"spearman"``.

    Returns:
        A list of ``(i, j, map)`` with ``j > i``. Each map is ``(H, W)``.

    Raises:
        ValueError: If ``fields`` is not 3-D or has fewer than two channels.
    """
    arr = np.asarray(fields, dtype=np.float64)
    if arr.ndim != 3:
        raise ValueError(f"fields must be 3-D [K, H, W], got shape {arr.shape}")
    if arr.shape[0] < 2:
        raise ValueError("At least two channels are required for a correlation matrix")

    k = arr.shape[0]
    return [
        (i, j, spatial_correlation_map(arr[i], arr[j], method=method))
        for i in range(k)
        for j in range(i + 1, k)
    ]


def _compact_grid_shape(n_panels: int) -> tuple[int, int]:
    ncols = max(1, int(np.ceil(np.sqrt(n_panels))))
    nrows = int(np.ceil(n_panels / ncols))
    return nrows, ncols


def correlation_figure(
    pairs: list[tuple[int, int, np.ndarray]],
    *,
    channel_labels: list[str],
    title: str,
    method: CorrelationMethod = "pearson",
) -> FigureSpec:
    """
    Build a compact grid with one panel for each channel pair.

    A panel shows the correlation map as given, ``(ny, nx)`` with the first axis up. It
    uses the diverging map over the fixed range ``[-1, 1]``. Its title names both
    channels, and its caption gives the mean ``r`` of the map. The spare cells of the
    last row stay empty. One colourbar serves the figure.

    Args:
        pairs: The ``(i, j, map)`` triples of :func:`spatial_correlation_matrix`.
        channel_labels: Label of each channel, indexed by ``i`` and ``j``.
        title: Start of the figure title. The function adds the method and a note.
        method: Correlation method, named in the title.

    Returns:
        The figure spec.

    Raises:
        ValueError: If ``pairs`` or ``channel_labels`` is empty.
    """
    if not pairs:
        raise ValueError("At least one direction pair is required")
    if not channel_labels:
        raise ValueError("channel_labels must be non-empty")

    scale = fixed(-1.0, 1.0, cmap=DIVERGING_CMAP)
    nrows, ncols = _compact_grid_shape(len(pairs))
    panels: list[Panel | None] = []
    for i, j, corr_map in pairs:
        ny, nx = corr_map.shape
        panels.append(
            HeatmapPanel(
                title=f"{channel_labels[i]} × {channel_labels[j]}",
                values=corr_map,
                x_edges=unit_edges(nx),
                y_edges=unit_edges(ny),
                scale=scale,
                caption=f"$r={float(np.mean(corr_map)):.2f}$",
                colorbar=False,
            )
        )
    panels.extend([None] * (nrows * ncols - len(panels)))
    side = max(1.6, min(2.4, 12.0 / ncols))
    return sized_figure(
        tuple(tuple(panels[r * ncols : (r + 1) * ncols]) for r in range(nrows)),
        panel_in=side,
        title=(
            f"{title} ({method}; unique pairs, $r$ = spatial mean, "
            "maps saturated at $\\pm 1$)"
        ),
        colorbar_label=COLORBAR_LABEL,
    )
