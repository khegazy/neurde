# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""What Plotly draws, seen in the pixels of a Kaleido image: a hatched overlay
alternates the overlay colour with what lies beneath it, where a plain tint is one flat
colour; and a figure is filled by what it shows, whatever the aspect of the domain."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from neurde.viz.figures.backends.base import get_backend, save_figure
from neurde.viz.figures.build.comparison import ComparisonOptions, comparison_figure
from neurde.viz.figures.spec import (
    ColorScale,
    FigureSpec,
    HeatmapPanel,
    Overlay,
    unit_edges,
)
from PIL import Image

NY, NX = 20, 30
RED = "#FF0000"
EDGE_MARGIN_PX = 8
MIN_COVERAGE = 0.8


def a_figure_with_a_block(hatch: str | None) -> FigureSpec:
    """A flat heatmap with a block overlaid in red: only the overlay has structure."""
    mask = np.zeros((NY, NX), dtype=bool)
    mask[5:15, 8:22] = True
    panel = HeatmapPanel(
        "flat",
        np.full((NY, NX), 0.5),
        unit_edges(NX),
        unit_edges(NY),
        ColorScale("viridis", 0.0, 1.0),
        overlays=(Overlay(mask, "block", "block", RED, hatch, "surface"),),
    )
    return FigureSpec(grid=((panel,),), size=(6.0, 4.0))


def red_pixels(path: Path) -> np.ndarray:
    pixels = np.asarray(Image.open(path).convert("RGB")).astype(int)
    return (pixels[..., 0] > 200) & (pixels[..., 1] < 80) & (pixels[..., 2] < 80)


def inside_the_block(red_outline: np.ndarray, red: np.ndarray) -> np.ndarray:
    """What ``red`` shows inside the block whose outline is ``red_outline``."""
    rows, cols = np.nonzero(red_outline)
    return red[
        rows.min() + EDGE_MARGIN_PX : rows.max() - EDGE_MARGIN_PX,
        cols.min() + EDGE_MARGIN_PX : cols.max() - EDGE_MARGIN_PX,
    ]


@pytest.mark.slow
def test_a_hatched_overlay_alternates_the_overlay_colour_with_what_lies_beneath(
    tmp_path: Path,
) -> None:
    backend = get_backend("plotly")
    with backend.session():
        save_figure(backend, a_figure_with_a_block(None), tmp_path / "tint.png")
        save_figure(backend, a_figure_with_a_block("//"), tmp_path / "hatch.png")
    tint_red, hatch_red = (
        red_pixels(tmp_path / "tint.png"),
        red_pixels(tmp_path / "hatch.png"),
    )

    tinted = inside_the_block(tint_red, tint_red)
    hatched = inside_the_block(tint_red, hatch_red)

    assert tinted.mean() == 0.0
    assert 0.1 < hatched.mean() < 0.7
    middle = hatched[hatched.shape[0] // 2]
    assert np.count_nonzero(np.diff(middle.astype(int))) >= 8


@pytest.mark.slow
def test_the_pair_figure_of_a_wide_tall_or_square_domain_is_filled_by_what_it_shows(
    tmp_path: Path,
) -> None:
    """The non-white pixels (panels, ticks, colourbars, titles) span at least 80% of the
    image; with a fixed 3.4 in panel a 512 x 64 domain filled a tenth of it."""
    backend = get_backend("plotly")
    rng = np.random.default_rng(0)
    covered: dict[tuple[int, int], float] = {}
    with backend.session():
        for nx, ny in ((512, 64), (64, 512), (64, 64)):
            spec = comparison_figure(
                [rng.random((1, nx, ny)), rng.random((1, nx, ny))],
                "density",
                ComparisonOptions(),
            )
            path = tmp_path / f"pair_{nx}x{ny}.png"
            save_figure(backend, spec, path)
            pixels = np.asarray(Image.open(path).convert("RGB")).astype(int)
            rows, cols = np.nonzero(np.abs(pixels - 255).max(axis=2) > 12)
            box = (np.ptp(rows) + 1) * (np.ptp(cols) + 1)
            covered[nx, ny] = box / (pixels.shape[0] * pixels.shape[1])

    assert all(fraction >= MIN_COVERAGE for fraction in covered.values()), covered
