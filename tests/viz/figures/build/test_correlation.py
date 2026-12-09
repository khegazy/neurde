# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Spatial correlation maps of the training diagnostics and the grid figure that shows them:
`neurde/viz/figures/build/correlation.py`.

The coefficient algebra (a map's mean is the scalar coefficient, a field correlates with
itself at 1, the maps are symmetric) is pinned as properties on plain arrays. The figure
is a spec: each unique channel pair is one panel of its pixel-level correlation map, as
given; the mean of the map is its caption ``r``. Both backends draw it the same
(`tests/viz/figures/backends/test_parity.py`); a hot cell's pixels are in
`tests/viz/figures/test_pixels.py`.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from hypothesis import assume, given, settings
from neurde.config.components.plots import (
    CorrelationMethod,
    PlotCorrelationMatrixConfig,
)
from neurde.viz.figures.build.correlation import (
    correlation_figure,
    spatial_correlation_map,
    spatial_correlation_matrix,
)
from neurde.viz.figures.spec import HeatmapPanel
from pydantic import ValidationError
from tests.support import strategies as st_k

METHODS: tuple[CorrelationMethod, ...] = ("pearson", "spearman")
LABELS = ["q0 rest", "q1 (+1,0)", "q2 (0,+1)", "q3 (-1,0)"]


@pytest.mark.property
@settings(max_examples=40)
@given(
    a=st_k.signed_tensor((8, 8), bound=10.0),
    b=st_k.signed_tensor((8, 8), bound=10.0),
)
def test_the_pearson_map_averages_to_the_scalar_pearson_of_the_flattened_fields(
    a: torch.Tensor, b: torch.Tensor
) -> None:
    field_a, field_b = a.numpy(), b.numpy()
    assume(field_a.std() > 1e-3 and field_b.std() > 1e-3)

    corr_map = spatial_correlation_map(field_a, field_b, method="pearson")

    assert corr_map.shape == field_a.shape
    assert float(corr_map.mean()) == pytest.approx(
        float(np.corrcoef(field_a.ravel(), field_b.ravel())[0, 1]), abs=1e-9
    )


@pytest.mark.property
@settings(max_examples=40)
@given(
    a=st_k.signed_tensor((8, 8), bound=10.0),
    b=st_k.signed_tensor((8, 8), bound=10.0),
)
@pytest.mark.parametrize("method", METHODS)
def test_a_field_correlates_with_itself_at_one_and_the_coefficient_is_symmetric(
    a: torch.Tensor, b: torch.Tensor, method: CorrelationMethod
) -> None:
    field_a, field_b = a.numpy(), b.numpy()
    assume(field_a.std() > 1e-3 and field_b.std() > 1e-3)

    def coefficient(first: np.ndarray, second: np.ndarray) -> float:
        return float(spatial_correlation_map(first, second, method=method).mean())

    assert coefficient(field_a, field_a) == pytest.approx(1.0)
    assert coefficient(field_a, field_b) == pytest.approx(coefficient(field_b, field_a))


def test_the_map_shows_where_the_shared_structure_lives() -> None:
    base = np.zeros((16, 16))
    base[4:12, 4:12] = 1.0
    shifted = np.roll(base, 2, axis=1)

    corr_map = spatial_correlation_map(base, shifted, method="pearson")

    assert corr_map[4:12, 6:14].mean() > corr_map[0:4, :].mean()


def test_a_monotone_transform_correlates_perfectly_by_rank() -> None:
    x = np.linspace(0.0, 1.0, 32).reshape(4, 8)

    corr_map = spatial_correlation_map(x, x**3, method="spearman")

    assert float(corr_map.mean()) == pytest.approx(1.0)


@pytest.mark.property
@settings(max_examples=20)
@given(
    fields=st_k.signed_tensor((4, 6, 6), bound=5.0),
    channels=st_k.step_counts(minimum=2, maximum=4),
)
def test_the_matrix_holds_each_unordered_channel_pair_once(
    fields: torch.Tensor, channels: int
) -> None:
    pairs = spatial_correlation_matrix(fields[:channels].numpy(), method="pearson")

    assert [(i, j) for i, j, _ in pairs] == [
        (i, j) for i in range(channels) for j in range(i + 1, channels)
    ]
    assert all(corr_map.shape == (6, 6) for _, _, corr_map in pairs)


def test_a_matrix_needs_two_channels() -> None:
    with pytest.raises(ValueError, match="At least two channels"):
        spatial_correlation_matrix(np.ones((1, 4, 4)))


def test_an_unknown_correlation_method_is_refused() -> None:
    with pytest.raises(ValidationError, match="pearson"):
        PlotCorrelationMatrixConfig.model_validate({"method": "kendall"})


def a_stack(channels: int, h: int = 4, w: int = 6) -> np.ndarray:
    return np.random.default_rng(5).standard_normal((channels, h, w))


def figure_of(
    channels: np.ndarray, *, method: CorrelationMethod = "pearson"
) -> tuple[list[HeatmapPanel], list[list[bool]]]:
    spec = correlation_figure(
        spatial_correlation_matrix(channels, method=method),
        channel_labels=LABELS[: len(channels)],
        title="Geq",
        method=method,
    )
    panels = [p for row in spec.grid for p in row if isinstance(p, HeatmapPanel)]
    return panels, [[p is None for p in row] for row in spec.grid]


def test_each_unique_channel_pair_is_a_panel_titled_with_both_directions() -> None:
    panels, _ = figure_of(a_stack(3))

    assert [p.title for p in panels] == [
        "q0 rest × q1 (+1,0)",
        "q0 rest × q2 (0,+1)",
        "q1 (+1,0) × q2 (0,+1)",
    ]


def test_each_panel_shows_its_correlation_map_as_given_and_prints_its_mean() -> None:
    channels = a_stack(3)
    maps = [m for _, _, m in spatial_correlation_matrix(channels)]

    panels, _ = figure_of(channels)

    for panel, corr_map in zip(panels, maps, strict=True):
        np.testing.assert_array_equal(panel.values, corr_map)
        assert panel.caption == f"$r={corr_map.mean():.2f}$"


def test_the_correlation_maps_share_the_diverging_map_and_one_colorbar() -> None:
    spec = correlation_figure(
        spatial_correlation_matrix(a_stack(3)), channel_labels=LABELS, title="Geq"
    )

    panels = [p for row in spec.grid for p in row if isinstance(p, HeatmapPanel)]
    assert {p.scale.cmap for p in panels} == {"RdBu_r"}
    assert not any(p.colorbar for p in panels)
    assert spec.colorbar_label == r"$z_i(x,y)\,z_j(x,y)$"


def test_the_correlation_colour_range_is_fixed_at_plus_minus_one() -> None:
    channels = a_stack(3)
    channels[1] *= 100.0

    panels, _ = figure_of(channels)

    assert {(p.scale.vmin, p.scale.vmax) for p in panels} == {(-1.0, 1.0)}


def test_the_title_names_the_method_and_what_r_means() -> None:
    spec = correlation_figure(
        spatial_correlation_matrix(a_stack(2), method="spearman"),
        channel_labels=LABELS,
        title="Geq",
        method="spearman",
    )

    assert spec.title.startswith("Geq (spearman;")
    assert "$r$ = spatial mean" in spec.title


@pytest.mark.parametrize(
    ("channels", "grid"),
    [
        pytest.param(2, (1, 1), id="one-pair"),
        pytest.param(3, (2, 2), id="three-pairs"),
        pytest.param(4, (2, 3), id="six-pairs"),
    ],
)
def test_the_pair_panels_fill_a_compact_grid_and_the_spare_cells_stay_empty(
    channels: int, grid: tuple[int, int]
) -> None:
    panels, empty = figure_of(a_stack(channels))

    assert (len(empty), len(empty[0])) == grid
    assert len(panels) == channels * (channels - 1) // 2
    assert sum(cell for row in empty for cell in row) == grid[0] * grid[1] - len(panels)


def test_a_figure_without_pairs_or_labels_is_refused() -> None:
    with pytest.raises(ValueError, match="direction pair"):
        correlation_figure([], channel_labels=LABELS, title="Geq")
    with pytest.raises(ValueError, match="channel_labels"):
        correlation_figure(
            spatial_correlation_matrix(a_stack(2)), channel_labels=[], title="Geq"
        )
