# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
What the prediction / target / difference figure shows:
`neurde/viz/figures/build/comparison.py`.

Inputs are physical ``(channels, nx[, ny])`` arrays, as the evaluation hands them over.
A heatmap panel holds ``(ny, nx)`` values, x horizontal and y up, so every panel is the
transpose of its input. The colour rules (percentile-calibrated for a pair, raw range for
a lone dataset) are those of `neurde/viz/figures/scale.py`. What a backend draws from
these specs is in `tests/viz/figures/backends`.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest
from neurde.viz.figures.build.comparison import (
    ComparisonOptions,
    comparison_figure,
    flatten_non_spatial_axes,
)
from neurde.viz.figures.spec import FigureSpec, HeatmapPanel, LinePanel
from pydantic import ValidationError

NX, NY = 3, 4


def a_pair(channels: int = 2, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    return (
        rng.standard_normal((channels, NX, NY)),
        rng.standard_normal((channels, NX, NY)),
    )


def a_line_pair(channels: int = 2) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(3)
    return rng.standard_normal((channels, 8)), rng.standard_normal((channels, 8))


def with_an_outlier(base: np.ndarray) -> np.ndarray:
    outlier = base.copy()
    outlier[0, 0, 0] = 1.0e3
    return outlier


def figure(*data: np.ndarray, **options: object) -> FigureSpec:
    return comparison_figure(
        list(data), "lb", ComparisonOptions.model_validate(options)
    )


def heatmap(spec: FigureSpec, row: int, column: int) -> HeatmapPanel:
    panel = spec.grid[row][column]
    assert isinstance(panel, HeatmapPanel)
    return panel


def line(spec: FigureSpec, row: int) -> LinePanel:
    panel = spec.grid[row][0]
    assert isinstance(panel, LinePanel)
    return panel


def limits(panel: HeatmapPanel) -> tuple[float, float]:
    return panel.scale.vmin, panel.scale.vmax


# --- two datasets, 2-D: channels x [prediction, target, difference] ------------------


def test_a_pair_of_2d_datasets_is_a_grid_of_prediction_target_difference_per_channel() -> (
    None
):
    pred, target = a_pair(channels=2)

    spec = figure(pred, target)

    assert [len(row) for row in spec.grid] == [2, 2, 2]
    assert [heatmap(spec, row, 0).ylabel for row in range(3)] == [
        "Prediction",
        "Target",
        "Difference",
    ]
    assert [heatmap(spec, 0, c).title for c in range(2)] == ["lb : 0", "lb : 1"]


def test_a_pair_of_single_channel_datasets_is_titled_with_the_label_alone() -> None:
    pred, target = a_pair(channels=1)

    spec = figure(pred, target)

    assert heatmap(spec, 0, 0).title == "lb"
    assert sum(panel is not None for row in spec.grid for panel in row) == 3


def test_each_pair_panel_shows_its_array_with_x_horizontal_and_the_difference_is_target_minus_pred() -> (
    None
):
    pred, target = a_pair(channels=2)

    spec = figure(pred, target)

    for channel in range(2):
        np.testing.assert_array_equal(heatmap(spec, 0, channel).values, pred[channel].T)
        np.testing.assert_array_equal(
            heatmap(spec, 1, channel).values, target[channel].T
        )
        np.testing.assert_allclose(
            heatmap(spec, 2, channel).values, (target[channel] - pred[channel]).T
        )
    assert heatmap(spec, 0, 0).values.shape == (NY, NX)


def test_pair_cells_are_centred_on_the_integer_indices() -> None:
    pred, target = a_pair(channels=1)

    panel = heatmap(figure(pred, target), 0, 0)

    np.testing.assert_array_equal(panel.x_edges, np.arange(NX + 1) - 0.5)
    np.testing.assert_array_equal(panel.y_edges, np.arange(NY + 1) - 0.5)


def test_selected_channels_are_drawn_in_the_order_given() -> None:
    pred, target = a_pair(channels=3)

    spec = figure(pred, target, channel_indices=[2, 0])

    np.testing.assert_array_equal(heatmap(spec, 0, 0).values, pred[2].T)
    np.testing.assert_array_equal(heatmap(spec, 1, 1).values, target[0].T)


def test_pair_columns_are_numbered_by_the_selected_channel() -> None:
    pred, target = a_pair(channels=3)

    spec = figure(pred, target, channel_indices=[2, 0])

    assert [heatmap(spec, 0, c).title for c in range(2)] == ["lb : 2", "lb : 0"]


@pytest.mark.parametrize(
    ("symmetric", "expected"),
    [
        pytest.param(False, "viridis", id="default"),
        pytest.param(True, "RdBu_r", id="symmetric"),
    ],
)
def test_the_pair_prediction_and_target_share_a_map_and_the_difference_is_diverging(
    symmetric: bool, expected: str
) -> None:
    pred, target = a_pair(channels=1)

    spec = figure(pred, target, symmetric=symmetric)

    assert heatmap(spec, 0, 0).scale.cmap == expected
    assert heatmap(spec, 1, 0).scale.cmap == expected
    assert heatmap(spec, 2, 0).scale.cmap == "RdBu_r"


def test_a_pair_of_unknown_meaning_whose_data_straddle_zero_is_diverging_and_centred() -> (
    None
):
    pred, target = a_pair(channels=1)

    spec = figure(pred, target)

    bound = np.percentile(np.abs(np.stack([pred[0], target[0]])), 99)
    assert heatmap(spec, 0, 0).scale.cmap == "RdBu_r"
    assert limits(heatmap(spec, 0, 0)) == pytest.approx((-bound, bound))


def test_a_pair_of_unknown_meaning_with_positive_data_is_sequential() -> None:
    pred, target = a_pair(channels=1)

    spec = figure(np.abs(pred) + 1.0, np.abs(target) + 1.0)

    assert heatmap(spec, 0, 0).scale.cmap == "viridis"
    assert heatmap(spec, 1, 0).scale.cmap == "viridis"
    assert heatmap(spec, 2, 0).scale.cmap == "RdBu_r"


def test_the_meaning_of_an_unknown_pair_is_decided_once_for_every_channel() -> None:
    pred, target = a_pair(channels=2)
    pred[0], target[0] = np.abs(pred[0]) + 1.0, np.abs(target[0]) + 1.0

    spec = figure(pred, target)

    assert [heatmap(spec, row, 0).scale.cmap for row in range(2)] == ["RdBu_r"] * 2
    assert [heatmap(spec, row, 1).scale.cmap for row in range(2)] == ["RdBu_r"] * 2


def test_a_pair_channels_prediction_and_target_share_one_colour_range() -> None:
    pred, target = a_pair(channels=2)

    spec = figure(pred, target)

    for channel in range(2):
        assert heatmap(spec, 0, channel).scale == heatmap(spec, 1, channel).scale


def test_the_pair_colour_range_is_the_1st_to_99th_percentile_of_prediction_and_target() -> (
    None
):
    pred, target = a_pair(channels=1)
    pred = with_an_outlier(pred)

    spec = figure(pred, target)

    low, high = np.percentile(np.stack([pred[0], target[0]]), [1, 99])
    assert limits(heatmap(spec, 0, 0)) == pytest.approx((low, high))
    assert high < pred.max()


def test_a_symmetric_pair_is_ranged_by_the_99th_percentile_of_the_magnitude() -> None:
    pred, target = a_pair(channels=1)
    pred = with_an_outlier(pred)

    spec = figure(pred, target, symmetric=True)

    bound = np.percentile(np.abs(np.stack([pred[0], target[0]])), 99)
    assert limits(heatmap(spec, 0, 0)) == pytest.approx((-bound, bound))


def test_the_pair_difference_range_is_symmetric_at_the_99th_percentile_of_the_error() -> (
    None
):
    pred, target = a_pair(channels=1)
    pred = with_an_outlier(pred)

    spec = figure(pred, target)

    bound = np.percentile(np.abs(target[0] - pred[0]), 99)
    assert limits(heatmap(spec, 2, 0)) == pytest.approx((-bound, bound))


def test_each_pair_channel_has_its_own_colour_range() -> None:
    pred, target = a_pair(channels=2)
    pred[1] += 100.0
    target[1] += 100.0

    spec = figure(pred, target)

    assert heatmap(spec, 0, 0).scale.vmax < 10.0
    assert heatmap(spec, 0, 1).scale.vmin > 90.0


def test_a_log_error_figure_swaps_the_difference_row_for_log10_of_the_magnitude() -> (
    None
):
    pred, target = a_pair(channels=1)

    panel = heatmap(figure(pred, target, error_log_scale=True), 2, 0)

    assert panel.ylabel == "log10|error|"
    assert panel.scale.cmap == "viridis"
    np.testing.assert_allclose(panel.values, np.log10(np.abs(target[0] - pred[0])).T)


def test_the_log_error_range_is_the_1st_to_99th_percentile_not_symmetric() -> None:
    pred, target = a_pair(channels=1)

    panel = heatmap(figure(pred, target, error_log_scale=True), 2, 0)

    log_error = np.log10(np.abs(target[0] - pred[0]))
    assert limits(panel) == pytest.approx(tuple(np.percentile(log_error, [1, 99])))


def test_a_pair_of_identical_fields_has_a_finite_log_error() -> None:
    pred, _ = a_pair(channels=1)

    panel = heatmap(figure(pred, pred, error_log_scale=True), 2, 0)

    assert np.isfinite(panel.values).all()
    assert panel.scale.vmin < panel.scale.vmax


# --- one dataset, 2-D: the open-loop heatmap, one row per channel --------------------


def test_a_lone_2d_dataset_is_one_heatmap_per_channel() -> None:
    pred, _ = a_pair(channels=3)

    spec = figure(pred)

    assert [len(row) for row in spec.grid] == [1, 1, 1]
    for channel in range(3):
        np.testing.assert_array_equal(heatmap(spec, channel, 0).values, pred[channel].T)


@pytest.mark.parametrize(
    ("symmetric", "expected"),
    [
        pytest.param(False, "viridis", id="default"),
        pytest.param(True, "RdBu_r", id="symmetric"),
    ],
)
def test_a_lone_2d_dataset_is_drawn_with_the_default_or_diverging_map(
    symmetric: bool, expected: str
) -> None:
    pred, _ = a_pair(channels=1)

    spec = figure(pred, symmetric=symmetric)

    assert heatmap(spec, 0, 0).scale.cmap == expected


@pytest.mark.parametrize(
    ("sign", "expected"),
    [
        pytest.param(None, "RdBu_r", id="straddles-zero"),
        pytest.param(1.0, "viridis", id="positive"),
    ],
)
def test_a_lone_2d_dataset_of_unknown_meaning_follows_its_data(
    sign: float | None, expected: str
) -> None:
    pred, _ = a_pair(channels=1)
    values = pred if sign is None else np.abs(pred) + sign

    spec = figure(values)

    assert heatmap(spec, 0, 0).scale.cmap == expected


def test_a_lone_2d_panel_is_titled_with_the_selected_channel_id() -> None:
    pred, _ = a_pair(channels=3)

    spec = figure(pred, channel_indices=[2, 0])

    assert [heatmap(spec, r, 0).title for r in range(2)] == ["lb (ch 2)", "lb (ch 0)"]


def test_a_lone_single_channel_2d_panel_is_titled_with_the_label() -> None:
    pred, _ = a_pair(channels=1)

    assert heatmap(figure(pred), 0, 0).title == "lb"


def test_the_lone_dataset_colour_range_is_its_raw_minimum_and_maximum() -> None:
    pred, _ = a_pair(channels=1)
    pred = with_an_outlier(pred)

    assert limits(heatmap(figure(pred), 0, 0)) == (pred.min(), pred.max())


def test_a_symmetric_lone_dataset_is_ranged_by_its_largest_magnitude() -> None:
    pred, _ = a_pair(channels=1)
    pred = with_an_outlier(pred)
    pred[0, 1, 1] = -2.0e3

    assert limits(heatmap(figure(pred, symmetric=True), 0, 0)) == (-2.0e3, 2.0e3)


def test_a_constant_lone_dataset_gets_a_range_of_plus_minus_1e_12() -> None:
    panel = heatmap(figure(np.full((1, NX, NY), 5.0)), 0, 0)

    assert limits(panel) == pytest.approx((5.0 - 1e-12, 5.0 + 1e-12), abs=1e-14)


def test_the_same_field_is_ranged_differently_as_a_pair_and_as_a_lone_dataset() -> None:
    pred = with_an_outlier(np.random.default_rng(4).standard_normal((1, 10, 10)))

    in_a_pair = limits(heatmap(figure(pred, pred), 0, 0))
    alone = limits(heatmap(figure(pred), 0, 0))

    assert alone[1] == pred.max()
    assert in_a_pair[1] < alone[1]


def test_three_datasets_are_refused() -> None:
    pred, target = a_pair(channels=1)

    with pytest.raises(ValueError, match="one or two datasets"):
        figure(pred, target, pred)


def test_datasets_of_different_shapes_are_refused() -> None:
    pred, _ = a_pair(channels=1)

    with pytest.raises(ValueError, match="differ in shape"):
        figure(pred, pred[:, :2])


def test_a_dataset_without_a_spatial_axis_is_refused() -> None:
    with pytest.raises(ValueError, match="spatial axis"):
        figure(np.array([42.0]), line_out=[1, 0])


def test_a_line_out_of_1d_data_is_refused() -> None:
    pred, _ = a_line_pair(channels=1)

    with pytest.raises(ValueError, match="0 spatial axes"):
        figure(pred, line_out=[0, 1])


# --- 1-D data and line-outs: one panel per channel, a line per dataset ---------------


def test_a_1d_figure_is_one_panel_per_channel_with_a_prediction_and_a_target_line() -> (
    None
):
    pred, target = a_line_pair(channels=2)

    spec = figure(pred, target)

    assert len(spec.grid) == 2
    for channel in range(2):
        panel = line(spec, channel)
        predicted, measured = panel.series
        np.testing.assert_array_equal(panel.x, np.arange(8))
        np.testing.assert_array_equal(predicted.values, pred[channel])
        np.testing.assert_array_equal(measured.values, target[channel])
        assert (predicted.label, predicted.color, predicted.alpha) == (
            "Prediction",
            "blue",
            1.0,
        )
        assert (measured.label, measured.color, measured.alpha) == (
            "Target",
            "black",
            0.5,
        )


def test_a_1d_y_range_is_the_data_range_of_both_lines_padded_by_5_percent() -> None:
    pred, target = a_line_pair(channels=1)

    panel = line(figure(pred, target, symmetric=False), 0)

    low, high = min(pred.min(), target.min()), max(pred.max(), target.max())
    pad = 0.05 * (high - low)
    assert panel.y_lim == pytest.approx((low - pad, high + pad))


def test_a_symmetric_1d_y_range_is_centred_on_zero() -> None:
    pred, target = a_line_pair(channels=1)

    panel = line(figure(pred, target, symmetric=True), 0)

    bound = 1.1 * max(np.abs(pred).max(), np.abs(target).max())
    assert panel.y_lim == pytest.approx((-bound, bound))


def test_a_1d_y_range_of_unknown_meaning_is_centred_when_its_data_straddle_zero() -> (
    None
):
    pred, target = a_line_pair(channels=1)

    panel = line(figure(pred, target), 0)

    bound = 1.1 * max(np.abs(pred).max(), np.abs(target).max())
    assert panel.y_lim == pytest.approx((-bound, bound))


def test_a_1d_figure_lists_each_dataset_once_in_the_legend() -> None:
    pred, target = a_line_pair(channels=2)

    spec = figure(pred, target)

    assert [(e.label, e.color, e.alpha) for e in spec.legend] == [
        ("Prediction", "blue", 1.0),
        ("Target", "black", 0.5),
    ]


def test_a_lone_1d_dataset_is_one_line_and_one_legend_entry() -> None:
    pred, _ = a_line_pair(channels=1)

    spec = figure(pred)

    assert [s.label for s in line(spec, 0).series] == ["Prediction"]
    assert [e.label for e in spec.legend] == ["Prediction"]


def test_1d_panels_are_titled_with_the_selected_channel_id() -> None:
    pred, target = a_line_pair(channels=2)

    spec = figure(pred, target, channel_indices=[1, 0])

    assert [line(spec, r).title for r in range(2)] == ["lb (ch 1)", "lb (ch 0)"]


@pytest.mark.parametrize(
    ("line_out", "pick"),
    [
        pytest.param([0, 2], lambda a: a[:, 2, :], id="fix-first-axis"),
        pytest.param([1, 3], lambda a: a[:, :, 3], id="fix-second-axis"),
    ],
)
def test_a_line_out_of_2d_data_draws_the_slice_as_lines(
    line_out: list[int], pick: Callable[[np.ndarray], np.ndarray]
) -> None:
    pred, target = a_pair(channels=2)

    spec = figure(pred, target, line_out=line_out)

    assert len(spec.grid) == 2
    for channel in range(2):
        predicted, measured = line(spec, channel).series
        np.testing.assert_array_equal(predicted.values, pick(pred)[channel])
        np.testing.assert_array_equal(measured.values, pick(target)[channel])


def test_a_line_out_leaves_the_other_spatial_axis_along_x() -> None:
    arr = np.arange(60).reshape(1, 6, 10).astype(np.float64)

    panel = line(figure(arr, line_out=[1, 3]), 0)

    np.testing.assert_array_equal(
        panel.series[0].values, [3.0, 13.0, 23.0, 33.0, 43.0, 53.0]
    )


# --- shared prep ---------------------------------------------------------------------


def test_a_lattice_tensor_pair_draws_one_column_per_flattened_channel() -> None:
    gmag = np.zeros((2, 3, NX, NY))

    assert len(figure(gmag, gmag).grid[0]) == 6


def test_options_are_immutable_and_refuse_unknown_keywords() -> None:
    options = ComparisonOptions.model_validate({"channel_indices": [1, 2]})

    assert options.channel_indices == (1, 2)
    with pytest.raises(ValidationError):
        options.symmetric = True  # ty: ignore[invalid-assignment]
    with pytest.raises(ValidationError):
        ComparisonOptions.model_validate({"cmap": "viridis"})


def test_a_line_out_is_an_axis_and_an_index() -> None:
    with pytest.raises(ValidationError):
        ComparisonOptions.model_validate({"line_out": [1, 2, 3]})


def test_leading_axes_of_a_lattice_tensor_are_flattened_to_channels() -> None:
    gmag = np.arange(2 * 3 * 4 * 5, dtype=np.float64).reshape(2, 3, 4, 5)

    flat = flatten_non_spatial_axes(gmag)

    assert flat.shape == (6, 4, 5)
    np.testing.assert_array_equal(flat[4], gmag[1, 1])


def test_arrays_up_to_three_axes_are_left_as_given() -> None:
    arr = np.zeros((2, 4, 5))

    assert flatten_non_spatial_axes(arr) is arr
