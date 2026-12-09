# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The figure output model: `neurde.config.components.plots.FigureOutputConfig`."""

from __future__ import annotations

from pathlib import Path

import pytest
from neurde.config.components.plots import (
    FigureFormat,
    FigureOutputConfig,
    PlotForecastConfig,
    PlotsConfig,
    PlotTrainingConfig,
    RolloutPlotsConfig,
)
from pydantic import ValidationError


def test_figures_are_png_at_150_dpi_unless_said_otherwise() -> None:
    output = FigureOutputConfig()

    assert (output.format, output.dpi) == ("png", 150)


@pytest.mark.parametrize("fmt", ["png", "jpg", "svg", "pdf"])
def test_a_figure_path_is_the_stem_with_the_format_as_its_suffix(
    fmt: FigureFormat, tmp_path: Path
) -> None:
    path = FigureOutputConfig(format=fmt).path(tmp_path, "forecast_density")

    assert path == tmp_path / f"forecast_density.{fmt}"


@pytest.mark.parametrize("fmt", ["gif", "jpeg", "PNG", "eps", ""])
def test_a_format_that_is_not_offered_is_refused(fmt: str) -> None:
    with pytest.raises(ValidationError, match="format"):
        FigureOutputConfig.model_validate({"format": fmt})


@pytest.mark.parametrize("dpi", [0, -72])
def test_a_resolution_that_is_not_positive_is_refused(dpi: int) -> None:
    with pytest.raises(ValidationError, match="dpi"):
        FigureOutputConfig(dpi=dpi)


def test_an_unknown_output_setting_is_refused() -> None:
    with pytest.raises(ValidationError, match="quality"):
        FigureOutputConfig.model_validate({"quality": 90})


def test_the_pipeline_plots_and_the_rollout_plots_share_one_output_model() -> None:
    assert (
        PlotsConfig.model_fields["output"].annotation
        is RolloutPlotsConfig.model_fields["output"].annotation
        is FigureOutputConfig
    )


def test_a_training_line_out_is_an_axis_and_an_index() -> None:
    config = PlotTrainingConfig.model_validate({"line_out": [1, 4]})

    assert config.line_out == (1, 4)


@pytest.mark.parametrize("line_out", [[1], [1, 2, 3]])
def test_a_training_line_out_of_another_length_is_refused_when_the_config_loads(
    line_out: list[int],
) -> None:
    with pytest.raises(ValidationError, match="line_out"):
        PlotTrainingConfig.model_validate({"line_out": line_out})


def test_the_error_scale_is_a_setting_of_the_plots_not_of_the_forecast() -> None:
    """The pointwise eval draws the same figure, so the forecast block lacks it."""
    assert PlotsConfig(error_log_scale=True).error_log_scale
    assert not PlotsConfig().error_log_scale
    assert "error_log_scale" not in PlotForecastConfig.model_fields
    with pytest.raises(ValidationError, match="error_log_scale"):
        PlotForecastConfig.model_validate({"error_log_scale": True})
