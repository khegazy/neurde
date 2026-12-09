# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`run_eval` in forecast mode: what it sends the experiment tracker.

A real simulation writes the dataset, a numerical eval rolls out from the saved state
(nothing to load), and the tracker is `RecordingTracker`: the table a start leaves in
W&B / MLflow is read back from it.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pytest
from neurde.evaluation.eval_context import (
    build_eval_context,
    comparison_options,
    drawn_horizons,
    run_eval,
)
from neurde.logging import NeurdeProcessLog
from tests.support.cases import compose_case
from tests.support.externals import RecordingTracker
from tests.support.rollout_files import written_rollout


def test_a_forecast_eval_reports_each_start_as_a_table_of_its_horizons(
    tmp_path: Path,
) -> None:
    written_rollout("testing/minimal", tmp_path=tmp_path, steps=40)
    run_cfg = compose_case(
        "testing/minimal",
        [
            f"paths.data_root={tmp_path}",
            f"paths.run_dir={tmp_path / 'eval'}",
            "task.eval.training_eval=null",
            "task.eval.forecast.times=[{start:[5],pred_lengths:[1,5,10,20]}]",
            "task.eval.forecast.diagnostics=[kinetic_energy]",
        ],
        task="eval_solver",
    )
    tracker = RecordingTracker()

    run_eval(build_eval_context(run_cfg), tracker=tracker)

    columns, rows = tracker.tables["forecast/t0-5"]
    assert columns[:4] == ["horizon", "density/rel_l2", "density/min", "density/max"]
    assert columns[-2:] == ["kinetic_energy/pred", "kinetic_energy/target"]
    assert [row[0] for row in rows] == [1, 5, 10, 20]
    assert all(len(row) == len(columns) for row in rows)
    assert tracker.run_scalars == {
        "forecast/t0-5/accepted_steps": 20,
        "forecast/t0-5/horizons_requested": 4,
        "forecast/t0-5/horizons_reached": 4,
    }


def test_a_forecast_plot_horizon_that_is_not_a_forecast_horizon_is_named_in_a_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    written_rollout("testing/minimal", tmp_path=tmp_path, steps=40)
    run_cfg = compose_case(
        "testing/minimal",
        [
            f"paths.data_root={tmp_path}",
            f"paths.run_dir={tmp_path / 'eval'}",
            "task.eval.training_eval=null",
            "task.eval.forecast.times=[{start:[5],pred_lengths:[1,5]}]",
            "plots.forecast.pred_lengths=[5,7]",
        ],
        task="eval_solver",
    )

    with caplog.at_level(logging.WARNING):
        run_eval(build_eval_context(run_cfg), tracker=RecordingTracker())

    assert any(
        "[7] are not forecast horizons [1, 5]" in message for message in caplog.messages
    )


def test_forecast_plot_horizons_that_are_all_missing_are_refused_with_both_lists(
    tmp_path: Path,
) -> None:
    written_rollout("testing/minimal", tmp_path=tmp_path, steps=40)
    run_cfg = compose_case(
        "testing/minimal",
        [
            f"paths.data_root={tmp_path}",
            f"paths.run_dir={tmp_path / 'eval'}",
            "task.eval.training_eval=null",
            "task.eval.forecast.times=[{start:[5],pred_lengths:[1,5]}]",
            "plots.forecast.pred_lengths=[7,9]",
        ],
        task="eval_solver",
    )

    with pytest.raises(ValueError, match=r"\[7, 9\].*t0=5.*\[1, 5\]"):
        run_eval(build_eval_context(run_cfg), tracker=RecordingTracker())


def forecast_figures(tmp_path: Path, overrides: list[str]) -> list[Path]:
    """Run a forecast eval with ``overrides`` and return the figures it writes."""
    written_rollout("testing/minimal", tmp_path=tmp_path, steps=40)
    run_cfg = compose_case(
        "testing/minimal",
        [
            f"paths.data_root={tmp_path}",
            f"paths.run_dir={tmp_path / 'eval'}",
            "task.eval.training_eval=null",
            "task.eval.forecast.times=[{start:[5],pred_lengths:[1,5]}]",
            *overrides,
        ],
        task="eval_solver",
    )
    run_eval(build_eval_context(run_cfg), tracker=RecordingTracker())
    return sorted((tmp_path / "eval").rglob("forecast_*_t0-5_dt-*.png"))


def test_a_forecast_eval_without_a_plots_forecast_block_draws_no_figures(
    tmp_path: Path,
) -> None:
    assert forecast_figures(tmp_path, []) == []
    assert list((tmp_path / "eval").rglob("forecast_t0-5.*"))


def test_a_forecast_eval_with_an_empty_plots_forecast_block_draws_every_horizon(
    tmp_path: Path,
) -> None:
    figures = forecast_figures(tmp_path, ["+plots.forecast={}"])

    assert {path.stem.rsplit("dt-", 1)[1] for path in figures} == {"1", "5"}


def test_a_rollout_that_stopped_before_every_plotted_horizon_warns_and_draws_what_it_reached(
    caplog: pytest.LogCaptureFixture,
) -> None:
    logger = NeurdeProcessLog("forecast-horizons")

    with caplog.at_level(logging.WARNING):
        drawn = drawn_horizons([20, 50], [1, 5], start_idx=5, logger=logger)

    assert drawn == [1, 5]
    assert any(
        "t0=5" in message and "[20, 50]" in message and "[1, 5]" in message
        for message in caplog.messages
    )


def test_a_rollout_that_reached_a_plotted_horizon_draws_only_the_plotted_ones_it_reached(
    caplog: pytest.LogCaptureFixture,
) -> None:
    logger = NeurdeProcessLog("forecast-horizons")

    with caplog.at_level(logging.WARNING):
        drawn = drawn_horizons([5, 50], [1, 5], start_idx=5, logger=logger)

    assert drawn == [5]
    assert not caplog.messages


@pytest.mark.parametrize("log_scale", [False, True])
def test_the_pointwise_and_the_forecast_figures_read_the_one_error_scale(
    tmp_path: Path, log_scale: bool
) -> None:
    run_cfg = compose_case(
        "testing/minimal",
        [
            f"paths.run_dir={tmp_path / 'eval'}",
            f"+plots.error_log_scale={str(log_scale).lower()}",
        ],
        task="eval_solver",
    )

    assert comparison_options(run_cfg).error_log_scale is log_scale
