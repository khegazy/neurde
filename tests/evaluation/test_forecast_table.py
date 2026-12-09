# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""`neurde.evaluation.forecast_table.forecast_table`: a forecast as tracker rows."""

from __future__ import annotations

import numpy as np
import pytest
from neurde.evaluation.forecast_table import forecast_table
from neurde.io.rollout.forecast_arrays import ForecastSeries

HORIZONS = [1, 10, 100]


def _frame(value: float) -> np.ndarray:
    """A ``(C=1, X=4)`` frame at *value*."""
    return np.full((1, 4), value)


def test_a_row_per_horizon_has_the_error_and_the_range_of_each_observable() -> None:
    series = {
        "density": ForecastSeries(
            pred=[_frame(1.0), _frame(2.0), _frame(3.0)],
            target=[_frame(1.0), _frame(1.0), _frame(2.0)],
        )
    }

    columns, rows = forecast_table(series, HORIZONS, {})

    assert columns == ["horizon", "density/rel_l2", "density/min", "density/max"]
    # |2 - 1| / |1| = 1 and |3 - 2| / |2| = 1/2 over the same four cells.
    assert rows == [[1, 0.0, 1.0, 1.0], [10, 1.0, 2.0, 2.0], [100, 0.5, 3.0, 3.0]]


def test_a_horizon_the_dataset_does_not_reach_has_no_error_but_keeps_its_range() -> (
    None
):
    series = {
        "temperature": ForecastSeries(
            pred=[_frame(0.2), _frame(0.3)], target=[_frame(0.2), None]
        )
    }

    columns, rows = forecast_table(series, [1, 1000], {})

    assert columns == [
        "horizon",
        "temperature/rel_l2",
        "temperature/min",
        "temperature/max",
    ]
    assert rows == [[1, 0.0, 0.2, 0.2], [1000, None, 0.3, 0.3]]


def test_an_open_loop_forecast_has_no_error_column() -> None:
    series = {"density": ForecastSeries(pred=[_frame(1.0)], target=[None])}

    columns, _ = forecast_table(series, [1], {})

    assert columns == ["horizon", "density/min", "density/max"]


def test_a_value_that_is_not_finite_is_an_empty_cell() -> None:
    blown = np.array([[1.0, np.inf, 3.0, 4.0]])
    series = {"density": ForecastSeries(pred=[blown], target=[_frame(1.0)])}

    _, rows = forecast_table(series, [1], {})

    assert rows == [[1, None, 1.0, None]]


def test_the_range_is_over_every_component_of_a_vector_observable() -> None:
    velocity = np.array([[0.0, -0.5], [0.25, 0.1]])  # (C=2, X=2)
    series = {"velocity": ForecastSeries(pred=[velocity], target=[None])}

    _, rows = forecast_table(series, [1], {})

    assert rows == [[1, -0.5, 0.25]]


def test_each_named_diagnostic_adds_its_predicted_and_target_values() -> None:
    series = {"density": ForecastSeries(pred=[_frame(1.0)] * 2, target=[None] * 2)}
    diagnostics = {
        "kinetic_energy": {
            "pred": np.array([0.5, 0.75]),
            "target": np.array([0.5, np.nan]),
        }
    }

    columns, rows = forecast_table(series, [1, 10], diagnostics)

    assert columns[-2:] == ["kinetic_energy/pred", "kinetic_energy/target"]
    assert [row[-2:] for row in rows] == [[0.5, 0.5], [0.75, None]]


@pytest.mark.parametrize("n_variables", [1, 3])
def test_every_row_is_as_long_as_the_columns(n_variables: int) -> None:
    series = {
        f"v{k}": ForecastSeries(pred=[_frame(1.0)] * 2, target=[_frame(1.0)] * 2)
        for k in range(n_variables)
    }

    columns, rows = forecast_table(series, [1, 10], {})

    assert len(columns) == 1 + 3 * n_variables
    assert all(len(row) == len(columns) for row in rows)
