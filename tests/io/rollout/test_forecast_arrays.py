# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""`neurde/io/rollout/forecast_arrays.py`: the paired arrays of a forecast file, with NaN
where an open-loop horizon has no ground truth."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from neurde.io.rollout.forecast_arrays import (
    forecast_series,
    series_arrays,
    time_arrays,
)

PRED = {
    "density": torch.zeros(1, 1, 2, 4, 4),
    "velocity": torch.zeros(1, 2, 2, 4, 4),
}
"""Predictions at two horizons, laid out ``(B, C, n_steps, *spatial)``."""

STEPS = [1, 10]


def _arrays(
    pred: dict[str, torch.Tensor], targets: dict[int, dict[str, torch.Tensor]]
) -> dict[str, np.ndarray]:
    return series_arrays(forecast_series(pred, targets, STEPS), source="observables")


def test_an_open_loop_horizon_has_nan_where_its_target_would_be() -> None:
    """Horizon 1 has ground truth, horizon 10 is past the eval rollout: the stored
    target series is the truth, then NaN."""
    targets = {
        1: {
            "density": torch.ones(1, 1, 1, 4, 4),
            "velocity": torch.zeros(1, 2, 1, 4, 4),
        }
    }

    arrays = _arrays(PRED, targets)

    target = arrays["observables/density/target"]
    assert arrays["observables/density/pred"].shape == (1, 1, 2, 4, 4)
    assert target.shape == (1, 1, 2, 4, 4)
    np.testing.assert_allclose(target[:, :, 0], 1.0)
    assert np.isnan(target[:, :, 1]).all()
    assert "observables/velocity/target" in arrays


def test_a_forecast_with_no_ground_truth_stores_only_the_prediction() -> None:
    """With every horizon open-loop the fields come from the prediction's own keys and
    no target dataset is written."""
    arrays = _arrays(PRED, {})

    assert "observables/density/pred" in arrays
    assert "observables/velocity/pred" in arrays
    assert not any(key.endswith("/target") for key in arrays)


def test_a_forecast_names_its_fields_by_the_targets_when_there_are_any() -> None:
    arrays = _arrays(PRED, {1: {"density": torch.ones(1, 1, 1, 4, 4)}})

    assert "observables/density/pred" in arrays
    assert "observables/velocity/pred" not in arrays


def test_a_horizon_that_lacks_a_field_has_nan_for_that_field_only() -> None:
    """A field the ground truth of one horizon does not carry is open loop at that
    horizon; it is not derived from the fields the horizon does carry."""
    targets = {
        1: {
            "density": torch.ones(1, 1, 1, 4, 4),
            "velocity": torch.zeros(1, 2, 1, 4, 4),
        },
        10: {"density": torch.ones(1, 1, 1, 4, 4)},
    }

    arrays = _arrays(PRED, targets)

    assert np.isfinite(arrays["observables/density/target"]).all()
    velocity = arrays["observables/velocity/target"]
    assert np.isfinite(velocity[:, :, 0]).all()
    assert np.isnan(velocity[:, :, 1]).all()


def test_the_time_keys_are_stored_once_as_the_axes_the_fields_share() -> None:
    """``time_index`` is the horizons; a clock the prediction carries is read at each
    horizon, and a time key is no variable of its own."""
    pred = {**PRED, "time": torch.tensor([[[3.0, 12.0]]])}

    series = forecast_series(pred, {}, STEPS)
    times = time_arrays(pred, {}, STEPS)

    assert "time" not in series
    np.testing.assert_array_equal(times["time/time_index"], STEPS)
    np.testing.assert_allclose(times["time/time"], [3.0, 12.0])
    assert set(times) == {"time/time_index", "time/time"}


def test_a_time_key_missing_from_the_prediction_is_read_off_the_target() -> None:
    targets = {
        1: {"time": torch.full((1, 1, 1), 7.0)},
        10: {"time": torch.full((1, 1, 1), 9.0)},
    }

    times = time_arrays(PRED, targets, STEPS)

    np.testing.assert_allclose(times["time/time"], [7.0, 9.0])


@pytest.mark.parametrize("source", ["dists", "observables"])
def test_the_leaves_of_a_forecast_live_under_their_source_group(source: str) -> None:
    arrays = series_arrays(forecast_series(PRED, {}, STEPS), source=source)

    assert set(arrays) == {
        f"{'mesoscopic/dists' if source == 'dists' else source}/{name}/pred"
        for name in PRED
    }
