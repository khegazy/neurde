# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The arrays of a forecast file: predictions and targets at each horizon.

The evaluation code and the forecast figures import it. It builds the arrays only.
:func:`neurde.io.rollout.write_paired_forecast_file` persists them.

A forecast is recorded at ``record_steps``, the horizons that the model call receives.
Each variable has a prediction frame for each horizon. It also has a target frame where
the dataset reaches the horizon. A horizon past the dataset (open loop) has no target,
and the stored target series is NaN there.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import torch

from neurde.fields.constants import TIME_KEYS
from neurde.io.rollout.layout import (
    paired_disk_path,
    stack_field_time_series,
    time_disk_path,
)

type Predictions = Mapping[str, torch.Tensor]
type Targets = Mapping[int, Mapping[str, torch.Tensor]]


@dataclass(frozen=True)
class ForecastSeries:
    """
    One variable at each recorded horizon.

    Args:
        pred: The prediction frames, one for each horizon, each ``(C, *grid)``.
        target: The target frames, one for each horizon, each ``(C, *grid)``. An entry
            is `None` where the horizon has no ground truth for the variable.
    """

    pred: list[np.ndarray]
    target: list[np.ndarray | None]


def _prediction_frame(pred: Predictions, variable: str, index: int) -> np.ndarray:
    tensor = pred[variable]
    if tensor.ndim > 2:
        return tensor[0, :, index].cpu().numpy()
    if tensor.ndim == 2:
        return tensor[0, index].cpu().numpy()
    return tensor[index].cpu().numpy()


def _target_frame(targets: Targets, step: int, variable: str) -> np.ndarray | None:
    step_targets = targets.get(step)
    if not step_targets or variable not in step_targets:
        return None
    return step_targets[variable][0, :, 0].cpu().numpy()


def forecast_series(
    pred: Predictions, targets: Targets, record_steps: Sequence[int]
) -> dict[str, ForecastSeries]:
    """
    Build the series of every variable of the forecast, time keys apart.

    The variables are the ones of the target when any horizon has ground truth.
    Otherwise they are the ones of the prediction.

    Args:
        pred: The prediction by variable name. A field has shape ``(B, C, T, *grid)``.
        targets: The target by horizon and then by variable name. A step has the shape
            ``(B, C, 1, *grid)``.
        record_steps: The recorded horizons.

    Returns:
        The series of each variable.
    """
    names = next(
        (
            list(step_targets)
            for step in record_steps
            if (step_targets := targets.get(step))
        ),
        list(pred),
    )
    return {
        name: ForecastSeries(
            pred=[_prediction_frame(pred, name, i) for i in range(len(record_steps))],
            target=[_target_frame(targets, step, name) for step in record_steps],
        )
        for name in names
        if name not in TIME_KEYS
    }


def series_arrays(
    series: Mapping[str, ForecastSeries], *, source: str
) -> dict[str, np.ndarray]:
    """
    Build the paired leaves of a series as ``<source group>/<variable>/pred|target``.

    Each leaf has shape ``(1, C, T, *grid)``. The target leaf is left out when every
    horizon is open loop. A horizon without a target is NaN in a target leaf that
    exists.

    Args:
        series: The series by variable name.
        source: The name of the source dict, such as ``observables``.

    Returns:
        The arrays by disk path.
    """
    arrays: dict[str, np.ndarray] = {}
    for variable, frames in series.items():
        arrays[paired_disk_path(source, variable, "pred")] = stack_field_time_series(
            frames.pred
        )
        if any(frame is not None for frame in frames.target):
            arrays[paired_disk_path(source, variable, "target")] = (
                stack_field_time_series(
                    [
                        np.full(np.shape(pred), np.nan) if target is None else target
                        for pred, target in zip(frames.pred, frames.target, strict=True)
                    ]
                )
            )
    return arrays


def time_arrays(
    pred: Predictions, targets: Targets, record_steps: Sequence[int]
) -> dict[str, np.ndarray]:
    """
    Build the time axes that the leaves of a forecast share.

    The arrays are stored once under ``time/``. ``time_index`` holds the horizons. Each
    other time key holds the clock of the prediction at each horizon, or the clock of
    the target when the prediction lacks it.

    Args:
        pred: The prediction by variable name.
        targets: The target by horizon and then by variable name.
        record_steps: The recorded horizons.

    Returns:
        The arrays by disk path. ``time_index`` is ``int64`` and the clocks are
        ``float64``.
    """
    arrays = {time_disk_path("time_index"): np.asarray(record_steps, dtype=np.int64)}
    for key in sorted(TIME_KEYS - {"time_index"}):
        if key not in pred and not any(
            key in (targets.get(s) or {}) for s in record_steps
        ):
            continue
        clock = []
        for index, step in enumerate(record_steps):
            if key in pred:
                frame = _prediction_frame(pred, key, index)
            elif key in (targets.get(step) or {}):
                frame = targets[step][key][0, :, 0].cpu().numpy()
            else:
                frame = np.asarray([float(step)])
            flat = np.asarray(frame).reshape(-1)
            clock.append(float(flat[0]) if flat.size else float("nan"))
        arrays[time_disk_path(key)] = np.asarray(clock, dtype=np.float64)
    return arrays
