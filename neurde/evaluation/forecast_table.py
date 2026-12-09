# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
A forecast as the rows of a tracker table, one row for each recorded horizon.

The columns are the horizon. Then each observable has the relative L2 error against the
target at that horizon, where the dataset reaches it, and the range of the prediction.
Then each diagnostic that the eval computed has its predicted and its target value. The
range shows a rollout that leaves the physical envelope before it goes non-finite. An
example is a temperature above the hottest state of the case, or a velocity that the
reference never reaches. A value that does not exist or is not finite is an empty cell.

``neurde.evaluation.eval_context`` calls it to log each forecast to the tracker. The file
is separate from that module because it is a function of arrays alone: it touches no
tracker, no file and no model.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import numpy as np
import torch

from neurde.evaluation.norms import relative_l2_error
from neurde.io.rollout.forecast_arrays import ForecastSeries
from neurde.logging.trackers.base import TableCell


def _finite_or_none(value: float | np.floating) -> float | None:
    """Return ``value`` as a float, ``None`` where it is NaN or infinite."""
    value = float(value)
    return value if math.isfinite(value) else None


def forecast_table(
    series: Mapping[str, ForecastSeries],
    record_steps: Sequence[int],
    diagnostics: Mapping[str, Mapping[str, np.ndarray]],
) -> tuple[list[str], list[list[TableCell]]]:
    """
    Build the columns and the rows of a forecast table.

    The columns are ``horizon``, then ``<name>/rel_l2`` for each observable that has a
    target at any horizon. Next come ``<name>/min`` and ``<name>/max`` for each
    observable. ``<name>/pred`` and ``<name>/target`` for each diagnostic close the
    list. A variable with no target at any horizon, as in an open-loop forecast, has no
    error column.

    Args:
        series: The observables of the forecast, each with one ``(C, *grid)`` frame for
            each horizon (:func:`neurde.io.rollout.forecast_arrays.forecast_series`).
        record_steps: The horizons that the rollout recorded, one for each frame.
        diagnostics: ``{name: {"pred": [horizons], "target": [horizons]}}``, from
            :func:`neurde.diagnostics.diagnostics.compute_for_forecast`. Empty when the
            eval named none.

    Returns:
        A tuple ``(columns, rows)``. ``columns`` holds the column names. ``rows`` holds
        one list of cells for each horizon. A cell is ``None`` when it does not exist or
        is not finite.
    """
    # A variable with no target at any horizon (an open-loop forecast) has no error.
    scored = {
        name: any(target is not None for target in frames.target)
        for name, frames in series.items()
    }
    columns = ["horizon"]
    for name, has_target in scored.items():
        if has_target:
            columns.append(f"{name}/rel_l2")
        columns += [f"{name}/min", f"{name}/max"]
    for name in diagnostics:
        columns += [f"{name}/pred", f"{name}/target"]

    rows: list[list[TableCell]] = []
    for index, step in enumerate(record_steps):
        row: list[TableCell] = [step]
        for name, frames in series.items():
            pred, target = frames.pred[index], frames.target[index]
            if scored[name]:
                row.append(
                    None
                    if target is None
                    else _finite_or_none(
                        relative_l2_error(
                            torch.from_numpy(pred), torch.from_numpy(target)
                        ).item()
                    )
                )
            row += [_finite_or_none(pred.min()), _finite_or_none(pred.max())]
        for sides in diagnostics.values():
            row += [
                _finite_or_none(sides["pred"][index]),
                _finite_or_none(sides["target"][index]),
            ]
        rows.append(row)
    return columns, rows
