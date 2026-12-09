# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Marginal statistics over the observables of a grouped rollout.

`compute_rollout_marginal_stats` loads the observables from a rollout file and
summarizes the marginal distribution of each field. `compute_field_marginals` does the
summary of one array.

The statistics run on arrays that the reader has already loaded, so the file sits beside
the reader and not in it. `scripts/calibrate_synthetic_sampling.py` calls it through the
`neurde.io.rollout` re-export.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from neurde.fields.constants import VECTOR_OBSERVABLES
from neurde.io.rollout.read import load_observable_series

_DEFAULT_FIELDS = ("density", "velocity", "temperature")
_PERCENTILES = {"p01": 1.0, "p05": 5.0, "p50": 50.0, "p95": 95.0, "p99": 99.0}


def _vector_component_axis(values: np.ndarray) -> int:
    # Grouped layout: (sim, channel, time, *spatial) → channel axis 1.
    if values.ndim >= 2 and values.shape[1] <= 3:
        return 1
    return -1


def compute_rollout_marginal_stats(
    path: Path,
    *,
    fields: tuple[str, ...] = _DEFAULT_FIELDS,
    max_time_steps: int | None = None,
) -> dict[str, Any]:
    """
    Load the observables from a rollout file and summarize each field.

    A field in ``VECTOR_OBSERVABLES`` gets per-component statistics and a magnitude.

    Args:
        path: The rollout file.
        fields: The observables to summarize.
        max_time_steps: The number of time slots to load. `None` loads all of them.

    Returns:
        A dict with ``source`` (the path as text) and ``fields`` (the statistics by
        field).
    """
    stats: dict[str, Any] = {"source": str(path), "fields": {}}
    for field in fields:
        values = load_observable_series(path, field, max_time_steps=max_time_steps)
        if field in VECTOR_OBSERVABLES and values.ndim >= 2:
            stats["fields"][field] = compute_field_marginals(
                values, component_axis=_vector_component_axis(values)
            )
        else:
            stats["fields"][field] = compute_field_marginals(values)
    return stats


def compute_field_marginals(
    values: np.ndarray,
    *,
    component_axis: int | None = None,
) -> dict[str, Any]:
    """
    Summarize a scalar field or the components of a vector field.

    For a vector field, pass *component_axis*. It is typically 1 for grouped rollout
    arrays shaped ``(sim, channel, time, *spatial)``. The result then has the statistics
    of each component and a ``magnitude`` entry.

    The keys ``p01``, ``p05``, ``p50``, ``p95`` and ``p99`` hold the percentiles 1, 5,
    50, 95 and 99.

    Args:
        values: The array to summarize.
        component_axis: The axis that holds the vector components. `None` treats the
            array as a scalar field.

    Returns:
        The ``count``, ``min``, ``max``, ``mean``, ``std`` and the percentiles of the
        finite values. With *component_axis*, the statistics of each ``component_<i>``
        and of the ``magnitude``.

    Raises:
        ValueError: If the array has no finite value.
    """
    if component_axis is not None:
        stats: dict[str, Any] = {}
        for idx in range(values.shape[component_axis]):
            component = np.take(values, idx, axis=component_axis)
            stats[f"component_{idx}"] = compute_field_marginals(component)
        magnitude = np.linalg.norm(values, axis=component_axis)
        stats["magnitude"] = compute_field_marginals(magnitude)
        return stats

    flat = np.asarray(values, dtype=np.float64).reshape(-1)
    flat = flat[np.isfinite(flat)]
    if flat.size == 0:
        raise ValueError("No finite values available for marginal statistics.")
    pct = np.percentile(flat, list(_PERCENTILES.values()))
    return {
        "count": flat.size,
        "min": float(np.min(flat)),
        "max": float(np.max(flat)),
        "mean": float(np.mean(flat)),
        "std": float(np.std(flat)),
        **{key: float(value) for key, value in zip(_PERCENTILES, pct, strict=True)},
    }
