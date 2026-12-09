# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""`neurde/io/rollout/marginals.py`: marginal statistics of a rollout's observables."""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
from neurde.io.rollout import compute_rollout_marginal_stats, load_observable_series
from neurde.io.rollout.marginals import compute_field_marginals
from tests.support.rollout_files import written_rollout

GRID = "case.discretization.spatial.grid=[4,4]"


def test_an_observable_series_is_the_file_dataset_and_can_be_truncated(
    tmp_path: Path,
) -> None:
    path = written_rollout("testing/minimal", GRID, tmp_path=tmp_path, steps=12)

    density = load_observable_series(path, "density")
    truncated = load_observable_series(path, "density", max_time_steps=5)

    with h5py.File(path, "r") as f:
        np.testing.assert_array_equal(density, f["observables/density"][...])
    assert density.shape == (1, 1, 12, 4, 4)
    assert truncated.shape == (1, 1, 5, 4, 4)


def test_marginal_statistics_summarize_each_requested_field_over_the_kept_steps(
    tmp_path: Path,
) -> None:
    path = written_rollout("testing/minimal", GRID, tmp_path=tmp_path, steps=12)

    stats = compute_rollout_marginal_stats(
        path, fields=("density", "velocity"), max_time_steps=8
    )

    assert stats["source"].endswith("rollout.h5")
    assert stats["fields"]["density"]["count"] == 8 * 16
    assert "magnitude" in stats["fields"]["velocity"]


def test_compute_field_marginals_reports_percentiles():
    values = np.random.default_rng(0).normal(loc=1.0, scale=0.1, size=(1000,))
    stats = compute_field_marginals(values)
    assert stats["count"] == 1000
    assert stats["min"] < stats["p50"] < stats["max"]
    assert stats["p01"] <= stats["p05"] <= stats["p95"] <= stats["p99"]


def test_compute_field_marginals_vector_components():
    velocity = np.random.default_rng(1).normal(size=(1, 2, 8, 4, 4))
    stats = compute_field_marginals(velocity, component_axis=1)
    assert "component_0" in stats
    assert "component_1" in stats
    assert "magnitude" in stats


def test_each_percentile_key_holds_the_percentile_it_names():
    values = np.random.default_rng(2).normal(size=(500,))
    stats = compute_field_marginals(values)
    for key, q in (("p01", 1), ("p05", 5), ("p50", 50), ("p95", 95), ("p99", 99)):
        assert stats[key] == np.percentile(values, q)
