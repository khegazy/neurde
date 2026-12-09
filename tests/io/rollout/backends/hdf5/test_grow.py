# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/io/rollout/backends/hdf5/grow.py`: growing a real adaptive rollout's time axis.

The file is a 1-D finite-volume rollout written by the production driver, whose datasets
are created expandable. Every test grows a throwaway in-memory copy of it.
"""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pytest
from hypothesis import given, settings
from neurde.io.rollout.backends.hdf5.grow import expand_rollout_time_axis
from neurde.io.rollout.backends.hdf5.trim import trim_rollout_time_axis
from tests.support.rollout_files import (
    in_memory_copy,
    time_axis_length,
    time_series_datasets,
    written_rollout,
)
from tests.support.strategies import step_count_lists, step_counts

STEPS = 6


@pytest.fixture(scope="module")
def sod_rollout(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A 1-D adaptive rollout of ``STEPS`` steps: expandable time-series datasets."""
    return written_rollout(
        "sod/default",
        "case.discretization.spatial.grid=[16]",
        tmp_path=tmp_path_factory.mktemp("sod"),
        steps=STEPS,
    )


def test_growing_extends_every_time_series_dataset_and_nothing_else(
    sod_rollout: Path,
) -> None:
    with in_memory_copy(sod_rollout) as f:
        series = time_series_datasets(f)
        before_geometry = f["geometry/masks/fluid"].shape
        before_ic = f["initial_conditions/observables/density"].shape

        resized = expand_rollout_time_axis(f, 25)

        assert resized == len(series) > 0
        assert {time_axis_length(d) for d in series.values()} == {25}
        assert f["geometry/masks/fluid"].shape == before_geometry
        assert f["initial_conditions/observables/density"].shape == before_ic


@pytest.mark.property
@settings(max_examples=15)
@given(lengths=step_count_lists())
def test_growing_is_idempotent_and_never_shrinks(
    sod_rollout: Path, lengths: list[int]
) -> None:
    with in_memory_copy(sod_rollout) as f:
        series = time_series_datasets(f)
        longest = STEPS
        for length in lengths:
            expand_rollout_time_axis(f, length)
            longest = max(longest, length)
            assert {time_axis_length(d) for d in series.values()} == {longest}
            assert expand_rollout_time_axis(f, length) == 0


@pytest.mark.property
@settings(max_examples=15)
@given(grown=step_counts(minimum=STEPS, maximum=60))
def test_grow_then_trim_is_the_identity_on_every_time_series_dataset(
    sod_rollout: Path, grown: int
) -> None:
    with in_memory_copy(sod_rollout) as f:
        series = time_series_datasets(f)
        before = {name: d[...] for name, d in series.items()}
        fixed = {
            name: f[name][...]
            for name in (
                "geometry/masks/fluid",
                "initial_conditions/observables/density",
            )
        }

        expand_rollout_time_axis(f, grown)
        trim_rollout_time_axis(f, STEPS)

        for name, dataset in series.items():
            assert dataset.shape == before[name].shape
            np.testing.assert_array_equal(dataset[...], before[name])
        for name, values in fixed.items():
            np.testing.assert_array_equal(f[name][...], values)


def test_a_dataset_without_an_unlimited_time_axis_refuses_to_grow(
    tmp_path: Path,
) -> None:
    """A fixed-size rollout (a non-adaptive write) cannot be grown."""
    path = written_rollout(
        "testing/minimal",
        "case.discretization.spatial.grid=[4,4]",
        tmp_path=tmp_path,
        steps=3,
    )
    with h5py.File(path, "r+") as f:
        with pytest.raises(RuntimeError, match="not resizable"):
            expand_rollout_time_axis(f, 10)
