# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""`neurde/io/rollout/backends/hdf5/trim.py`: trimming a real rollout's unused time
slots."""

from __future__ import annotations

from pathlib import Path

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
from tests.support.strategies import step_counts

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


@pytest.mark.property
@settings(max_examples=15)
@given(keep=step_counts(maximum=STEPS - 1))
def test_trimming_shortens_every_expandable_dataset_in_place_and_is_idempotent(
    sod_rollout: Path, keep: int
) -> None:
    with in_memory_copy(sod_rollout) as f:
        series = time_series_datasets(f)
        before = {name: d[...] for name, d in series.items()}

        assert trim_rollout_time_axis(f, keep) == len(series)

        assert {time_axis_length(d) for d in series.values()} == {keep}
        for name, dataset in series.items():
            np.testing.assert_array_equal(
                dataset[...], np.take(before[name], range(keep), axis=_axis(dataset))
            )
        assert trim_rollout_time_axis(f, keep) == 0


@pytest.mark.property
@settings(max_examples=15)
@given(
    keep=step_counts(maximum=STEPS),
    regrown=step_counts(minimum=STEPS, maximum=30),
)
def test_growing_a_trimmed_rollout_restores_its_length(
    sod_rollout: Path, keep: int, regrown: int
) -> None:
    with in_memory_copy(sod_rollout) as f:
        series = time_series_datasets(f)
        trim_rollout_time_axis(f, keep)
        expand_rollout_time_axis(f, regrown)
        assert {time_axis_length(d) for d in series.values()} == {regrown}


def test_trim_leaves_a_fixed_size_rollout_untouched(tmp_path: Path) -> None:
    """Only expandable axes are trimmed; a fixed-size file keeps every slot."""
    path = written_rollout(
        "testing/minimal",
        "case.discretization.spatial.grid=[4,4]",
        tmp_path=tmp_path,
        steps=5,
    )
    with in_memory_copy(path) as f:
        series = time_series_datasets(f)

        assert trim_rollout_time_axis(f, 3) == 0

        assert {time_axis_length(d) for d in series.values()} == {5}
        assert f["initial_conditions/observables/density"].shape[2] == 1


def _axis(dataset: object) -> int:
    from h5py import Dataset

    assert isinstance(dataset, Dataset)
    return 0 if dataset.ndim == 1 else 2
