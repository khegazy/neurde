# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/io/rollout/backends/adios2/grouped.py`: reading a grouped ``.bp`` rollout.

The stream is a real one: the production driver wrote it with ``io.backend=adios2``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from neurde.io.rollout.attrs import (
    CHARACTERISTIC_SCALES_ATTR,
    UNITS_ATTR,
)
from neurde.io.rollout.backends.adios2.grouped import load_bp_rollout
from tests.support.rollout_files import written_rollout

STEPS = 3


@pytest.fixture(scope="module")
def bp_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return written_rollout(
        "testing/minimal",
        "case.discretization.spatial.grid=[4,4]",
        tmp_path=tmp_path_factory.mktemp("bp"),
        steps=STEPS,
        backend="adios2",
    )


def test_a_bp_rollout_materializes_one_slot_per_step_and_keeps_the_initial_condition_apart(
    bp_path: Path,
) -> None:
    """BP step 0 is the initial condition, which is no frame: the time axis is the steps
    1..n (as in an HDF5 file), and the initial condition is under its own group with
    the shapes an HDF5 file gives it."""
    loaded = load_bp_rollout(bp_path)

    assert loaded["observables/density"][:].shape == (1, 1, STEPS, 4, 4)
    np.testing.assert_array_equal(loaded["time/time_index"][:], np.arange(1, STEPS + 1))
    assert loaded["mesoscopic/dists/F"][:].shape == (1, 9, STEPS, 4, 4)
    assert loaded["initial_conditions/observables/density"][:].shape == (1, 1, 1, 4, 4)
    assert loaded["initial_conditions/mesoscopic/dists/F"][:].shape == (1, 9, 1, 4, 4)
    assert loaded["initial_conditions/time/time_index"][:].shape == (1,)
    np.testing.assert_array_equal(loaded["initial_conditions/time/time_index"][:], [0])


def test_a_bp_rollout_carries_its_file_attributes(bp_path: Path) -> None:
    loaded = load_bp_rollout(bp_path)

    assert UNITS_ATTR in loaded.attrs
    assert CHARACTERISTIC_SCALES_ATTR in loaded.attrs


def test_a_bp_rollout_of_one_step_still_has_a_time_axis(tmp_path: Path) -> None:
    """A bulk export is one step holding its whole axis; a stream of frames is not, even
    when it holds a single frame."""
    path = written_rollout(
        "testing/minimal",
        "case.discretization.spatial.grid=[4,4]",
        tmp_path=tmp_path,
        steps=1,
        backend="adios2",
    )

    loaded = load_bp_rollout(path)

    assert loaded["observables/density"][:].shape == (1, 1, 1, 4, 4)
    assert loaded["time/time_index"][:].shape == (1,)
