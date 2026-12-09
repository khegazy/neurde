# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/io/rollout/backends/hdf5/writer.py`: one file across interrupted jobs.

A rollout preempted by Slurm leaves a file and a simulation checkpoint; the next job
reopens that file and writes on from where the checkpoint stops. Every test here is a real
interrupted rollout (`interrupted_rollout`) and a real resume (`resumed_rollout`) of a
weakly compressible case, compared with the same run left uninterrupted.
"""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pytest
import torch
from neurde.io.rollout.attrs import (
    LAST_COMPLETED_STEP_ATTR,
    ROLLOUT_STATUS_ATTR,
)
from tests.support.externals import slurm_unreachable_after
from tests.support.fields import uniform_lbm_fields
from tests.support.recorders import open_recording, recorder_for
from tests.support.rollout_files import (
    interrupted_rollout,
    resumed_rollout,
    written_rollout,
)
from tests.support.solvers import fresh_solver_for

CASE = "testing/minimal_weakly"
GRID = "case.discretization.spatial.grid=[4,4]"
STEPS = 8
SERIES = ("observables/density", "observables/velocity", "mesoscopic/dists/F")


def _series(path: Path) -> dict[str, np.ndarray]:
    with h5py.File(path, "r") as f:
        values = {name: f[name][...] for name in SERIES}
        values["time_index"] = f["time/time_index"][...]
    return values


@pytest.fixture
def uninterrupted(tmp_path: Path) -> dict[str, np.ndarray]:
    return _series(
        written_rollout(CASE, GRID, tmp_path=tmp_path / "straight", steps=STEPS)
    )


@pytest.mark.parametrize("stop_at", [1, 3, 7], ids=lambda n: f"stopped_after_{n}")
def test_a_resumed_rollout_is_the_uninterrupted_file(
    tmp_path: Path, uninterrupted: dict[str, np.ndarray], stop_at: int
) -> None:
    """No NaN, step ``s`` at index ``s - 1`` and values continuous across the boundary."""
    path = interrupted_rollout(
        CASE, GRID, tmp_path=tmp_path, stop_at=stop_at, steps=STEPS
    )
    with h5py.File(path, "r") as f:
        # Datasets are the whole rollout's size, not the segment's.
        assert f["mesoscopic/dists/F"].shape[2] == STEPS
        assert f.attrs[ROLLOUT_STATUS_ATTR] == "interrupted"
        assert int(f.attrs[LAST_COMPLETED_STEP_ATTR]) == stop_at

    resumed = _series(resumed_rollout(CASE, GRID, tmp_path=tmp_path, steps=STEPS))

    np.testing.assert_array_equal(resumed["time_index"], np.arange(1, STEPS + 1))
    for name, values in uninterrupted.items():
        assert np.isfinite(resumed[name]).all()
        np.testing.assert_allclose(resumed[name], values, rtol=1e-12, atol=1e-14)


def test_a_chain_of_three_jobs_makes_one_gap_free_file(
    tmp_path: Path, uninterrupted: dict[str, np.ndarray]
) -> None:
    interrupted_rollout(CASE, GRID, tmp_path=tmp_path, stop_at=3, steps=STEPS)
    resumed_rollout(CASE, GRID, tmp_path=tmp_path, steps=STEPS, stop_at=2)
    final = _series(resumed_rollout(CASE, GRID, tmp_path=tmp_path, steps=STEPS))

    np.testing.assert_array_equal(final["time_index"], np.arange(1, STEPS + 1))
    for name, values in uninterrupted.items():
        np.testing.assert_allclose(final[name], values, rtol=1e-12, atol=1e-14)


def test_a_resume_leaves_the_initial_condition_as_the_first_job_wrote_it(
    tmp_path: Path,
) -> None:
    path = interrupted_rollout(CASE, GRID, tmp_path=tmp_path, stop_at=3, steps=STEPS)
    with h5py.File(path, "r") as f:
        ic_before = {name: f[f"initial_conditions/{name}"][...] for name in SERIES}

    resumed_rollout(CASE, GRID, tmp_path=tmp_path, steps=STEPS)

    with h5py.File(path, "r") as f:
        for name, values in ic_before.items():
            np.testing.assert_array_equal(f[f"initial_conditions/{name}"][...], values)
            assert f[f"initial_conditions/{name}"].shape[2] == 1


def test_a_resume_refills_the_step_the_previous_job_never_flushed(
    tmp_path: Path, uninterrupted: dict[str, np.ndarray]
) -> None:
    """
    The checkpoint step is written again on reopen, so a step that was computed but lost
    before the writer flushed it is not left as NaN.

    The loss is made on a real interrupted file, as an async writer killed with the
    job leaves it: the interrupted step's slot is NaN.
    """
    io = {"use_fill_value": True}
    path = interrupted_rollout(
        CASE, GRID, tmp_path=tmp_path, stop_at=3, steps=STEPS, io=io
    )
    with h5py.File(path, "a") as f:
        for name in SERIES:
            f[name][:, :, 2, ...] = np.nan
    with h5py.File(path, "r") as f:
        assert np.isnan(f["mesoscopic/dists/F"][:, :, 2]).all()

    resumed = _series(
        resumed_rollout(CASE, GRID, tmp_path=tmp_path, steps=STEPS, io=io)
    )

    for name in SERIES:
        assert np.isfinite(resumed[name]).all()
        np.testing.assert_allclose(resumed[name], uninterrupted[name], rtol=1e-12)


def test_a_resumed_rollout_that_runs_to_its_end_is_stamped_complete(
    tmp_path: Path,
) -> None:
    interrupted_rollout(CASE, GRID, tmp_path=tmp_path, stop_at=3, steps=STEPS)
    path = resumed_rollout(CASE, GRID, tmp_path=tmp_path, steps=STEPS)

    with h5py.File(path, "r") as f:
        assert f.attrs[ROLLOUT_STATUS_ATTR] == "complete"
        assert int(f.attrs[LAST_COMPLETED_STEP_ATTR]) == STEPS


def test_a_forced_acoustic_run_can_be_resumed(tmp_path: Path) -> None:
    interrupted_rollout(
        "testing/minimal", GRID, tmp_path=tmp_path, stop_at=2, steps=STEPS
    )
    path = resumed_rollout("testing/minimal", GRID, tmp_path=tmp_path, steps=STEPS)

    with h5py.File(path, "r") as f:
        assert np.isfinite(f["observables/density"][...]).all()


def test_a_random_modes_run_resumes_onto_the_uninterrupted_trajectory(
    tmp_path: Path,
) -> None:
    """The Ornstein-Uhlenbeck carry is the law's own trajectory, so a resume continues
    it."""
    case = "testing/minimal_random_modes"
    grid = "case.discretization.spatial.grid=[8,8]"
    straight = _series(
        written_rollout(case, grid, tmp_path=tmp_path / "straight", steps=STEPS)
    )
    interrupted_rollout(case, grid, tmp_path=tmp_path, stop_at=3, steps=STEPS)
    resumed = _series(resumed_rollout(case, grid, tmp_path=tmp_path, steps=STEPS))

    for name in SERIES:
        np.testing.assert_allclose(resumed[name], straight[name], rtol=1e-12)


def test_reopening_a_file_with_no_datasets_raises(tmp_path: Path) -> None:
    empty = tmp_path / "empty.h5"
    with h5py.File(empty, "w"):
        pass
    solver = fresh_solver_for("testing/minimal_compressible", GRID)
    recorder = recorder_for(solver)

    with pytest.raises(RuntimeError, match="no datasets"):
        open_recording(
            solver,
            recorder,
            uniform_lbm_fields(solver, temperature=1.0),
            path=empty,
            pred_length=4,
            resume_completed_sim_steps=2,
        )
    assert torch is not None


def test_a_resumed_job_that_fails_says_how_far_the_run_got(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The failed file's last completed step indexes the file, not the job's segment."""
    interrupted_rollout(CASE, GRID, tmp_path=tmp_path, stop_at=3, steps=STEPS)
    slurm_unreachable_after(monkeypatch, 2)

    with pytest.raises(ConnectionError):
        resumed_rollout(CASE, GRID, tmp_path=tmp_path, steps=STEPS)

    (rollout,) = tmp_path.rglob("rollout.h5")
    with h5py.File(rollout, "r") as f:
        assert f.attrs[ROLLOUT_STATUS_ATTR] == "failed"
        assert int(f.attrs[LAST_COMPLETED_STEP_ATTR]) == 3 + 2
