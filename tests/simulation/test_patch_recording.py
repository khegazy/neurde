# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The patch's own record: a refined run that saves writes the patch beside the run's
file, one slot per coarse step, on the coarse level's clock, and a resumed run writes
the straight run's."""

from __future__ import annotations

from pathlib import Path
from unittest import mock

import h5py
import numpy as np
import pytest
import torch
import yaml
from neurde.fields import Fields
from neurde.grid.transfer import restrict
from neurde.io.dataset.layout import full_tier_rollout_path, patch_rollout_path
from neurde.io.dataset.resolve import resolve_dataset_file
from neurde.io.rollout.attrs import (
    LAST_COMPLETED_STEP_ATTR,
    ROLLOUT_STATUS_ATTR,
)
from neurde.simulation.access import kinetic_solver_of
from neurde.solver.lbm.amr.hierarchy import LbmHierarchy
from tests.solver.lbm.amr.test_refined_run import CASE, RUN
from tests.support.cases import compose_case
from tests.support.fields import initial_fields
from tests.support.finite_volume_amr import CASE as FINITE_VOLUME_CASE
from tests.support.lbm_amr import PATCH
from tests.support.rollout_files import (
    interrupted_rollout,
    resumed_rollout,
    written_rollout,
)
from tests.support.solvers import fresh_solver_for

FINITE_VOLUME_PATCH = "++case.refinement={lo: [8, 8], hi: [24, 24], ratio: 2}"
FINITE_VOLUME_RUN = (FINITE_VOLUME_PATCH, "++case.discretization.temporal.length=1.0")
FINITE_VOLUME_STEPS = 60
STEPS = 30  # the length `RUN` states


def read(path: Path, name: str) -> np.ndarray:
    with h5py.File(path, "r") as file:
        return np.asarray(file[name])


@pytest.fixture(scope="module")
def lbm(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return written_rollout(
        CASE, *RUN, tmp_path=tmp_path_factory.mktemp("lbm"), steps=STEPS
    )


@pytest.fixture(scope="module")
def finite_volume(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return written_rollout(
        FINITE_VOLUME_CASE,
        *FINITE_VOLUME_RUN,
        tmp_path=tmp_path_factory.mktemp("finite_volume"),
        steps=FINITE_VOLUME_STEPS,
    )


def test_the_patch_is_written_beside_the_run_and_not_taken_for_a_rollout(
    lbm: Path,
) -> None:
    patch = patch_rollout_path(lbm)

    assert patch.is_file()
    assert patch.parent == lbm.parents[2] / "patches" / "0"
    assert resolve_dataset_file(lbm.parents[2]) == "tiers/full/rollout.h5"


def test_the_patch_file_says_where_the_patch_is(lbm: Path) -> None:
    config = yaml.safe_load(
        (patch_rollout_path(lbm).parent / "config.yaml").read_text()
    )

    assert config["patch"] == {
        "lo": list(PATCH.lo),
        "hi": list(PATCH.hi),
        "ratio": PATCH.ratio,
        "ghost": PATCH.ghost,
    }


def test_the_patch_has_a_slot_for_every_coarse_step_on_the_padded_patches_cells(
    lbm: Path,
) -> None:
    coarse = read(lbm, "observables/density")
    patch = read(patch_rollout_path(lbm), "observables/density")

    assert coarse.shape[2] == STEPS
    assert patch.shape == (1, 1, STEPS, *PATCH.shape)


@pytest.mark.parametrize("family", ["lbm", "finite_volume"])
def test_the_patches_clock_is_the_coarse_levels(
    family: str, request: pytest.FixtureRequest
) -> None:
    """In the case's units, so the patch's steps of a ratio-th of the length (the
    lattice's own units) count the same time."""
    rollout: Path = request.getfixturevalue(family)

    coarse = read(rollout, "time/time")
    patch = read(patch_rollout_path(rollout), "time/time")

    assert coarse.shape == patch.shape
    assert float(coarse[-1]) > 0.0
    np.testing.assert_allclose(patch, coarse, rtol=1e-12, atol=0.0)


def test_the_patch_is_what_the_coarse_cells_under_it_average(lbm: Path) -> None:
    """The coarse cells under the patch hold the mean of the fine ones, in every slot
    and in the initial state."""
    covered = (slice(None), slice(None), slice(None), *PATCH.covered)
    inside = (slice(None), slice(None), slice(None), *PATCH.inside)
    coarse = read(lbm, "observables/density")
    patch = read(patch_rollout_path(lbm), "observables/density")

    mean = restrict(
        torch.as_tensor(patch[inside]).movedim(2, 0).flatten(0, 1),
        PATCH.ratio,
        2,
    )

    expected = torch.as_tensor(coarse[covered]).movedim(2, 0).flatten(0, 1)
    torch.testing.assert_close(mean, expected, rtol=1e-12, atol=1e-12)


def test_a_resumed_run_writes_the_straight_runs_patch(
    tmp_path: Path, lbm: Path
) -> None:
    interrupted_rollout(CASE, *RUN, tmp_path=tmp_path, stop_at=10, steps=STEPS)
    resumed = resumed_rollout(CASE, *RUN, tmp_path=tmp_path, steps=STEPS)

    for name in ("observables/density", "time/time"):
        np.testing.assert_allclose(
            read(patch_rollout_path(resumed), name),
            read(patch_rollout_path(lbm), name),
            rtol=0.0,
            atol=1e-13,
        )


def test_a_resumed_finite_volume_run_writes_the_straight_runs_patch(
    tmp_path: Path, finite_volume: Path
) -> None:
    interrupted_rollout(
        FINITE_VOLUME_CASE,
        *FINITE_VOLUME_RUN,
        tmp_path=tmp_path,
        stop_at=3,
        steps=FINITE_VOLUME_STEPS,
    )
    resumed = resumed_rollout(
        FINITE_VOLUME_CASE,
        *FINITE_VOLUME_RUN,
        tmp_path=tmp_path,
        steps=FINITE_VOLUME_STEPS,
    )

    for name in ("observables/density", "time/time"):
        np.testing.assert_allclose(
            read(patch_rollout_path(resumed), name),
            read(patch_rollout_path(finite_volume), name),
            rtol=0.0,
            atol=1e-12,
        )


def test_an_interrupted_run_closes_the_patch_where_it_stopped(tmp_path: Path) -> None:
    rollout = interrupted_rollout(
        CASE, *RUN, tmp_path=tmp_path, stop_at=10, steps=STEPS
    )

    with (
        h5py.File(rollout, "r") as coarse,
        h5py.File(patch_rollout_path(rollout)) as patch,
    ):
        for name in (LAST_COMPLETED_STEP_ATTR, ROLLOUT_STATUS_ATTR):
            assert patch.attrs[name] == coarse.attrs[name]
        assert int(patch.attrs[LAST_COMPLETED_STEP_ATTR]) == 10  # type: ignore[arg-type]


def test_a_run_that_does_not_save_writes_no_patch(tmp_path: Path) -> None:
    run_cfg = compose_case(CASE, [f"paths.data_root={tmp_path}", *RUN])
    solver = fresh_solver_for(CASE, *RUN)

    with torch.no_grad():
        solver(initial_fields(run_cfg, solver), pred_length=2, save_results=False)

    assert not list(tmp_path.rglob("patch.h5"))
    assert kinetic_solver_of(solver).refinement is not None
    hierarchy = kinetic_solver_of(solver).refinement
    assert isinstance(hierarchy, LbmHierarchy)
    assert hierarchy.fine.rollout_state is None


def test_a_rollout_that_fails_marks_the_patch_failed_and_releases_it(
    tmp_path: Path,
) -> None:
    output = full_tier_rollout_path(tmp_path)
    run_cfg = compose_case(CASE, RUN)
    solver = fresh_solver_for(CASE, *RUN)
    hierarchy = kinetic_solver_of(solver).refinement
    assert isinstance(hierarchy, LbmHierarchy)
    step = hierarchy.step
    calls: list[int] = []

    def fail_on_the_third(
        coarse: Fields, fine: Fields, *, time_left: float | None = None
    ) -> tuple[Fields, Fields, bool]:
        calls.append(1)
        if len(calls) == 3:
            raise RuntimeError("a step that fails")
        return step(coarse, fine, time_left=time_left)

    with (
        mock.patch.object(hierarchy, "step", fail_on_the_third),
        torch.no_grad(),
        pytest.raises(RuntimeError, match="a step that fails"),
    ):
        solver(
            initial_fields(run_cfg, solver),
            pred_length=6,
            save_results=True,
            save_dir=str(tmp_path),
            output_path=str(output),
        )

    with h5py.File(patch_rollout_path(output), "r") as file:
        assert file.attrs[ROLLOUT_STATUS_ATTR] == "failed"
    assert hierarchy.fine.rollout_state is None


def test_writing_the_patch_leaves_its_carrier_and_its_host_as_they_were(
    tmp_path: Path,
) -> None:
    """A rollout that writes to disk keeps no forecast in memory, so the carrier a
    checkpoint holds after the patch's file is closed is the patch's state, not a stack
    of slots, and the host is free for the next rollout."""
    output = full_tier_rollout_path(tmp_path)
    run_cfg = compose_case(CASE, RUN)
    solver = fresh_solver_for(CASE, *RUN)

    with torch.no_grad():
        solver(
            initial_fields(run_cfg, solver),
            pred_length=3,
            save_results=True,
            save_dir=str(tmp_path),
            output_path=str(output),
        )

    hierarchy = kinetic_solver_of(solver).refinement
    assert isinstance(hierarchy, LbmHierarchy)
    patch = hierarchy.state.fields
    assert patch is not None
    assert tuple(patch.dists["F"].shape[2:]) == PATCH.shape
    assert tuple(patch.observables["density"].shape[2:]) == PATCH.shape
    assert hierarchy.fine.rollout_state is None
    assert patch_rollout_path(output).is_file()


@pytest.mark.parametrize("family", ["lbm", "finite_volume"])
def test_the_patch_file_reports_the_steps_and_the_stop_of_the_run(
    family: str, request: pytest.FixtureRequest
) -> None:
    rollout: Path = request.getfixturevalue(family)
    names = [LAST_COMPLETED_STEP_ATTR, ROLLOUT_STATUS_ATTR]
    if family == "finite_volume":
        names += ["accepted_steps", "stop_reason", "time_slots_used"]

    with (
        h5py.File(rollout, "r") as coarse,
        h5py.File(patch_rollout_path(rollout)) as patch,
    ):
        for name in names:
            assert patch.attrs[name] == coarse.attrs[name], name


@pytest.mark.parametrize("family", ["lbm", "finite_volume"])
def test_the_patch_records_the_convective_time_of_its_own_box(
    family: str, request: pytest.FixtureRequest
) -> None:
    """The channel derived from the clock is the patch's: its box is the reference
    length."""
    rollout: Path = request.getfixturevalue(family)

    convective = read(patch_rollout_path(rollout), "time/time_convection")

    assert float(convective[-1]) > float(convective[0]) >= 0.0


def test_the_patch_of_a_rollout_is_under_patches_and_holds_what_the_policy_records(
    tmp_path: Path,
) -> None:
    run_cfg = compose_case(CASE, RUN)
    solver = fresh_solver_for(CASE, *RUN)

    with torch.no_grad():
        solver(
            initial_fields(run_cfg, solver),
            pred_length=2,
            save_results=True,
            save_dir=str(tmp_path),
            output_path=str(tmp_path / "rollout.h5"),
            record_observables=["density"],
        )

    (patch,) = (path for path in tmp_path.rglob("*.h5") if "patches" in path.parts)
    assert patch == patch_rollout_path(tmp_path / "rollout.h5")
    with h5py.File(patch, "r") as file:
        assert "density" in file["observables"]
        assert "velocity" not in file["observables"]
