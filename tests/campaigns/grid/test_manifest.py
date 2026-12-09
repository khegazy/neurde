# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""`neurde.campaigns.grid.manifest`: a point's name and what state it is in."""

from __future__ import annotations

from pathlib import Path

import pytest
from neurde.campaigns.common.results import RunResult, write_run_result
from neurde.campaigns.grid.manifest import (
    GridManifest,
    PlannedPoint,
    PointState,
    point_id,
)
from neurde.io.dataset.layout import SIMULATION_CHECKPOINT_DIR
from neurde.io.dataset.manifest import publish_slot


def _point(tmp_path: Path, **fields: object) -> PlannedPoint:
    return PlannedPoint.model_validate(
        {
            "id": "p0",
            "params": {"a": 1},
            "run_dir": str(tmp_path / "run"),
            **fields,
        }
    )


def _write_result(point: PlannedPoint, status: str) -> None:
    write_run_result(
        RunResult.model_validate({"status": status, "run_dir": point.run_dir})
    )


def _publish_rollout(dataset: Path) -> None:
    publish_slot(dataset, "full")
    rollout = dataset / "tiers" / "full" / "rollout.h5"
    rollout.parent.mkdir(parents=True)
    rollout.touch()


def test_a_point_is_named_by_its_parameters_alone() -> None:
    assert point_id({"a": 1, "b": [2, 3]}) == point_id({"b": [2, 3], "a": 1})
    assert point_id({"a": 1}) != point_id({"a": 2})
    assert point_id({"a": 1}).startswith("p")


@pytest.mark.parametrize(
    ("job_ids", "status", "state"),
    [
        ([], None, PointState.PENDING),
        (["77"], None, PointState.SUBMITTED),
        ([], "completed", PointState.COMPLETE),
        (["77"], "completed", PointState.COMPLETE),
        ([], "failed", PointState.FAILED),
        (["77"], "timeout", PointState.FAILED),
        # a run that a shutdown stopped has work left: a continuation job goes on
        (["77", "78"], "interrupted", PointState.SUBMITTED),
        ([], "interrupted", PointState.PENDING),
    ],
)
def test_a_point_that_saves_nothing_is_in_the_state_its_result_names(
    tmp_path: Path, job_ids: list[str], status: str | None, state: PointState
) -> None:
    point = _point(tmp_path, job_ids=job_ids)
    if status is not None:
        _write_result(point, status)

    assert point.state() is state


def test_the_job_that_a_later_point_waits_on_is_the_last_of_the_chain(
    tmp_path: Path,
) -> None:
    assert _point(tmp_path).job_id is None
    assert _point(tmp_path, job_ids=["77", "78", "79"]).job_id == "79"


def test_a_point_with_a_dataset_is_complete_when_the_dataset_is(
    tmp_path: Path,
) -> None:
    dataset = tmp_path / "data"
    point = _point(tmp_path, simulation_dir=str(dataset))
    assert point.state() is PointState.PENDING

    _publish_rollout(dataset)

    assert point.state() is PointState.COMPLETE


def test_a_dataset_with_a_checkpoint_left_is_not_complete(tmp_path: Path) -> None:
    dataset = tmp_path / "data"
    _publish_rollout(dataset)
    checkpoint = dataset / SIMULATION_CHECKPOINT_DIR / "step-5.pt"
    checkpoint.parent.mkdir()
    checkpoint.touch()
    point = _point(tmp_path, simulation_dir=str(dataset), job_ids=["77"])
    _write_result(point, "completed")

    assert point.state() is PointState.SUBMITTED


def test_a_dataset_never_published_is_not_complete_whatever_the_result_says(
    tmp_path: Path,
) -> None:
    dataset = tmp_path / "data"
    (dataset / "tiers" / "full").mkdir(parents=True)
    (dataset / "tiers" / "full" / "rollout.h5").touch()
    point = _point(tmp_path, simulation_dir=str(dataset))
    _write_result(point, "completed")

    assert point.state() is PointState.PENDING


def test_a_diverged_simulation_is_failed_and_a_finished_dataset_wins(
    tmp_path: Path,
) -> None:
    dataset = tmp_path / "data"
    point = _point(tmp_path, simulation_dir=str(dataset))
    _write_result(point, "failed")
    assert point.state() is PointState.FAILED

    _publish_rollout(dataset)

    assert point.state() is PointState.COMPLETE


def test_a_manifest_reads_back_what_was_written(tmp_path: Path) -> None:
    manifest = GridManifest(
        name="unit",
        case="testing/minimal",
        task="simulate",
        launch="local",
        points=[
            _point(tmp_path, job_ids=["12", "13"], simulation_dir=str(tmp_path / "d"))
        ],
    )

    path = manifest.write_json(tmp_path / "out" / "manifest.json")

    assert GridManifest.load(path) == manifest


def test_a_coarse_grain_point_is_complete_when_its_tier_is_not_when_the_full_rollout_is(
    tmp_path: Path,
) -> None:
    dataset = tmp_path / "data"
    _publish_rollout(dataset)
    point = _point(tmp_path, simulation_dir=str(dataset), tier="64")
    assert point.state() is PointState.PENDING

    publish_slot(dataset, "64")
    tier = dataset / "tiers" / "64" / "rollout.h5"
    tier.parent.mkdir(parents=True)
    tier.touch()

    assert point.state() is PointState.COMPLETE
    assert _point(tmp_path, simulation_dir=str(dataset), tier="32").state() is (
        PointState.PENDING
    )
