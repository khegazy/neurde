# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define the records of a planned grid and the state of each point.

The planner writes a grid manifest beside the results as ``manifest.json``. The launcher
and the status table read it. ``GridManifest``, ``PlannedPoint`` and ``PointState`` are
public API.

This is a separate file because ``after.py``, ``plan.py``, ``pipeline.py``,
``execute.py`` and ``report.py`` all import these records. ``plan.py`` imports
``after.py``, so the records cannot sit in ``plan.py`` without an import cycle.
"""

from __future__ import annotations

import hashlib
import json
from enum import StrEnum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

from neurde.campaigns.common.results import (
    RunResult,
    read_run_result,
    run_result_path,
)
from neurde.io.dataset.manifest import simulation_complete, tier_complete
from neurde.utils.fs import PathLike, as_path, ensure_dir

MANIFEST_FILENAME = "manifest.json"
PREPROCESSING_DIR_KEY = "paths.preprocessing_dir"


def point_id(params: dict[str, Any]) -> str:
    """
    Name a point from its parameters.

    The name is the same whatever else the grid holds, so growing a grid keeps the
    results of the points it already had.

    Args:
        params: The override keys of the point, with their values.

    Returns:
        The letter ``p`` and the first eight hex digits of the SHA-1 of the parameters,
        as JSON with sorted keys.
    """
    canonical = json.dumps(params, sort_keys=True, default=str)
    return "p" + hashlib.sha1(canonical.encode()).hexdigest()[:8]


class PointState(StrEnum):
    """
    The state of a point of a grid.

    Attributes:
        COMPLETE: The dataset of the point is complete, or its app reported
            ``completed``.
        FAILED: The app of the point reported ``failed`` or ``timeout``, or a Slurm job
            of the point ended without completing and the campaign recorded it.
        SUBMITTED: The point has a Slurm job and is not complete or failed. A point
            whose app reported ``interrupted`` is submitted while its continuation jobs
            run.
        PENDING: The point is not launched.
        BLOCKED: The point is not launched, and a point it waits on failed or is
            blocked. The pipeline sets this state. The files of a point cannot say it.
    """

    COMPLETE = "complete"
    FAILED = "failed"
    SUBMITTED = "submitted"
    PENDING = "pending"
    BLOCKED = "blocked"


class Predecessor(BaseModel):
    """
    A point that another point waits on, and what its run directory is for.

    Args:
        stage: The name of the stage that holds the point.
        point: The id of the point.
        run_dir: The run directory of the point, as an absolute POSIX path.
        link: The override key that receives ``run_dir`` when the waiting point
            launches. ``None`` when the dependency only orders the runs.
        dataset_path: The rollout file that the point waited on writes: its tier of its
            dataset. ``None`` when that point writes no dataset.
        link_dataset: The override key that receives ``dataset_path``. ``None`` when the
            dependency links no rollout.
    """

    model_config = ConfigDict(extra="forbid")

    stage: str
    point: str
    run_dir: str
    link: str | None = None
    dataset_path: str | None = None
    link_dataset: str | None = None


class PlannedPoint(BaseModel):
    """
    One run of the grid: its parameters, where it writes and what it was submitted as.

    Args:
        id: The name of the point, from :func:`point_id`.
        params: The override keys of the point, with their values.
        run_dir: The run directory of the point.
        simulation_dir: The simulation directory where a simulate or coarse-grain point
            files its rollout. ``None`` when the point saves no results.
        tier: The tier of ``simulation_dir`` that a coarse-grain point builds. ``None``
            for the full rollout that a simulate point writes.
        job_ids: The ids of the Slurm jobs the point was submitted as, in submission
            order: its job, then each continuation job. Empty before the point is
            submitted. The last one is the job that a later point waits on.
        after: The points this point waits on, in the order its stage lists its
            dependencies.
        preprocessing_dir: The directory of the grid that the point derives, when its
            case authors ``discretization.optimal``. The grid depends on the physics of
            the point, so each point has its own. ``None`` for a case that derives no
            grid.
        data: The datasets that a training point reads, each with its identity key,
            when runs of the pipeline write them. ``None`` leaves the case of the point
            to name them.
    """

    model_config = ConfigDict(extra="forbid")

    id: str
    params: dict[str, Any]
    run_dir: str
    simulation_dir: str | None = None
    tier: str | None = None
    job_ids: list[str] = []
    after: list[Predecessor] = []
    preprocessing_dir: str | None = None
    data: list[str] | None = None

    def launch_params(self) -> dict[str, Any]:
        """
        Return the overrides that the run of the point launches with.

        The overrides are the parameters of the point and the
        ``paths.preprocessing_dir`` its derived grid is read from. They hold the run
        directory of each point it waits on, under the ``link`` key of that dependency.
        They hold the rollout it waits on, under the ``link_dataset`` key.

        Returns:
            The override keys with their values.
        """
        params = dict(self.params)
        if self.preprocessing_dir is not None:
            params[PREPROCESSING_DIR_KEY] = self.preprocessing_dir
        if self.data:
            params["data"] = self.data
        params.update({p.link: p.run_dir for p in self.after if p.link})
        params.update(
            {
                p.link_dataset: p.dataset_path
                for p in self.after
                if p.link_dataset and p.dataset_path
            }
        )
        return params

    @property
    def job_id(self) -> str | None:
        """
        The job that a later point waits on.

        Returns:
            The last of ``job_ids``, or ``None`` before the point is submitted.
        """
        return self.job_ids[-1] if self.job_ids else None

    def result(self) -> RunResult | None:
        """
        Read what the app of the point wrote.

        Returns:
            The run result, or ``None`` when the point has written none.
        """
        path = run_result_path(self.run_dir)
        return read_run_result(path) if path.is_file() else None

    def state(self) -> PointState:
        """
        Return the state that the files of the point give.

        The state is never ``BLOCKED``: the pipeline sets that state from the points it
        waits on. A point with a ``simulation_dir`` is complete when its simulation is
        complete. A point without one is complete when its result reports ``completed``.

        An ``interrupted`` result ends nothing: the point is ``SUBMITTED`` while it has
        jobs, and ``PENDING`` when it has none (a local run that a signal stopped).

        Returns:
            ``FAILED`` when the result reports ``failed`` or ``timeout``, otherwise
            ``COMPLETE``, ``SUBMITTED`` or ``PENDING``.
        """
        result = self.result()
        if self.simulation_dir is not None:
            directory = Path(self.simulation_dir)
            if (
                simulation_complete(directory)
                if self.tier is None
                else tier_complete(directory, self.tier)
            ):
                return PointState.COMPLETE
        elif result is not None and result.status == "completed":
            return PointState.COMPLETE
        if result is not None and result.status in ("failed", "timeout"):
            return PointState.FAILED
        return PointState.SUBMITTED if self.job_ids else PointState.PENDING


class GridManifest(BaseModel):
    """
    The points of a grid, written beside its results as ``manifest.json``.

    Args:
        name: The name of the grid.
        case: The case of every point. ``None`` when the points name their own case.
        task: The task of every point.
        launch: The name of the launch preset.
        points: The points of the grid, in the order of its design.
    """

    model_config = ConfigDict(extra="forbid")

    name: str
    case: str | None
    task: str
    launch: str
    points: list[PlannedPoint]

    @classmethod
    def load(cls, path: PathLike) -> GridManifest:
        """
        Read a manifest from a JSON file.

        Args:
            path: The ``manifest.json`` file.

        Returns:
            The manifest.
        """
        return cls.model_validate_json(as_path(path).read_text())

    def write_json(self, path: PathLike) -> Path:
        """
        Write the manifest as JSON and create the directory above it.

        Args:
            path: The file to write.

        Returns:
            The path written.
        """
        out = as_path(path)
        ensure_dir(out.parent)
        out.write_text(self.model_dump_json(indent=2) + "\n")
        return out
