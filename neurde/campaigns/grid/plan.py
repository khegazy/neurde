# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Plan a grid or a pipeline: compose every point and derive the grid of a point.

The planner composes each point once, so a bad override fails before anything launches
and a simulate point knows its simulation directory. ``derive_grid`` runs the
``optimize_grid`` app for a case that authors ``discretization.optimal``.

This is a separate file because it composes configs and starts a subprocess. The records
in ``manifest.py`` and the dependency rule in ``after.py`` do neither. ``execute.py``,
``pipeline.py``, ``report.py`` and ``run.py`` import it for ``grid_manifest_path``.
"""

from __future__ import annotations

import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from omegaconf import OmegaConf

from neurde.campaigns.common.launchers import SIMULATE_TASK, TrialRunner
from neurde.campaigns.grid.after import predecessors
from neurde.campaigns.grid.manifest import (
    MANIFEST_FILENAME,
    PREPROCESSING_DIR_KEY,
    GridManifest,
    PlannedPoint,
    point_id,
)
from neurde.campaigns.grid.schema import CASE_KEY, GridConfig, PipelineConfig
from neurde.config.task_models import CoarseGrainTaskConfig
from neurde.data.coarse_graining.from_run import resolve_targets_spatial
from neurde.io.dataset.layout import tier_key
from neurde.io.dataset.paths import simulation_dir
from neurde.runtime.hydra.compose import compose_cfg, compose_run_config
from neurde.runtime.hydra.optimal_grid import MARKER_KEY, optimal_grid_is_current
from neurde.runtime.hydra.recorded_case import planned_datasets
from neurde.runtime.hydra.simulate_save_config import simulate_save_config

PREPROCESSING_DIRNAME = "preprocessing"
_STDERR_TAIL = 2000


def grid_manifest_path(grid: GridConfig) -> Path:
    """
    Locate the manifest file of a grid.

    Args:
        grid: The grid spec.

    Returns:
        The path ``<run_root>/<name>/manifest.json``.
    """
    return Path(grid.run_root) / grid.name / MANIFEST_FILENAME


def derive_grid(runner: TrialRunner, params: dict[str, Any], pid: str) -> Path | None:
    """
    Derive the grid of a point whose case authors ``discretization.optimal``.

    The grid goes into the preprocessing directory of the point. The grid follows from
    the physics of the case, which the parameters of a point can change. Every point
    derives its own grid, and the app is cheap: seconds on a CPU. A grid already derived
    from the same physics is kept.

    The app receives only the overrides whose keys start with ``case``, ``launch``,
    ``paths.`` or ``precision``, and the ``@case.`` package overrides. The grid has
    nothing to do with the task, the model or the io of the run it is for.

    Args:
        runner: The launcher of the stage. It gives the run directory and the overrides.
        params: The override keys of the point, with their values.
        pid: The id of the point.

    Returns:
        The preprocessing directory of the point, or ``None`` for a case that does not
        derive its grid.

    Raises:
        RuntimeError: If the ``optimize_grid`` app exits with a non-zero code.
    """
    preprocessing = (runner.run_dir_for(pid) / PREPROCESSING_DIRNAME).resolve()
    overrides = [
        item
        for item in runner.hydra_overrides(
            {**params, PREPROCESSING_DIR_KEY: preprocessing.as_posix()}, trial_id=pid
        )
        if (key := item.partition("=")[0].lstrip("+")).startswith(
            ("case", "launch", "paths.", "precision")
        )
        or "@case." in key
    ]
    overrides.append("task=optimize_grid")
    marker = OmegaConf.select(compose_cfg(overrides), MARKER_KEY)
    if marker is None:
        return None
    if not optimal_grid_is_current(marker):
        run_dir = runner.run_dir_for(pid)
        completed = subprocess.run(
            [
                sys.executable,
                "-m",
                "neurde.apps.optimize_grid",
                *overrides,
                f"hydra.run.dir={run_dir.as_posix()}/optimize_grid",
            ],
            cwd=runner.repo_root,
            capture_output=True,
            text=True,
        )
        if completed.returncode != 0:
            raise RuntimeError(
                f"optimize_grid failed for the grid point {params} (exit code "
                f"{completed.returncode}):\n{completed.stderr[-_STDERR_TAIL:]}"
            )
    return preprocessing


def _planned_reads(
    overrides: list[str], written: Mapping[str, Mapping[str, Any]]
) -> list[str] | None:
    """
    Name the datasets of a training point exactly, when the pipeline writes them.

    Args:
        overrides: The overrides of the point.
        written: The records of the datasets that earlier stages write.

    Returns:
        The ``<group>/<case>/<identity key>`` of each dataset, or ``None`` when no
        earlier stage writes one of them.

    Raises:
        ValueError: If the earlier stages write several datasets of one case.
    """
    listed = [o for o in overrides if o.lstrip("+").startswith("data=[")]
    if not listed:
        return None
    entries = listed[-1].partition("[")[2].rstrip("]").split(",")
    exact = []
    for entry in map(str.strip, entries):
        found = [subdir for subdir in written if subdir.startswith(f"{entry}/")]
        if len(found) > 1:
            raise ValueError(
                f"the pipeline writes several datasets of {entry}: {', '.join(found)}"
            )
        exact.append(found[0] if found else entry)
    return exact if any(entry in written for entry in exact) else None


def plan_grid(
    grid: GridConfig,
    runner: TrialRunner,
    stages: Mapping[str, GridManifest] | None = None,
    written: dict[str, dict[str, Any]] | None = None,
) -> GridManifest:
    """
    Plan the points of a grid and what each of them waits on.

    The planner composes each point through the overrides of *runner*. A point that an
    earlier plan of the same grid already held keeps the jobs it was submitted as. A
    point waits on points of *stages* and of *grid* itself. A composition error carries
    a note that names the point.

    Args:
        grid: The grid spec to plan.
        runner: The launcher of the grid. It gives the run directories and the
            overrides.
        stages: The manifests of the stages planned before *grid*, by stage name.
            ``None`` for a grid with no earlier stage.
        written: The records of the datasets that earlier stages write. The function
            adds those of *grid*. ``None`` for a grid with no earlier stage.

    Returns:
        The manifest of the grid.
    """
    path = grid_manifest_path(grid)
    held = (
        {point.id: point for point in GridManifest.load(path).points}
        if path.is_file()
        else {}
    )
    points: list[PlannedPoint] = []
    written = {} if written is None else written
    for params in grid.points():
        pid = point_id(params)
        # A run that reads datasets takes their grid from their records.
        named = any(
            o.lstrip("+").startswith("data=")
            for o in runner.hydra_overrides(params, trial_id=pid)
        )
        preprocessing = None if named else derive_grid(runner, params, pid)
        point = PlannedPoint(
            id=pid,
            params=params,
            run_dir=runner.run_dir_for(pid).as_posix(),
            job_ids=list(held[pid].job_ids) if pid in held else [],
            preprocessing_dir=preprocessing.as_posix() if preprocessing else None,
        )
        # Composed before what the point waits on is known: a run directory that has
        # not trained yet holds no weights for compose to resolve.
        try:
            overrides = runner.hydra_overrides(point.launch_params(), trial_id=pid)
            if grid.task.startswith("train"):
                point.data = _planned_reads(overrides, written)
                overrides = runner.hydra_overrides(point.launch_params(), trial_id=pid)
            with planned_datasets(written):
                run_cfg = compose_run_config(overrides)
        except Exception as exc:
            exc.add_note(f"while composing the grid point {params}")
            raise
        if grid.task == SIMULATE_TASK and run_cfg.io.save_results:
            point.simulation_dir = simulation_dir(run_cfg).as_posix()
            subdir = run_cfg.case.simulation_subdir
            assert subdir is not None
            written[subdir] = simulate_save_config(run_cfg)
        elif isinstance(run_cfg.task, CoarseGrainTaskConfig) and not (
            run_cfg.task.output_dir or run_cfg.task.simulation_dir
        ):
            targets = resolve_targets_spatial(run_cfg, run_cfg.task.targets_spatial)
            point.simulation_dir = simulation_dir(run_cfg).as_posix()
            point.tier = tier_key(targets)
        points.append(point)
    waits = predecessors(
        grid, points, {name: m.points for name, m in (stages or {}).items()}
    )
    for point, waited in zip(points, waits, strict=True):
        point.after = waited
    return GridManifest(
        name=grid.name,
        case=None if CASE_KEY in grid.parameter_names else grid.case_path,
        task=grid.task,
        launch=grid.launch,
        points=points,
    )


def plan_pipeline(
    pipeline: PipelineConfig,
    *,
    repo_root: Path | str | None = None,
    written: dict[str, dict[str, Any]] | None = None,
) -> dict[str, GridManifest]:
    """
    Plan every stage of a pipeline.

    Each stage is planned with the manifests of the stages before it.

    Args:
        pipeline: The pipeline spec.
        repo_root: The repository that the runners launch from. ``None`` is the current
            working directory.
        written: The function adds to it the records of the datasets that the
            pipeline writes. ``None`` keeps none.

    Returns:
        The manifest of each stage, by stage name, in the order of the stages.
    """
    manifests: dict[str, GridManifest] = {}
    written = {} if written is None else written
    for stage in pipeline.stages:
        manifests[stage.name] = plan_grid(
            stage, TrialRunner(stage, repo_root=repo_root), manifests, written
        )
    return manifests
