# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Find the rollout file of a run and check it against the composed config.

``neurde.apps.check`` calls :func:`verify_run_config` and
:func:`prompt_continue_on_issues` before a run starts. The file is separate from
``neurde.data.loading`` because it reads the run config and the dataset manifest and
builds no dataset or loader.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from neurde.config.components.evaluation import EvalDatasetBaseConfig
from neurde.config.components.training import (
    SYNTHETIC_DATA_TYPE,
    DatasetTrainConfig,
    TrainerTrainConfig,
)
from neurde.config.run_models import NeurdeRunConfig
from neurde.config.task_models import (
    EvalTaskConfig,
    SimulateTaskConfig,
    TrainComponentTaskConfig,
    TrainSolverTaskConfig,
)
from neurde.io.dataset.layout import infer_simulation_dir, is_full_tier
from neurde.io.dataset.manifest import load_manifest, manifest_path
from neurde.io.dataset.paths import simulation_dir
from neurde.io.dataset.resolve import read_spatial_shape, resolve_dataset_file
from neurde.io.rollout.discretization_metadata import read_discretization_spatial_grid


@dataclass
class DatasetCheckResult:
    """
    The outcome of a dataset check.

    Args:
        ok: ``False`` when the check found an error, otherwise ``True``.
        warnings: Messages about issues that do not stop the run.
        errors: Messages about issues that stop the run.
        simulation_dir: The simulation directory of the run. ``None`` when the check did
            not locate it.
        resolved_path: Rollout file that the dataset block resolves to. ``None`` when
            the check did not resolve one.
        manifest_path: Manifest file of the simulation directory. ``None`` when the
            directory has none.
    """

    ok: bool
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    simulation_dir: str | None = None
    resolved_path: str | None = None
    manifest_path: str | None = None


def _resolve_simulation_dir(run_cfg: NeurdeRunConfig) -> Path:
    """Simulation directory of ``paths.dataset_path``, else that of the run."""
    if run_cfg.paths.dataset_path:
        path = Path(run_cfg.paths.dataset_path)
        return infer_simulation_dir(path) or path.parent
    return simulation_dir(run_cfg)


_EPOCH_LENGTH_SCHEDULER = "OneCycleLR"
"""
The one scheduler whose length the factory takes from the epochs (``total_steps =
n_epochs * steps_per_epoch``, `neurde.training.scheduler_factory`).

A synthetic stream is one epoch of one step, so it would get a schedule of one step.
Every other scheduler counts the optimizer steps that its own fields state.
"""


def _validate_synthetic_pretrain_scheduler(train: TrainerTrainConfig) -> list[str]:
    errors: list[str] = []
    if train.loop is None or train.loop.max_steps is None:
        errors.append(
            "synthetic_equilibrium pretrain requires task.train.loop.max_steps"
        )
    scheduler = train.scheduler
    if scheduler is None:
        return errors
    if scheduler.type == _EPOCH_LENGTH_SCHEDULER:
        errors.append(
            f"scheduler {scheduler.type!r} is not supported for synthetic pretrain: "
            "its length is the epochs times the steps of an epoch, which is 1 for a "
            "synthetic stream. Use a scheduler with step fields, such as fixed_warmup, "
            "cooldown or CosineAnnealingLR"
        )
    if (
        scheduler.type == "fixed_warmup"
        and scheduler.warmup_steps is None
        and scheduler.warmup_epochs is not None
    ):
        errors.append(
            "synthetic pretrain requires scheduler.warmup_steps, not warmup_epochs"
        )
    return errors


def verify_run_config(run_cfg: NeurdeRunConfig) -> DatasetCheckResult:
    """
    Check that the dataset of a run exists and matches the composed config.

    A simulate task returns at once with only the simulation directory, because its
    output does not exist yet. A task that reads no dataset returns ``ok``. A synthetic
    equilibrium dataset skips the file check, and a training task still checks its
    scheduler. A spatial shape that differs from the config gives a warning. The
    directory is that of ``paths.dataset_path`` when set, else the simulation directory
    of the run.

    Args:
        run_cfg: Composed run config.

    Returns:
        The errors, the warnings and the paths that the check found.
    """
    result = DatasetCheckResult(ok=True)

    match run_cfg.task:
        case SimulateTaskConfig():
            directory = Path(simulation_dir(run_cfg))
            result.simulation_dir = str(directory)
            # Simulate creates its output directory and rollout slot. Their absence
            # is the normal state before a run, so it is not a preflight warning.
            return result
        case (
            TrainComponentTaskConfig(target="closure") | TrainSolverTaskConfig() as task
        ):
            dataset: DatasetTrainConfig | EvalDatasetBaseConfig | None = (
                task.train.dataset
            )
            train: TrainerTrainConfig | None = task.train
        case EvalTaskConfig(target="solver") as task:
            dataset = task.eval.dataset
            train = None
        case _:
            return result

    if dataset is None:
        result.warnings.append(
            "No dataset block on task; skipping dataset verification"
        )
        return result

    if dataset.data_type == SYNTHETIC_DATA_TYPE:
        result.warnings.append(
            "Synthetic equilibrium dataset — skipping rollout HDF5 verification"
        )
        if train is not None:
            result.errors.extend(_validate_synthetic_pretrain_scheduler(train))
        if result.errors:
            result.ok = False
        return result

    directory = _resolve_simulation_dir(run_cfg)
    result.simulation_dir = str(directory)
    manifest_file = manifest_path(directory)
    if manifest_file.is_file():
        result.manifest_path = str(manifest_file)

    if run_cfg.paths.dataset_path:
        data_path = Path(run_cfg.paths.dataset_path)
        if not data_path.is_file():
            result.ok = False
            result.errors.append(f"paths.dataset_path not found: {data_path}")
            return result
        result.resolved_path = str(data_path)
    else:
        if not directory.is_dir():
            result.ok = False
            result.errors.append(
                f"Simulation directory not found: {directory}. "
                f"Run simulate for sim={run_cfg.simulation_name} or set paths.dataset_path."
            )
            return result
        try:
            tier = run_cfg.simulation.data_tier or dataset.data_tier
            spatial = dataset.spatial_resolution
            relative = resolve_dataset_file(
                directory,
                data_tier=tier,
                spatial_resolution=spatial,
            )
            data_path = directory / relative
            result.resolved_path = str(data_path.resolve())
        except FileNotFoundError as exc:
            result.ok = False
            result.errors.append(str(exc))
            return result

        manifest = load_manifest(directory)
        if manifest is None:
            result.warnings.append(
                f"No {manifest_file.name} under {directory}; using tier slots / filename discovery."
            )
        elif run_cfg.simulation_name and manifest.simulation_name not in (
            None,
            run_cfg.simulation_name,
        ):
            result.warnings.append(
                f"Manifest simulation_name={manifest.simulation_name!r} "
                f"differs from composed {run_cfg.simulation_name!r}"
            )

    tier = run_cfg.simulation.data_tier
    expected = dataset.spatial_resolution or (
        list(run_cfg.simulation.discretization.spatial.require_grid())
        if is_full_tier(tier)
        else None
    )
    if expected is not None and result.resolved_path:
        path = Path(result.resolved_path)
        spatial = read_spatial_shape(path)
        if spatial is not None and tuple(expected) != spatial:
            result.warnings.append(
                f"Spatial resolution mismatch: config {tuple(expected)} vs "
                f"tensor shape {spatial} ({result.resolved_path})"
            )
        disc_grid = read_discretization_spatial_grid(path)
        if disc_grid is not None and tuple(expected) != disc_grid:
            result.warnings.append(
                f"discretization attr grid {disc_grid} != expected {tuple(expected)} "
                f"({result.resolved_path})"
            )

    return result


def prompt_continue_on_issues(result: DatasetCheckResult) -> bool:
    """
    Print the issues of a check and ask whether the run continues.

    A result with no warnings and no error continues without a question. A result with
    an error stops without a question.

    Args:
        result: Outcome of :func:`verify_run_config`.

    Returns:
        ``True`` when the run continues. ``False`` when the result has an error, the
        input ends, or the answer is not ``y`` or ``yes``.
    """
    for msg in result.errors:
        print(f"ERROR: {msg}")
    for msg in result.warnings:
        print(f"WARNING: {msg}")
    if result.ok and not result.warnings:
        print("Dataset check passed.")
        if result.simulation_dir:
            print(f"  dir: {result.simulation_dir}")
        if result.manifest_path:
            print(f"  manifest: {result.manifest_path}")
        if result.resolved_path:
            print(f"  file: {result.resolved_path}")
        return True
    if result.ok and result.warnings:
        print("Dataset check passed with warnings.")
    if not result.ok:
        return False
    try:
        answer = input("Continue anyway? [y/N]: ").strip().lower()
    except EOFError:
        return False
    return answer in ("y", "yes")
