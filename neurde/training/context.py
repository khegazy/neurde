# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The facts of a training run: its config, model kind, directories and process.

``build_train_context`` reads the task of a composed config, makes the run's directories
and starts the process. It is a separate file because ``neurde.apps.train``, ``build.py``
and ``deps.py`` read the same facts, and a context needs no data or model.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from neurde.config.components.training import TrainerTrainConfig
from neurde.config.plain import to_plain_value
from neurde.config.run_models import NeurdeRunConfig
from neurde.config.task_models import (
    TrainComponentTaskConfig,
    TrainSolverTaskConfig,
    TrainSurrogateTaskConfig,
    task_label,
)
from neurde.runtime.distributed.process import ProcessConfig
from neurde.runtime.launch import init_launch
from neurde.training.deps import ModelType
from neurde.utils.fs import as_path, ensure_dirs


@dataclass
class TrainRunContext:
    """
    The facts of one training run.

    Args:
        run_cfg: The composed run config.
        train_config: The ``train`` block of the task.
        model_type: The kind of model the task trains.
        population: The equilibrium population that a closure task trains.
            None for any other task.
        model_config: The config of the model this task trains, as the tracker records
            it.
        chkpt_dir: The ``checkpoints`` directory of the run.
        log_dir: The ``logs`` directory of the run.
        results_dir: The ``results`` directory of the run.
        plot_dir: The ``plots`` directory of the run.
        process_config: The process the run executes in: rank, world size and device.
        model_dtype: The dtype of the model, ``precision.dtype`` of the config.
    """

    run_cfg: NeurdeRunConfig
    train_config: TrainerTrainConfig
    model_type: ModelType
    population: str | None
    # The config of the model this task trains, as the tracker records it.
    model_config: dict[str, Any]
    chkpt_dir: Path
    log_dir: Path
    results_dir: Path
    plot_dir: Path
    process_config: ProcessConfig
    model_dtype: torch.dtype

    @property
    def weights_name(self) -> str:
        """What ``weights`` calls the component this task trains."""
        match self.model_type:
            case "learned_closure":
                assert self.population is not None
                return self.population
            case "collision":
                return "collision"
            case _:
                return "solver"


def _run_dirs(run_cfg: NeurdeRunConfig) -> tuple[Path, Path, Path, Path]:
    base = as_path(
        run_cfg.paths.run_dir
        or Path("outputs") / run_cfg.simulation.id / task_label(run_cfg.task)
    )
    return (
        base / "checkpoints",
        base / "logs",
        base / "results",
        base / "plots",
    )


def build_train_context(run_cfg: NeurdeRunConfig) -> TrainRunContext:
    """
    Build the context of a training task.

    The function creates the four directories of the run under ``paths.run_dir``, or
    under ``outputs/<case id>/<task name>`` when that is unset. It also calls
    :func:`~neurde.runtime.launch.init_launch`, which seeds the run, installs the signal
    handler and initializes the process.

    Args:
        run_cfg: The composed run config. Its task must be a training task.

    Returns:
        The context of the run.

    Raises:
        TypeError: If the task of ``run_cfg`` is not a training task.
    """
    task = run_cfg.task
    population = None
    if isinstance(task, TrainComponentTaskConfig) and task.target == "closure":
        assert run_cfg.equilibrium_closures is not None
        assert task.population is not None
        model_type = "learned_closure"
        population = task.population
        model_config = run_cfg.equilibrium_closures[population]
    elif isinstance(task, TrainComponentTaskConfig):
        assert run_cfg.collision is not None
        model_type = "collision"
        model_config = run_cfg.collision
    elif isinstance(task, TrainSolverTaskConfig):
        model_type = "solver"
        model_config = run_cfg.simulation.solver
    elif isinstance(task, TrainSurrogateTaskConfig):
        model_type = "surrogate"
        model_config = run_cfg.simulation.solver
    else:
        raise TypeError(f"Not a training task: {task}")

    chkpt_dir, log_dir, results_dir, plot_dir = _run_dirs(run_cfg)
    ensure_dirs((chkpt_dir, log_dir, results_dir, plot_dir))

    process_config, model_dtype = init_launch(run_cfg)
    return TrainRunContext(
        run_cfg=run_cfg,
        train_config=task.train,
        model_type=model_type,
        population=population,
        model_config=to_plain_value(model_config),
        chkpt_dir=chkpt_dir,
        log_dir=log_dir,
        results_dir=results_dir,
        plot_dir=plot_dir,
        process_config=process_config,
        model_dtype=model_dtype,
    )
