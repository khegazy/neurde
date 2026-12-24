# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Run a task of ``TRAIN_TASKS``, build its context and logger, and record the loss.

The tasks include ``train_component``, ``train_solver`` and
``train_surrogate``. The app writes the best validation loss to the run result. It is
its own app because training needs the distributed launch, the checkpoints and the
resume that the other apps lack. It requires ``task=``.
"""

from __future__ import annotations

import time
from typing import Any

from omegaconf import DictConfig

from neurde.apps._launch import (
    build_run_config,
    normalize_case_cli_overrides,
    write_app_result,
)
from neurde.config.run_models import NeurdeRunConfig
from neurde.config.task_models import TRAIN_TASKS
from neurde.logging.experiment import LoggerClass
from neurde.runtime.hydra.app import hydra_app
from neurde.runtime.resume import DEFAULT_TRAIN_POLICY
from neurde.training.build import run_training
from neurde.training.context import TrainRunContext, build_train_context


def _record_training(
    run_cfg: NeurdeRunConfig,
    ctx: TrainRunContext,
    started: float,
    summary: dict[str, Any],
    error: str | None = None,
) -> None:
    """
    Write the run result of a training run: its summary and best validation loss.

    A run that a shutdown request stopped with epochs left is recorded as interrupted,
    because a continuation job goes on from its checkpoint.
    """
    write_app_result(
        run_cfg,
        started=started,
        error=error,
        process_config=ctx.process_config,
        interrupted=bool(summary.get("interrupted")),
        metrics={
            key: value
            for key, value in summary.items()
            if key != "interrupted"
            and (isinstance(value, int | float | str) or value is None)
        },
        objective=summary.get("best_valid_loss"),
        checkpoint_path=summary.get("checkpoint_path"),
        run_dir=run_cfg.paths.run_dir or ctx.chkpt_dir,
        metadata={"model_type": ctx.model_type},
    )


@hydra_app()
def main(cfg: DictConfig) -> None:
    """
    Train the model of the run and record the run result.

    The app records the result of the run, or its failure, and then finishes the
    tracking on the master rank. A tracker that is slow to finish, or ends the process,
    therefore leaves the result on disk. The app raises a failure again after it
    records it.

    Args:
        cfg: The composed Hydra config.

    Raises:
        ValueError: If the task of the run is not in ``TRAIN_TASKS``.
    """
    started = time.perf_counter()
    run_cfg = build_run_config(cfg, resume_policy=DEFAULT_TRAIN_POLICY)
    if run_cfg.task.name not in TRAIN_TASKS:
        raise ValueError(
            f"task must be one of {sorted(TRAIN_TASKS)}; got {run_cfg.task.name}"
        )

    ctx = build_train_context(run_cfg)
    tracker = run_cfg.launch.tracker
    logger = LoggerClass(
        case_id=run_cfg.simulation.id,
        experiment=run_cfg.simulation.group or run_cfg.simulation.id,
        model_type=ctx.model_type,
        population=ctx.population,
        tracker=tracker,
        model_config=ctx.model_config,
        train_config=ctx.train_config,
        log_dir=ctx.log_dir,
        chkpt_dir=ctx.chkpt_dir,
        process_config=ctx.process_config,
        tag=f"{run_cfg.simulation.id}:{tracker.run_name or ctx.model_type}",
    )

    try:
        summary = run_training(ctx, logger=logger)
    # Top-level handler: records the failure, then re-raises.
    except Exception as exc:
        _record_training(run_cfg, ctx, started, {}, error=str(exc))
        raise
    else:
        _record_training(run_cfg, ctx, started, summary)
    finally:
        if ctx.process_config.is_master and hasattr(logger, "finish_tracking"):
            logger.finish_tracking()


if __name__ == "__main__":
    normalize_case_cli_overrides(description=__doc__ or "")
    main()
