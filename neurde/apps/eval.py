# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Run the ``eval`` task of the solver or of the collision, as a Hydra app.

The ``task.target`` is ``solver`` or ``collision``. A run with no ``model`` and no
``weights`` evaluates the numeric solver. The app tracks a forecast eval and records the
run result of every eval. The Slurm submitters and the campaigns launch an app by
module name. The default task is ``eval``.
"""

from __future__ import annotations

import time

from omegaconf import DictConfig

from neurde.apps._launch import (
    build_run_config,
    normalize_case_cli_overrides,
    setup_tracker,
    write_app_result,
)
from neurde.evaluation.eval_context import build_eval_context, run_eval
from neurde.logging.trackers.base import ExperimentTracker, NullTracker
from neurde.runtime.distributed.process import end_process
from neurde.runtime.hydra.app import hydra_app


@hydra_app()
def main(cfg: DictConfig) -> None:
    """
    Evaluate the run and record the run result.

    Only a forecast eval starts a tracker, because the other evals would leave an empty
    run. The app records the result of the run, or its failure, and then finishes the
    tracker, so that a job that is killed inside the tracker still leaves its result. A
    distributed run ends its process after the eval. The app raises a failure again
    after it records it.

    Args:
        cfg: The composed Hydra config.

    Raises:
        ValueError: If the task of the run is not ``eval``.
    """
    run_cfg = build_run_config(cfg)
    if run_cfg.task.name != "eval":
        raise ValueError(f"task must be eval, got {run_cfg.task.name}")
    started = time.perf_counter()
    process_config = None
    tracker: ExperimentTracker = NullTracker()
    try:
        ctx = build_eval_context(run_cfg)
        process_config = ctx.process_config
        # Only a forecast eval has anything to track; the others would leave an empty run.
        if ctx.eval_config.forecast is not None:
            tracker = setup_tracker(run_cfg, process_config, record_run=False)
        run_eval(ctx, tracker=tracker)
    # Top-level handler: records the failure, then re-raises.
    except Exception as exc:
        write_app_result(
            run_cfg, started=started, error=str(exc), process_config=process_config
        )
        raise
    else:
        write_app_result(run_cfg, started=started, process_config=process_config)
    finally:
        tracker.finish()
        if process_config is not None and process_config.is_distributed:
            end_process()


if __name__ == "__main__":
    normalize_case_cli_overrides(default_task="eval", description=__doc__ or "")
    main()
