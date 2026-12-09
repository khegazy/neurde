# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Generate simulation data for the simulate task, as a Hydra app.

The app writes the accepted-step count of the run to the run result that a sweep reads
back. It is its own app because it launches the solver, with the resume and abort
handling that no other task shares. The default task is ``simulate``.
"""

from __future__ import annotations

import sys
import time

from omegaconf import DictConfig

from neurde.apps._launch import (
    build_run_config,
    normalize_case_cli_overrides,
    setup_tracker,
    write_app_result,
)
from neurde.config.run_models import NeurdeRunConfig
from neurde.runtime.distributed.process import ProcessConfig
from neurde.runtime.hydra.app import hydra_app
from neurde.runtime.launch import init_launch
from neurde.runtime.resume import DEFAULT_SIMULATE_POLICY
from neurde.simulation.exceptions import RolloutAbortedError
from neurde.simulation.run_from_config import generate_data_from_run_config
from neurde.utils.signal_handler import request_shutdown

ALREADY_COMPLETE = "already_complete"
"""The ``stop_reason`` of a resumed run that had finished and took no step."""


def _record_simulation(
    run_cfg: NeurdeRunConfig,
    started: float,
    process_config: ProcessConfig,
    *,
    stop_reason: str,
    accepted_steps: int | None,
    rejects: int | None,
    error: str | None = None,
    interrupted: bool = False,
) -> None:
    """
    Write what the run did to the run result of the app.

    A sweep reads the file back, whether or not the rollout was saved. The objective is
    the number of accepted steps, higher is better. A sweep over a stability knob can
    then rank trials by how long they stayed stable.

    Args:
        run_cfg: The run config.
        started: The ``time.perf_counter()`` reading at the start of the app.
        process_config: The process of the caller.
        stop_reason: Why the rollout stopped.
        accepted_steps: The number of accepted steps. ``None`` when the run gave none.
        rejects: The number of rejected steps. ``None`` when the run gave none.
        error: The message of the failure. ``None`` records a completed run.
        interrupted: Whether a shutdown request stopped the rollout before its end. A
            later job continues it from its checkpoint.
    """
    write_app_result(
        run_cfg,
        started=started,
        error=error,
        interrupted=interrupted,
        process_config=process_config,
        metrics={
            "stop_reason": stop_reason,
            "accepted_steps": accepted_steps,
            "rejects": rejects,
        },
        objective=None if accepted_steps is None else float(accepted_steps),
        objective_metric="accepted_steps",
        objective_goal="maximize",
    )


@hydra_app()
def main(raw_cfg: DictConfig) -> None:
    """
    Run the simulation of the case and record the run result.

    A resume applies only when ``paths.resume_from`` is set. An aborted rollout records
    its stop reason, prints the error and exits with status 1. A keyboard interrupt
    requests a shutdown and exits with status 130. Any other failure is recorded and
    raised again. A rollout that a shutdown request stopped is recorded as interrupted.
    The app records the result before it finishes the tracker, in every case, so that a
    job that is killed inside the tracker still leaves its result.

    Args:
        raw_cfg: The composed Hydra config.

    Raises:
        ValueError: If the task of the run is not ``simulate``.
        SystemExit: With status 1 for an aborted rollout and status 130 for an
            interrupt.
    """
    started = time.perf_counter()
    run_cfg = build_run_config(
        raw_cfg,
        apply_resume=bool(raw_cfg.paths.get("resume_from")),
        resume_policy=DEFAULT_SIMULATE_POLICY,
    )
    if run_cfg.task.name != "simulate":
        raise ValueError(f"task must be simulate, got {run_cfg.task.name}")
    process_config, _ = init_launch(run_cfg)
    tracker = setup_tracker(run_cfg, process_config)
    try:
        stats = generate_data_from_run_config(
            run_cfg,
            process_config,
            compile=run_cfg.launch.compile,
            tracker=tracker,
        )
    except RolloutAbortedError as exc:
        _record_simulation(
            run_cfg,
            started,
            process_config,
            stop_reason=exc.stop_reason,
            accepted_steps=exc.accepted_steps,
            rejects=exc.total_rejects,
            error=str(exc),
        )
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1) from None
    except KeyboardInterrupt:
        request_shutdown()
        raise SystemExit(130) from None
    # Top-level handler: records the failure, then re-raises.
    except Exception as exc:
        _record_simulation(
            run_cfg,
            started,
            process_config,
            stop_reason=type(exc).__name__,
            accepted_steps=None,
            rejects=None,
            error=str(exc),
        )
        raise
    else:
        _record_simulation(
            run_cfg,
            started,
            process_config,
            stop_reason=ALREADY_COMPLETE if stats is None else str(stats.stop_reason),
            accepted_steps=None if stats is None else stats.accepted_steps,
            rejects=None if stats is None else stats.reject_count,
            interrupted=stats is not None and stats.stop_reason == "shutdown",
        )
    finally:
        tracker.finish()


if __name__ == "__main__":
    normalize_case_cli_overrides(default_task="simulate", description=__doc__ or "")
    main()
