# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Run data generation from a Hydra ``NeurdeRunConfig``.

``neurde.apps.simulate`` and the verification protocol import this file. It is separate
so that ``BaseSolver`` knows nothing of run configs, files or manifests. It sits in a
high layer because it builds the solver and takes the start of the rollout. The files
of the run are ``SimulationFiles``, and the start is ``RolloutStart``.
"""

from __future__ import annotations

import time

import torch

from neurde import build_solver
from neurde.config.common.discretization import (
    DiscretizationConfig,
    resolve_discretization,
)
from neurde.config.run_models import NeurdeRunConfig
from neurde.logging import NeurdeProcessLog
from neurde.logging.trackers.base import ExperimentTracker
from neurde.runtime.distributed.domain import build_domain_decomposition
from neurde.runtime.distributed.process import ProcessConfig
from neurde.simulation.files import SimulationFiles
from neurde.simulation.rollout_start import RolloutStart
from neurde.simulation.rollout_statistics import RolloutStatistics
from neurde.solver import get_solver_class
from neurde.solver.base import BaseSolver


def build_run_solver(
    run_cfg: NeurdeRunConfig,
    process_config: ProcessConfig,
    discretization: DiscretizationConfig,
    *,
    logger: NeurdeProcessLog,
    compile: bool,
) -> BaseSolver:
    """
    Build the eval-mode solver of a composed run on this rank.

    The function sets the default dtype of the run. It cuts the grid over the ranks as
    ``domain_decomposition`` asks. It keeps the grid whole when the config asks for none.
    It records the layout on ``process_config``.

    Args:
        run_cfg: The composed run config.
        process_config: The process and rank settings. The function sets its
            ``domain_decomposition``.
        discretization: The resolved discretization.
        logger: The process log of the run.
        compile: Whether to compile the solver with ``torch.compile``.

    Returns:
        The solver, in eval mode.

    Raises:
        ValueError: If the run has several ranks and the solver does not support domain
            decomposition.
    """
    solver_cls = get_solver_class(run_cfg.simulation.solver)
    if process_config.world_size > 1 and not solver_cls.supports_domain_decomposition:
        raise ValueError(
            f"{solver_cls.name} runs on a single rank: its step has no halo "
            "exchange, so a decomposed run would be wrong "
            f"(world_size={process_config.world_size})."
        )
    torch.set_default_dtype(run_cfg.precision.torch_dtype)
    process_config.domain_decomposition = build_domain_decomposition(
        global_grid=discretization.spatial.require_grid(),
        process_config=process_config,
        decomposition_config=run_cfg.domain_decomposition,
        periodic=run_cfg.simulation.boundary_conditions.is_periodic,
    )
    solver = build_solver(
        run_cfg,
        discretization=discretization,
        compile=compile,
        process_config=process_config,
        logger=logger,
        plots_config=run_cfg.plots,
    )
    solver.eval()
    return solver


def _roll_out(
    solver: BaseSolver,
    run_cfg: NeurdeRunConfig,
    start: RolloutStart,
    files: SimulationFiles,
    tracker: ExperimentTracker | None,
) -> RolloutStatistics:
    """
    Step the solver from the start and return what it did.

    The function refuses a rollout that stopped for a bad reason.
    ``RolloutStatistics.require_successful_stop`` raises ``RolloutAbortedError`` for it.

    Args:
        solver: The solver of the run.
        run_cfg: The composed run config.
        start: What the rollout begins from.
        files: Where the rollout writes.
        tracker: The experiment tracker. ``None`` tracks nothing and plots no iteration
            maps.

    Returns:
        The rollout statistics.
    """
    with torch.no_grad():
        t0 = time.time()
        control = start.control(solver, run_cfg, files, tracker)
        solver(start.initial.fields, control=control)
        stats = solver.rollout_stats
        generation_time_s = time.time() - t0
        solver.logger.info(
            "Rollout finished in %.1f s (stop_reason=%s, accepted=%s, rejects=%s)",
            generation_time_s,
            stats.stop_reason,
            stats.accepted_steps,
            stats.reject_count,
        )
        stats.require_successful_stop()
        if tracker is not None:
            tracker.log_run_scalars({"perf/generation_time_s": generation_time_s})
    return stats


def _finish_run(
    solver: BaseSolver, files: SimulationFiles, stats: RolloutStatistics
) -> None:
    """Drop the checkpoints of a rollout that ran to its end and publish its file."""
    log = solver.logger
    if files.checkpoints is not None and stats.interrupted_at_step is None:
        removed = files.checkpoints.cleanup()
        if removed:
            log.info("[data-gen] Cleaned up %d simulation checkpoint(s).", len(removed))
    if solver.process_config.is_master and files.saves and files.publish():
        log.info("Updated manifest for %s", files.rollout)


def generate_data_from_run_config(
    run_cfg: NeurdeRunConfig,
    process_config: ProcessConfig,
    *,
    compile: bool = True,
    tracker: ExperimentTracker | None = None,
) -> RolloutStatistics | None:
    """
    Run the simulate task for a composed Hydra run, for any solver family.

    The run has five phases:

    1. It names its files, and refuses a run that does not own its directory.
    2. It builds the solver. A run of several ranks with a solver that cannot
       decompose is refused here.
    3. It takes its start, which is a checkpoint of an earlier run or the case's initial
       condition.
    4. It rolls out.
    5. It files the result.

    The families differ in what the solver decides. The solver says how its rollout is
    bounded: a step count, or a physical end time for an adaptive step. It says what it
    records by default, and whether the run can be decomposed over ranks. The driver
    asks, and otherwise treats the families alike: one checkpoint directory, one resume,
    one manifest entry.

    Args:
        run_cfg: The composed run config.
        process_config: The process and rank settings.
        compile: Whether to compile the solver with ``torch.compile``.
        tracker: The experiment tracker. ``None`` tracks nothing.

    Returns:
        The rollout statistics, or ``None`` when a resumed run found its simulation
        already complete and took no step.
    """
    log = NeurdeProcessLog("neurde.simulation", process_config)
    log.info("Simulating case %s (task=simulate)", run_cfg.simulation.id)

    files = SimulationFiles.of(run_cfg, process_config)
    discretization = resolve_discretization(run_cfg.simulation.discretization)
    solver = build_run_solver(
        run_cfg, process_config, discretization, logger=log, compile=compile
    )
    if tracker is not None:
        tracker.log_run_scalars(solver.tracker_run_scalars())
    files.ensure()

    start = RolloutStart.of(solver, run_cfg, discretization, files.checkpoints)
    if start is None:
        return None
    stats = _roll_out(solver, run_cfg, start, files, tracker)
    _finish_run(solver, files, stats)
    return stats
