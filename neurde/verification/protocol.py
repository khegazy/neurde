# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The in-process rollout protocol of a verification.

``in_process_rollout`` builds the solver of a verify run. It seeds the analytic state when
the protocol asks for it. It rolls out in the same process and collects the macroscopic fields
for the verifier of the case.

The file is separate from ``neurde.verification.run`` because the driver also loads hooks, scores
and writes the report. The rollout alone is what the tests of the protocol import. The file
imports the types of ``neurde.verification.load`` and nothing from ``run``, so the layers stay
one-directional.
"""

from __future__ import annotations

import types
from typing import TYPE_CHECKING

import torch

from neurde.config.common.discretization import resolve_discretization
from neurde.config.run_models import NeurdeRunConfig
from neurde.config.task_models import VerifyTaskConfig
from neurde.fields import Fields
from neurde.initialization.loader import run_initialize
from neurde.logging import NeurdeProcessLog
from neurde.runtime.distributed.process import ProcessConfig
from neurde.simulation.access import kinetic_solver_of
from neurde.simulation.rollout_control import RolloutControl
from neurde.simulation.run_from_config import build_run_solver
from neurde.verification.load import VerifyArtifacts

if TYPE_CHECKING:
    from neurde.solver.base import BaseSolver, KineticSolver


def _invoke_analytic_seed(
    solver: KineticSolver, fields: Fields, verify_module: types.ModuleType
) -> None:
    prepare = getattr(verify_module, "prepare_hold_analytic", None)
    if prepare is None:
        prepare = getattr(verify_module, "seed_analytic_gap", None)
    if prepare is None:
        raise AttributeError(
            "protocol requested analytic seeding but verify module has no "
            "prepare_hold_analytic / seed_analytic_gap"
        )
    prepare(solver, fields)


def in_process_rollout(
    run_cfg: NeurdeRunConfig,
    process_config: ProcessConfig,
    *,
    verify_module: types.ModuleType | None = None,
    logger: NeurdeProcessLog | None = None,
    compile: bool = False,
) -> tuple[BaseSolver, VerifyArtifacts]:
    """
    Build the solver, seed it for ``hold_analytic`` if asked, and roll out.

    The rollout uses ``save_results=False`` and ``record_forecast=False``. A long spin-up then
    keeps no device tape of size ``O(pred_length)``. The ``hold_analytic`` protocol always seeds
    the analytic state.

    Args:
        run_cfg: The composed run configuration. Its task must be a verify task.
        process_config: The process and device settings of the run.
        verify_module: The case module that holds ``prepare_hold_analytic`` or
            ``seed_analytic_gap``. Seeding requires it. ``None`` is valid for a protocol that
            does not seed.
        logger: The log of the run. ``None`` creates a ``neurde.verify`` log.
        compile: Whether to compile the solver.

    Returns:
        The solver after the rollout, and the artifacts for
        :func:`~neurde.verification.load.run_case_verify`.

    Raises:
        ValueError: If the task is not a verify task, if the case has no temporal grid, if
            ``task.steps`` is negative, or if seeding is requested and *verify_module* is
            ``None``.
    """
    task = run_cfg.task
    if not isinstance(task, VerifyTaskConfig):
        raise ValueError(
            f"in_process_rollout requires task.name='verify', got {task.name!r}"
        )
    protocol = task.protocol
    seed_analytic = task.seed_analytic
    if protocol == "hold_analytic":
        seed_analytic = True

    log = logger or NeurdeProcessLog("neurde.verify")
    discretization = resolve_discretization(run_cfg.simulation.discretization)
    solver = build_run_solver(
        run_cfg, process_config, discretization, logger=log, compile=compile
    )
    spatial_grid = discretization.spatial.require_grid()
    n_steps = (
        task.steps if task.steps is not None else discretization.temporal.require_grid()
    )
    if n_steps < 0:
        raise ValueError(f"task.steps must be >= 0, got {n_steps}")

    ic = run_initialize(kinetic_solver_of(solver), run_cfg, discretization)
    fields = ic.fields

    if seed_analytic:
        if verify_module is None:
            raise ValueError(
                f"protocol={protocol!r} requires a case verify module for seeding"
            )
        _invoke_analytic_seed(kinetic_solver_of(solver), fields, verify_module)

    if n_steps > 0:
        solver.runtime.suppress_rollout_logs = task.quiet
        rollout_ctx = RolloutControl(
            pred_length=n_steps,
            save_results=False,
            record_forecast=False,
            population_corrector=ic.population_corrector,
        )
        with torch.no_grad():
            solver(fields, control=rollout_ctx)

    observables = dict(kinetic_solver_of(solver).compute_observables(fields))

    artifacts: VerifyArtifacts = {
        "observables": observables,
        "spatial_grid": spatial_grid,
        "protocol": protocol,
        "steps": n_steps,
        "seed_analytic": seed_analytic,
    }
    if (drift := solver.rollout_stats.mass_rel_drift) is not None:
        artifacts["mass_rel"] = drift
    return solver, artifacts
