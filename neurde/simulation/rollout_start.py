# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
What a rollout begins from: a resumed checkpoint or the case's initial condition.

``RolloutStart`` decides between the two and builds the carrier, for the simulate driver
and nothing else. It is a separate file so that the driver reads as the phases of a run.
It sits in the same layer as the driver because it paints the initial condition
(``neurde.initialization``) and stages the boundary of the case.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.distributed as dist

from neurde.checkpoints.simulation import SimulationCheckpoints
from neurde.config.common.discretization import DiscretizationConfig
from neurde.config.plain import to_plain_value
from neurde.config.run_models import NeurdeRunConfig
from neurde.fields import Fields
from neurde.initialization.context import InitializeContext, InitializeResult
from neurde.initialization.loader import run_initialize, stage_boundary
from neurde.logging import NeurdeProcessLog
from neurde.logging.trackers.base import ExperimentTracker
from neurde.runtime.distributed.collectives import all_reduce_scalar
from neurde.runtime.distributed.domain import slice_collection_to_local_domain
from neurde.runtime.distributed.layout import DomainDecomposition
from neurde.runtime.distributed.process import ProcessConfig
from neurde.runtime.hydra.simulate_save_config import simulate_save_config
from neurde.simulation.access import kinetic_solver_of
from neurde.simulation.files import SimulationFiles
from neurde.simulation.lifecycle import (
    read_simulation_checkpoint,
    restore_simulation_checkpoint,
)
from neurde.simulation.protocols import CellMapOverlayProvider
from neurde.simulation.rollout_control import RolloutControl
from neurde.simulation.walltime import format_wall_duration
from neurde.solver.base import BaseSolver
from neurde.viz.figures.cell_maps import CellMapFigures


def _log_ic_initialization(
    log: NeurdeProcessLog,
    *,
    run_cfg: NeurdeRunConfig,
    process_config: ProcessConfig,
    domain_decomposition: DomainDecomposition,
    spatial_grid: list[int],
    wall_s: float,
    ic_rank_local: bool | None,
) -> None:
    """Emit a master-only IC timing line with optional DD context."""
    wall_s = all_reduce_scalar(
        wall_s,
        op=dist.ReduceOp.MAX,
        world_size=process_config.world_size,
        device=process_config.device,
    )
    parts = [
        f"[data-gen] IC initialization {format_wall_duration(wall_s)}",
        f"sim={run_cfg.simulation.id}",
        f"grid={list(to_plain_value(spatial_grid))}",
    ]
    world_size = process_config.world_size
    if domain_decomposition.enabled:
        parts.extend(
            [
                f"world_size={world_size}",
                f"mesh_shape={list(domain_decomposition.mesh_shape)}",
                f"local_grid={list(domain_decomposition.local_grid)}",
                f"halo_widths={list(domain_decomposition.halo_widths)}",
            ]
        )
        if ic_rank_local is not None:
            parts.append(
                "ic_rank_local=true" if ic_rank_local else "ic_rank_local=false"
            )
    log.info("%s", " ".join(parts))


def initial_condition_is_rank_local(
    fields: Fields, domain_decomposition: DomainDecomposition
) -> bool:
    """
    Tell whether an initializer already built this rank's brick and not the grid.

    Most initializers paint the global grid, and the run slices it. The distributed
    homogeneous-turbulence initializer synthesises each rank's brick directly. Slicing
    that again would cut a brick out of a brick. The arrays say which case holds: the
    first one with a spatial shape has either the global grid or this rank's grid.

    Args:
        fields: The carrier that the initializer built.
        domain_decomposition: The layout, which holds the global and the local grid.

    Returns:
        True when the first array with a spatial shape has the local grid. Otherwise
        False.
    """
    global_grid = tuple(domain_decomposition.global_grid)
    local_grid = tuple(domain_decomposition.local_grid)
    D = len(global_grid)
    for value in (*fields.observables.values(), *fields.dists.values()):
        if not isinstance(value, torch.Tensor) or value.ndim < D:
            continue
        trailing = tuple(value.shape[-D:])
        if trailing == global_grid:
            return False
        if trailing == local_grid:
            return True
    return False


@dataclass(frozen=True)
class RolloutStart:
    """
    What a rollout begins from: the carrier and how far an earlier run got.

    `of` decides whether the run resumes from a simulation checkpoint or starts from the
    case's initial condition.

    Args:
        initial: The initial carrier, with the population corrector when there is one.
        pred_length: The steps still to take. ``None`` for an adaptive step, which runs
            to its end time.
        total_pred_length: The steps of the whole simulation, those an earlier run took
            included.
        resume_completed_sim_steps: The steps that earlier runs completed.
        resumed: Whether the rollout resumes from a simulation checkpoint.
    """

    initial: InitializeResult
    pred_length: int | None
    total_pred_length: int | None
    resume_completed_sim_steps: int = 0
    resumed: bool = False

    @classmethod
    def of(
        cls,
        solver: BaseSolver,
        run_cfg: NeurdeRunConfig,
        discretization: DiscretizationConfig,
        checkpoints: SimulationCheckpoints | None,
    ) -> RolloutStart | None:
        """
        Start a rollout from the checkpoint of an earlier run, or from the case.

        A run that saves results resumes when a simulation checkpoint of its rank is
        on disk. Any other run paints the initial condition. An adaptive step runs to
        the end time, and its ``temporal.grid`` only caps the steps, so it has no step
        count.

        Args:
            solver: The solver of the run.
            run_cfg: The composed run config.
            discretization: The resolved discretization.
            checkpoints: The simulation checkpoints of this rank. ``None`` when the run
                saves no results.

        Returns:
            The start of the rollout, or ``None`` when a checkpoint shows that the
            simulation took every step.
        """
        pred_length = (
            None
            if discretization.temporal.type == "adaptive"
            else discretization.temporal.require_grid()
        )
        if checkpoints is not None and (ckpt_path := checkpoints.latest()) is not None:
            return cls.resume(
                solver, run_cfg, discretization, ckpt_path, checkpoints, pred_length
            )
        return cls.fresh(solver, run_cfg, discretization, pred_length)

    def control(
        self,
        solver: BaseSolver,
        run_cfg: NeurdeRunConfig,
        files: SimulationFiles,
        tracker: ExperimentTracker | None,
    ) -> RolloutControl:
        """
        Describe the rollout that steps from this start and writes to *files*.

        The step counts and the corrector come from the start. The paths and whether the
        run saves come from *files*. A run that saves has no in-memory forecast: the
        recorder takes the file.

        Args:
            solver: The solver of the run. It gives the record policy and the overlays
                of the cell maps.
            run_cfg: The composed run config. The file stores its simulate config, and its
                ``plots`` block names the figure backend.
            files: Where the rollout writes.
            tracker: The experiment tracker. ``None`` tracks nothing and plots no
                cell maps.

        Returns:
            The control for ``solver(self.initial.fields, control=...)``.
        """
        saves = files.saves
        return RolloutControl(
            pred_length=self.pred_length,
            save_results=saves,
            save_dir=os.fspath(files.directory) if saves else "",
            save_config=simulate_save_config(run_cfg),
            output_path=os.fspath(files.rollout) if saves else None,
            resume_simulation=self.resumed,
            resume_completed_sim_steps=self.resume_completed_sim_steps,
            rollout_total_pred_length=self.total_pred_length,
            population_corrector=self.initial.population_corrector,
            cell_map_figures=(
                None
                if tracker is None
                else CellMapFigures(
                    tracker,
                    run_cfg.plots.backend,
                    overlays=(
                        solver.cell_map_overlays
                        if isinstance(solver, CellMapOverlayProvider)
                        else None
                    ),
                )
            ),
            record_policy=type(solver).default_record_policy(solver.context),
            experiment_tracker=tracker,
        )

    @classmethod
    def resume(
        cls,
        solver: BaseSolver,
        run_cfg: NeurdeRunConfig,
        discretization: DiscretizationConfig,
        ckpt_path: Path,
        checkpoints: SimulationCheckpoints,
        pred_length: int | None,
    ) -> RolloutStart | None:
        """
        Rebuild the rollout that a checkpoint left.

        If the checkpoint shows that the run took every step, the method cleans up the
        checkpoints and returns ``None``.

        Args:
            solver: The solver of the run.
            run_cfg: The composed run config.
            discretization: The resolved discretization.
            ckpt_path: The checkpoint file of this rank.
            checkpoints: The simulation checkpoints of this rank.
            pred_length: The steps of the whole simulation. ``None`` for an adaptive step.

        Returns:
            The start of the rollout, or ``None`` when the checkpoint had every step.
        """
        log = solver.logger
        log.info("[data-gen] Resuming from simulation checkpoint %s", ckpt_path)
        payload = read_simulation_checkpoint(solver, ckpt_path)
        done = payload["completed_sim_steps_global"]
        remaining = None if pred_length is None else pred_length - done
        if remaining is not None and remaining <= 0:
            log.info("[data-gen] Simulation already complete (%s steps).", pred_length)
            removed = checkpoints.cleanup()
            if removed:
                log.info(
                    "[data-gen] Cleaned up %d simulation checkpoint(s).", len(removed)
                )
            return None
        fields = restore_simulation_checkpoint(solver, payload)
        # The domain boundary is what the case asked for, staged on the solver after
        # the initial condition is painted; a resume paints none, and a solver
        # with no boundary has open faces.
        stage_boundary(
            fields,
            InitializeContext.from_run(run_cfg, discretization),
            solver=kinetic_solver_of(solver),
        )
        return cls(
            initial=InitializeResult(fields=fields),
            pred_length=remaining,
            total_pred_length=pred_length,
            resume_completed_sim_steps=done,
            resumed=True,
        )

    @classmethod
    def fresh(
        cls,
        solver: BaseSolver,
        run_cfg: NeurdeRunConfig,
        discretization: DiscretizationConfig,
        pred_length: int | None,
    ) -> RolloutStart:
        """
        Start a rollout from the case's initial condition.

        The initial condition is cut to the sub-domain of this rank when the run is
        decomposed.

        Args:
            solver: The solver of the run.
            run_cfg: The composed run config.
            discretization: The resolved discretization.
            pred_length: The steps of the whole simulation. ``None`` for an adaptive
                step.

        Returns:
            The start of the rollout.
        """
        process_config = solver.process_config
        domain_decomposition = solver.context.layout
        spatial_grid = discretization.spatial.require_grid()
        t0 = time.perf_counter()
        initial = run_initialize(kinetic_solver_of(solver), run_cfg, discretization)
        fields = initial.fields
        rank_local: bool | None = None
        if domain_decomposition.enabled:
            rank_local = initial_condition_is_rank_local(fields, domain_decomposition)
            if not rank_local:
                spatial_dims = len(spatial_grid)

                def local[T](value: T) -> T:
                    return slice_collection_to_local_domain(
                        value, domain_decomposition, spatial_dims
                    )

                fields = fields.replace(
                    dists=local(fields.dists),
                    mesoscopic=local(fields.mesoscopic),
                    observables=local(fields.observables),
                )
                # What the components carry is not on the carrier, so they are asked
                # separately.
                solver.localize_component_states(local)
        _log_ic_initialization(
            solver.logger,
            run_cfg=run_cfg,
            process_config=process_config,
            domain_decomposition=domain_decomposition,
            spatial_grid=spatial_grid,
            wall_s=time.perf_counter() - t0,
            ic_rank_local=rank_local,
        )
        return cls(
            initial=InitializeResult(
                fields=fields, population_corrector=initial.population_corrector
            ),
            pred_length=pred_length,
            total_pred_length=pred_length,
        )
