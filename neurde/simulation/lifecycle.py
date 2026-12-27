# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Resolve the checkpoint directory, stop a rollout, and write and read its checkpoints.

The solver and the accepted-step loop import these helpers. They read the walltime,
the checkpoint and the runtime-control modules, so the file sits in one layer with the
solver and ``neurde.runtime.control``. A lower simulation helper cannot import it.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch.distributed as dist

from neurde.checkpoints.simulation import (
    SimulationCheckpointPayload,
    SimulationCheckpoints,
    assert_checkpoint_units_match,
    load_simulation_checkpoint,
    save_simulation_checkpoint,
    validate_checkpoint_domain_decomposition,
)
from neurde.fields import Fields
from neurde.logging.log_tags import LogTag
from neurde.normalization import SOLVER_UNITS
from neurde.runtime.control.resume import RuntimeResumeState
from neurde.runtime.distributed.collectives import process_group_ready
from neurde.simulation.walltime import walltime_exhausted
from neurde.utils.device import get_device
from neurde.utils.signal_handler import shutdown_requested

if TYPE_CHECKING:
    from neurde.solver.base import BaseSolver


def resolve_rollout_checkpoints(solver: BaseSolver) -> SimulationCheckpoints | None:
    """
    Name the simulation checkpoints of the open rollout.

    They are the checkpoints of the simulation directory that the rollout saves in,
    which is the ``save_dir`` of the active gather recorder.

    Args:
        solver: The solver of the run.

    Returns:
        The checkpoints of this rank, or ``None`` when no rollout is open or it saves
        nothing.
    """
    recorder = solver.open_recorder()
    if recorder is None or not recorder.save_dir:
        return None
    return SimulationCheckpoints.in_simulation(
        recorder.save_dir,
        rank=solver.process_config.rank,
        world_size=solver.process_config.world_size,
    )


def should_preempt_rollout_for_walltime(solver: BaseSolver, t_step: int) -> bool:
    """
    Tell whether the remaining SLURM time is too short to go on.

    The time is too short when it is less than the estimated drain plus a step margin.
    ``io.async_drain`` controls the check
    (:class:`~neurde.config.components.async_drain.AsyncDrainConfig`).

    Args:
        solver: The solver of the run. It holds the rollout and the IO config.
        t_step: The accepted steps taken so far.

    Returns:
        True when the rollout must stop to drain before the hard kill.
    """
    recorder = solver.open_recorder()
    return walltime_exhausted(
        solver.io_config.async_drain,
        0.0 if recorder is None else recorder.async_drain_seconds(),
        1.0 if recorder is None else recorder.step_seconds(t_step),
    )


def maybe_stop_rollout_after_step(
    solver: BaseSolver,
    *,
    save_results: bool,
    t_step: int,
    pred_length: int,
) -> bool:
    """
    Decide whether the rollout stops after an accepted step, and log the stop.

    The rollout stops when it saves results and a shutdown was requested or the walltime
    budget is short. The function then records ``interrupted_at_step`` on the rollout
    statistics and logs a warning.

    Args:
        solver: The solver of the run.
        save_results: Whether the rollout writes results to disk.
        t_step: The accepted steps taken so far.
        pred_length: The rollout length that the warning prints as the step total.

    Returns:
        True when the loop must stop and drain the writer.
    """
    if not save_results:
        return False
    if not (
        shutdown_requested() or should_preempt_rollout_for_walltime(solver, t_step)
    ):
        return False

    solver.rollout_stats.interrupted_at_step = t_step
    if shutdown_requested():
        solver.logger.warning(
            "%s Graceful stop after simulation step=%s/%s "
            "(SIGINT/SIGUSR1/SIGTERM). "
            "Draining HDF5 async writer next; this can take minutes and the "
            "process will not respond to further signals until drain completes.",
            LogTag.ROLLOUT,
            t_step,
            pred_length,
        )
    else:
        solver.logger.warning(
            "%s Graceful stop after simulation step=%s/%s (SLURM walltime "
            "preempt). Draining HDF5 async writer next.",
            LogTag.ROLLOUT,
            t_step,
            pred_length,
        )
    return True


def _states_for_checkpoint(solver: BaseSolver) -> dict[str, Any]:
    """
    Collect what the components and the runtime-control engine own.

    The carrier holds no bookkeeping, because its clock is in the observables that the
    payload already writes. The state comes from the classes that own it. Every
    component that carries state across steps writes one section under ``components``.
    The runtime-control engine writes its resume slice beside them. A forced run that
    resumes without the carry of the forcing law has no forcing at all.

    Args:
        solver: The solver of the run.

    Returns:
        The checkpoint states, with the keys ``runtime`` and ``components`` when they
        have content.
    """
    payload: dict[str, Any] = {}
    runtime_resume = RuntimeResumeState.collect_from_solver(solver)
    if runtime_resume is not None:
        payload["runtime"] = runtime_resume.to_checkpoint()
    components = solver.checkpoint_component_states()
    if components:
        payload["components"] = components
    return payload


def write_simulation_checkpoint(
    solver: BaseSolver,
    fields: Fields,
    checkpoints: SimulationCheckpoints,
    *,
    sim_done: int,
    segment_pred_length: int,
    total_pred_length: int,
) -> Path:
    """
    Write the checkpoint of a solver at a global step.

    Args:
        solver: The solver of the run.
        fields: The carrier to save.
        checkpoints: The simulation checkpoints to write into.
        sim_done: The accepted steps done so far, those of earlier runs included.
        segment_pred_length: The steps of this run.
        total_pred_length: The steps of the whole simulation.

    Returns:
        The path of the file.
    """
    path = checkpoints.path(sim_done)
    save_simulation_checkpoint(
        path,
        fields,
        states=_states_for_checkpoint(solver),
        completed_sim_steps_global=sim_done,
        segment_pred_length=segment_pred_length,
        total_pred_length=total_pred_length,
        domain_decomposition=solver.context.layout,
        units=solver.context.units,
        data_normalization=solver.data_normalization.type,
    )
    return path


def read_simulation_checkpoint(
    solver: BaseSolver, path: Path
) -> SimulationCheckpointPayload:
    """
    Read a simulation checkpoint and check that this run can resume from it.

    The checkpoint must come from the same units and the same domain decomposition, or a
    ``ValueError`` says which differs. On a run of several ranks, every rank must hold a checkpoint, and all of them must be at
    the same step. The check is collective, so each rank calls the function.

    Args:
        solver: The solver of the run.
        path: The checkpoint file of this rank.

    Returns:
        The payload, with its tensors on the device of the run.

    Raises:
        RuntimeError: If ranks disagree on their checkpoints, or the process group is
            not ready for a multi-rank run.
    """
    process_config = solver.process_config
    payload = load_simulation_checkpoint(path, get_device(process_config.device))
    assert_checkpoint_units_match(
        payload, solver.context.units, solver.data_normalization.type
    )
    validate_checkpoint_domain_decomposition(
        payload.get("domain_decomposition"), solver.context.layout
    )
    world_size = process_config.world_size
    if world_size <= 1:
        return payload
    if not process_group_ready():
        raise RuntimeError(
            "Distributed simulation resume requires torch.distributed to be initialized."
        )
    gathered: list[dict[str, Any] | None] = [None for _ in range(world_size)]
    dist.all_gather_object(
        gathered,
        {
            "rank": process_config.rank,
            "path": path,
            "step": payload["completed_sim_steps_global"],
        },
    )
    reported = [item for item in gathered if item is not None]
    if len(reported) != world_size or any(item["path"] is None for item in reported):
        raise RuntimeError(
            f"Distributed simulation resume requires a checkpoint on every rank: {gathered!r}"
        )
    if len({int(item["step"]) for item in reported}) != 1:
        raise RuntimeError(
            "Distributed simulation checkpoints disagree on completed steps: "
            f"{gathered!r}"
        )
    return payload


def restore_simulation_checkpoint(
    solver: BaseSolver, payload: SimulationCheckpointPayload
) -> Fields:
    """
    Put what a checkpoint holds back where it belongs, and return its carrier.

    Each section goes back to the class that owns it: the carrier, the runtime control
    engine and the stateful components. It is the counterpart of
    :func:`write_simulation_checkpoint`.

    Args:
        solver: The solver of the run.
        payload: The payload that :func:`read_simulation_checkpoint` returned.

    Returns:
        The carrier of the checkpoint, in the frame the solver computes in.
    """
    fields = solver.make_fields(
        dists=payload["dists"],
        mesoscopic=payload["mesoscopic"],
        observables=payload["observables"],
        # A mid-rollout checkpoint was written after the entry conversion, so it is in
        # the frame the solver computes in.
        units=SOLVER_UNITS,
    )
    states = payload.get("states", {})
    runtime_resume = RuntimeResumeState.from_checkpoint(states.get("runtime"))
    if runtime_resume is not None:
        runtime_resume.apply_to_solver(solver, fields)
    solver.load_component_states(states.get("components", {}))
    return fields


def save_control_requested_simulation_checkpoint(
    solver: BaseSolver,
    fields: Fields,
    *,
    label: str,
    save_results: bool,
    accepted_step: int,
    pred_length: int | None,
    total_pred_length: int | None,
    resume_completed_sim_steps: int,
    record_length: int,
) -> None:
    """
    Write a simulation checkpoint when a control signal fires ``checkpoint: …``.

    The payload is the one of the interrupted saves. It includes
    :class:`~neurde.runtime.control.resume.RuntimeResumeState` when runtime control is
    active. If the rollout saves no results or has no checkpoint directory, the function
    logs a warning and writes nothing.

    Args:
        solver: The solver of the run.
        fields: The carrier to save.
        label: The label of the control action that asked for the checkpoint.
        save_results: Whether the rollout writes results to disk.
        accepted_step: The accepted steps taken in this run.
        pred_length: The steps of this run. ``None`` for a run bounded by an end time.
        total_pred_length: The steps of the whole simulation. ``None`` when unknown.
        resume_completed_sim_steps: The steps that earlier runs completed.
        record_length: The rollout length used when ``pred_length`` is ``None``.
    """
    checkpoints = resolve_rollout_checkpoints(solver)
    if not (save_results and checkpoints):
        solver.logger.warning(
            "%s checkpoint action %r ignored (no simulation directory)",
            LogTag.ROLLOUT.prefix,
            label,
        )
        return
    segment_length = pred_length or record_length
    path = write_simulation_checkpoint(
        solver,
        fields,
        checkpoints,
        sim_done=resume_completed_sim_steps + accepted_step,
        segment_pred_length=segment_length,
        total_pred_length=total_pred_length or segment_length,
    )
    solver.logger.info(
        "%s control checkpoint %s (label=%s, global_step=%s)",
        LogTag.ROLLOUT.prefix,
        path,
        label,
        resume_completed_sim_steps + accepted_step,
    )
