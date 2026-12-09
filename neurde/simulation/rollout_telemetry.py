# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The rollout telemetry of the accepted-step loop: heartbeats and summaries.

The loop and ``RolloutState`` import it. The LBM and finite-volume loops share it, so a heartbeat
reads the same for both. The reject suffix of a heartbeat line and the finish summary
come from the solver's :class:`~neurde.simulation.rollout_statistics.RolloutStatistics`.
The per-step component metrics live on
:class:`~neurde.simulation.statistics.SimulationStatistics`. The function
:func:`log_rollout_component_summaries` summarizes them.

A solver adds to the first line of its snapshot through ``rollout_snapshot_suffix``,
when it provides one. The lines themselves come from
:func:`~neurde.simulation.rollout_observable_snapshot.format_rollout_observable_snapshot_lines`.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from neurde.fields import Fields
from neurde.logging.log_tags import LogTag
from neurde.logging.stdio import NeurdeProcessLog
from neurde.simulation.clock import clock_in_case_units
from neurde.simulation.component_log import log_component_summary, log_tagged_block
from neurde.simulation.protocols import (
    RolloutObservableSnapshotSource,
    RolloutStepMetricsRecorder,
    SnapshotSuffixProvider,
)
from neurde.simulation.rollout_observable_snapshot import (
    format_rollout_observable_snapshot_lines,
)
from neurde.simulation.rollout_statistics import RolloutStatistics
from neurde.simulation.walltime import format_wall_duration
from neurde.utils.cadence import should_log_every_n_step

if TYPE_CHECKING:
    from neurde.solver.base import BaseSolver


def log_rollout_physics_snapshot(
    solver: BaseSolver,
    *,
    accepted_step: int,
    t: float,
    fields: Fields,
) -> None:
    """
    Emit the physics snapshot of the solver.

    The first line ends with the suffix of a solver that provides one
    (:class:`~neurde.simulation.protocols.SnapshotSuffixProvider`). The function logs
    nothing when there are no lines.

    Args:
        solver: The solver that reports the lines. It holds the process log.
        accepted_step: The accepted steps taken so far.
        t: The time, in the case's units.
        fields: The carrier after the step.
    """
    suffix = (
        solver.rollout_snapshot_suffix(accepted_step=accepted_step, t=t, fields=fields)
        if isinstance(solver, SnapshotSuffixProvider)
        else ""
    )
    lines = format_rollout_observable_snapshot_lines(
        solver, accepted_step=accepted_step, t=t, fields=fields, suffix=suffix
    )
    if not lines:
        return
    logger = solver.logger
    tag: LogTag | str = (
        f"[{solver.name}]"
        if isinstance(solver, RolloutObservableSnapshotSource)
        else LogTag.ROLLOUT
    )
    log_tagged_block(logger, tag, lines)


def record_rollout_step_metrics(
    solver: BaseSolver,
    *,
    accepted_step: int,
    fields: Fields,
) -> None:
    """
    Dispatch the per-step component metrics when the solver implements recording.

    Args:
        solver: The solver. The function does nothing unless it is a
            ``RolloutStepMetricsRecorder``.
        accepted_step: The accepted steps taken so far.
        fields: The carrier after the step.
    """
    if not isinstance(solver, RolloutStepMetricsRecorder):
        return
    solver.rollout_record_step_metrics(accepted_step=accepted_step, fields=fields)


@dataclass
class RolloutHeartbeatAnchors:
    """
    The wall-clock and reject-count anchors of the progress heartbeats.

    Each heartbeat reports the window since the previous one. The anchors mark where
    that window began.

    Args:
        wall_t0: The ``time.perf_counter()`` value at the start of the loop, in seconds.
        anchor_t: The ``time.perf_counter()`` value at the last heartbeat, in seconds.
        anchor_step: The accepted step of the last heartbeat.
        anchor_rejects: The reject count at the last heartbeat.
    """

    wall_t0: float
    anchor_t: float
    anchor_step: int = 0
    anchor_rejects: int = 0

    def elapsed_s(self, now: float) -> float:
        """
        Return the seconds from the start of the loop to *now*.

        Args:
            now: The ``time.perf_counter()`` value, in seconds.

        Returns:
            The elapsed wall-clock seconds.
        """
        return now - self.wall_t0

    def window(self, now: float, accepted_step: int) -> tuple[float, int]:
        """
        Return the window since the last heartbeat.

        Args:
            now: The ``time.perf_counter()`` value, in seconds.
            accepted_step: The accepted steps taken so far.

        Returns:
            The seconds and the accepted steps since the last heartbeat.
        """
        return now - self.anchor_t, accepted_step - self.anchor_step

    def recent_rejects(self, reject_count: int) -> int:
        """
        Return the rejects since the last heartbeat.

        Args:
            reject_count: The rejects of the whole run so far.

        Returns:
            The rejects of the current window, never negative.
        """
        return max(0, reject_count - self.anchor_rejects)

    def move_to(
        self, now: float, accepted_step: int, reject_count: int | None = None
    ) -> None:
        """
        Start the next window at a heartbeat.

        Args:
            now: The ``time.perf_counter()`` value of the heartbeat, in seconds.
            accepted_step: The accepted step of the heartbeat.
            reject_count: The reject count of the heartbeat. ``None`` keeps the last one.
        """
        self.anchor_t = now
        self.anchor_step = accepted_step
        if reject_count is not None:
            self.anchor_rejects = reject_count


def estimate_rollout_eta_s(
    *,
    elapsed_s: float,
    accepted_step: int,
    step_target: int | None,
    t_end_target: float | None,
    current_time: float,
    s_per_step: float,
    max_accepted_steps: int | None,
) -> float:
    """
    Estimate the remaining wall-clock time of the rollout.

    A run with an end time extrapolates in simulation time. A run with a step target
    extrapolates from the recent seconds per step.

    Args:
        elapsed_s: The wall-clock seconds since the loop started.
        accepted_step: The accepted steps taken so far.
        step_target: The accepted steps of a fixed-step run. ``None`` for an end-time
            run.
        t_end_target: The end time of an end-time run, in the case's units. ``None`` for
            a fixed-step run.
        current_time: The time reached, in the case's units.
        s_per_step: The wall-clock seconds per accepted step in the recent window.
        max_accepted_steps: The cap on accepted steps. ``None`` sets no cap.

    Returns:
        The remaining seconds, never negative. Zero when the run has no target.
    """
    if t_end_target is not None and current_time > 0.0:
        eta = elapsed_s * max(0.0, t_end_target - current_time) / current_time
        if max_accepted_steps is not None:
            cap_eta = s_per_step * max(0, max_accepted_steps - accepted_step)
            eta = min(eta, cap_eta)
        return max(0.0, eta)
    if step_target is not None:
        return s_per_step * max(0, step_target - accepted_step)
    return 0.0


def heartbeat_reject_suffix(
    stats: RolloutStatistics, anchors: RolloutHeartbeatAnchors
) -> str:
    """
    Return the run's and the window's rejects as a suffix of the timing line.

    Args:
        stats: The rollout statistics, which hold the reject and trial counts.
        anchors: The anchors of the last heartbeat.

    Returns:
        The suffix text. It is empty when nothing was refused.
    """
    if stats.reject_count <= 0:
        return ""
    reject_pct = 100.0 * stats.reject_count / max(1, stats.trial_attempts)
    suffix = (
        f" rejects={stats.reject_count} "
        f"({reject_pct:.1f}% of {stats.trial_attempts} trials)"
    )
    recent = anchors.recent_rejects(stats.reject_count)
    if recent > 0:
        suffix += f" recent_rejects={recent}"
    return suffix


def rollout_finish_summary(stats: RolloutStatistics, *, stop_reason: str) -> str:
    """
    Return the one-line summary of a finished rollout.

    Args:
        stats: The rollout statistics.
        stop_reason: The reason that the rollout stopped.

    Returns:
        The summary text.
    """
    parts = [
        f"finished: {stats.accepted_steps} accepted",
        f"{stats.trial_attempts} trials",
        f"stop={stop_reason}",
    ]
    if stats.reject_count > 0:
        reject_pct = 100.0 * stats.reject_count / max(1, stats.trial_attempts)
        parts.insert(1, f"{stats.reject_count} rejected ({reject_pct:.1f}%)")
    return ", ".join(parts)


def rollout_heartbeat_due(
    accepted_step: int,
    *,
    io_progress_every_n: int,
) -> bool:
    """
    Tell whether the accepted-step loop emits a progress heartbeat.

    Args:
        accepted_step: The accepted steps taken so far.
        io_progress_every_n: The accepted-step cadence of the heartbeat.

    Returns:
        True when ``accepted_step`` is above 1 and falls on the cadence.
    """
    return accepted_step > 1 and should_log_every_n_step(
        accepted_step, io_progress_every_n
    )


def log_rollout_warmup_step(
    solver: BaseSolver,
    *,
    anchors: RolloutHeartbeatAnchors,
    accepted_step: int,
    runtime_log_enabled: bool,
    compile_active: bool,
) -> None:
    """
    Log the wall time of the warm-up and re-anchor the heartbeat window.

    The warm-up ends with the first accepted step of an eager run. A compiled run
    steps eagerly until the layout of its carrier settles, so its warm-up ends with
    the first step that the compiled kernels ran, which pays the compile. The function
    synchronizes a CUDA device first, so the time is complete.

    Args:
        solver: The solver of the run.
        anchors: The anchors that the function moves to the step.
        accepted_step: The accepted step that ended the warm-up.
        runtime_log_enabled: Whether the rollout writes its runtime log.
        compile_active: Whether ``torch.compile`` is active. The log line then says that
            the time includes the compile.
    """
    device = solver.numeric.device
    if device is not None and device.type == "cuda":
        torch.cuda.synchronize(device)
    now = time.perf_counter()
    warmup_wall = anchors.elapsed_s(now)
    if runtime_log_enabled:
        what = (
            f"first compiled accepted step (step {accepted_step})"
            if compile_active
            else "first accepted step"
        )
        note = " (includes torch.compile)" if compile_active else ""
        solver.logger.info(
            "%s%s complete in %.2f s%s",
            LogTag.ROLLOUT.prefix,
            what,
            warmup_wall,
            note,
        )
    anchors.move_to(now, accepted_step)


def maybe_emit_rollout_heartbeat(
    solver: BaseSolver,
    *,
    fields: Fields,
    stats: RolloutStatistics,
    anchors: RolloutHeartbeatAnchors,
    accepted_step: int,
    step_target: int | None,
    t_end_target: float | None,
    runtime_log_enabled: bool,
    io_progress_every_n: int,
    max_accepted_steps: int | None = None,
) -> bool:
    """
    Emit the rollout progress, the physics snapshot and the perf tracker metrics.

    The function does nothing when no heartbeat is due.

    Args:
        solver: The solver. It holds the process log, the rollout session and the
            tracker, and it reports the physics snapshot.
        fields: The carrier after the step.
        stats: The rollout statistics.
        anchors: The anchors of the last heartbeat. The function moves them.
        accepted_step: The accepted steps taken so far.
        step_target: The accepted steps of a fixed-step run. ``None`` for an end-time
            run.
        t_end_target: The end time of an end-time run, in the case's units. ``None`` for
            a fixed-step run.
        runtime_log_enabled: Whether the rollout writes its runtime log.
        io_progress_every_n: The accepted-step cadence of the heartbeat.
        max_accepted_steps: The cap on accepted steps. ``None`` sets no cap.

    Returns:
        True when a heartbeat was emitted. The loop uses it to avoid a second progress
        header on the same step.
    """
    if not rollout_heartbeat_due(
        accepted_step, io_progress_every_n=io_progress_every_n
    ):
        return False

    now = time.perf_counter()
    interval_s, interval_steps = anchors.window(now, accepted_step)
    s_per_step = interval_s / max(1, interval_steps)
    elapsed_s = anchors.elapsed_s(now)
    current_time = clock_in_case_units(solver, fields.observables)[0]
    remaining_s = estimate_rollout_eta_s(
        elapsed_s=elapsed_s,
        accepted_step=accepted_step,
        step_target=step_target,
        t_end_target=t_end_target,
        current_time=current_time,
        s_per_step=s_per_step,
        max_accepted_steps=max_accepted_steps,
    )

    if runtime_log_enabled:
        if t_end_target is not None:
            pct = 100.0 * current_time / t_end_target if t_end_target > 0 else 0.0
            rollout_head = (
                f"accepted step={accepted_step} t={current_time:.6f}/"
                f"{t_end_target:.6f} ({min(pct, 100.0):.1f}%)"
            )
        else:
            rollout_head = f"accepted step={accepted_step}/{step_target}"
        rollout_tail = (
            f"elapsed={format_wall_duration(elapsed_s)} recent {interval_steps} "
            f"steps={format_wall_duration(interval_s)} ({s_per_step * 1000:.2f} "
            f"ms/step) eta={format_wall_duration(remaining_s)}"
            f"{heartbeat_reject_suffix(stats, anchors)}"
        )
        log_tagged_block(
            solver.logger,
            LogTag.ROLLOUT,
            [rollout_head, rollout_tail],
        )
        log_rollout_physics_snapshot(
            solver,
            accepted_step=accepted_step,
            t=current_time,
            fields=fields,
        )

    run = solver.rollout_state
    flops = (
        run.flop_metrics(run.reduced_step_stats())
        if run is not None and run.flops_enabled
        else {}
    )
    solver.log_tracker_metrics(
        {
            "perf/elapsed_s": elapsed_s,
            "perf/interval_s": interval_s,
            "perf/interval_steps": float(interval_steps),
            "perf/ms_per_step": s_per_step * 1000.0,
            "perf/steps_per_s": (1.0 / s_per_step if s_per_step > 0.0 else 0.0),
            "sim/accepted_step": float(accepted_step),
            "sim/t": current_time,
            **flops,
        },
        step=accepted_step,
    )

    anchors.move_to(now, accepted_step, stats.reject_count)
    return True


def log_rollout_finish_summary(
    logger: NeurdeProcessLog,
    stats: RolloutStatistics,
    *,
    stop_reason: str,
    enabled: bool = True,
) -> None:
    """
    Emit the ``[rollout] finished: …`` line when logging is on.

    Args:
        logger: The process log.
        stats: The rollout statistics.
        stop_reason: The reason that the rollout stopped.
        enabled: Whether to log.
    """
    if not enabled:
        return
    logger.info(
        "%s%s",
        LogTag.ROLLOUT.prefix,
        rollout_finish_summary(stats, stop_reason=stop_reason),
    )


def log_conservation_rollout_summary(
    solver: BaseSolver,
    *,
    enabled: bool = True,
    log_prefix: str = LogTag.ROLLOUT.prefix,
) -> None:
    """
    Emit the conservation ledger summary lines when monitoring was active.

    Args:
        solver: The solver of the run.
        enabled: Whether to log.
        log_prefix: The prefix of each line. The default is the rollout tag.
    """
    if not enabled:
        return
    mon = solver.runtime.conservation_monitor
    if mon is None:
        return
    logger = solver.logger
    for line in mon.summary_log_lines():
        logger.info("%s%s", log_prefix, line)


def log_rollout_component_summaries(
    solver: BaseSolver,
    *,
    enabled: bool = True,
    log_prefix: str = LogTag.ROLLOUT.prefix,
) -> None:
    """
    Emit the rollout-average summaries of all recorded components.

    Args:
        solver: The solver of the run.
        enabled: Whether to log.
        log_prefix: The prefix of the header line. The default is the rollout tag.
    """
    if not enabled:
        return
    logger = solver.logger
    run = solver.rollout_state
    sim_stats = None if run is None else run.reduced_step_stats()
    if sim_stats is None:
        return
    components = sim_stats.components(console_only=True)
    if not components:
        return
    logger.info("%scomponent summaries", log_prefix)
    for component in components:
        log_component_summary(
            logger, component, sim_stats.format_summary_lines(component)
        )


def log_rollout_memory_summary(
    solver: BaseSolver,
    *,
    enabled: bool = True,
    metrics: dict[str, float] | None = None,
) -> None:
    """
    Log the peak GPU and host memory after a rollout.

    The log does not depend on ``save_results``, so scaling runs with IO off still get
    console memory lines. The function delegates to
    :meth:`~neurde.io.gather.telemetry.RolloutTelemetry.print_memory_summary`.

    Args:
        solver: The solver of the run.
        enabled: Whether to log.
        metrics: The result of
            :meth:`~neurde.io.gather.telemetry.RolloutTelemetry.memory_log_dict`. Passing
            it avoids a second distributed reduction.
    """
    if not enabled:
        return
    recorder = solver.open_recorder()
    if recorder is None:
        return
    recorder.telemetry.print_memory_summary(metrics=metrics)


def log_rollout_perf_summary(
    solver: BaseSolver,
    *,
    sync_each_step: bool = True,
    enabled: bool = True,
) -> None:
    """
    Log the wall-time breakdown into compute and IO after ``merge_save_results``.

    The function delegates to
    :meth:`~neurde.io.gather.telemetry.RolloutTelemetry.print_perf_summary` of the active
    gather recorder. :func:`log_rollout_memory_summary` logs the memory peaks
    separately.

    Args:
        solver: The solver of the run.
        sync_each_step: Whether the loop synchronized the device on each step, which the
            summary notes.
        enabled: Whether to log.
    """
    if not enabled:
        return
    recorder = solver.open_recorder()
    if recorder is None:
        return
    recorder.telemetry.print_perf_summary(sync_each_step=sync_each_step)
