# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The state that one rollout keeps: recorder, telemetry, limits and cadence.

The solver, the accepted-step loop and the rollout entries of the solver families all
read this state. The file is separate so that they share one object that the entry opens
and the loop reads. The counters of the invocation are not here. The solver keeps them in
its ``RolloutStatistics``. The loop that advances them is in
:meth:`neurde.solver.base.solver.BaseSolver.forward`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from neurde.config.components.runtime_logging import resolve_rollout_logging
from neurde.logging.log_tags import LogTag
from neurde.runtime.distributed.collectives import gather_across_ranks
from neurde.simulation.cell_maps import (
    CellMapMeans,
    ResolvedCellMapsPolicy,
    cell_map_producers,
    resolve_cell_maps_policy,
)
from neurde.simulation.conservation import (
    attach_conservation_monitor,
    finalize_conservation_rollout,
)
from neurde.simulation.flops import flop_log_dict
from neurde.simulation.rollout_telemetry import (
    log_conservation_rollout_summary,
    log_rollout_component_summaries,
    log_rollout_memory_summary,
    log_rollout_perf_summary,
)
from neurde.simulation.statistics import SimulationStatistics

if TYPE_CHECKING:
    from neurde.fields import Fields
    from neurde.io.gather.recorder import ResultRecorder
    from neurde.logging.trackers.base import ExperimentTracker
    from neurde.simulation.protocols import CellMapFigureSink
    from neurde.simulation.rollout_control import RolloutControl
    from neurde.simulation.solver_runtime import SolverRuntime
    from neurde.solver.base import BaseSolver


@dataclass(slots=True)
class RolloutLimits:
    """
    What bounds this rollout.

    The end time is held twice because it answers two questions. The stop rule compares
    it with the carrier's lattice ``time``. A progress line prints it beside a time in
    the case's units.

    Args:
        pred_length: The accepted steps to take. ``None`` for a run bounded by an end
            time.
        t_end: The end time in lattice units, which is what the carrier's clock is in.
        t_end_case: The same end time as the case wrote it.
        max_accepted_steps: The cap on accepted steps. ``None`` sets no cap.
        record_length: The number of steps that the recorder lays its file out for.
            ``None`` lets the loop take ``pred_length``, then ``max_accepted_steps``,
            then 1.
    """

    pred_length: int | None = None
    t_end: float | None = None
    t_end_case: float | None = None
    max_accepted_steps: int | None = None
    record_length: int | None = None


@dataclass(slots=True)
class RolloutCadence:
    """
    How often the loop logs, syncs and records, resolved before it starts.

    Args:
        runtime_log_enabled: Whether the rollout writes its runtime log.
        compile_active: Whether ``torch.compile`` is active on the solver.
        perf_sync_every_n: The accepted-step cadence of the device sync that the timing
            needs. Zero never syncs.
        io_progress_every_n: The accepted-step cadence of the progress heartbeat.
        io_stats_every_n: The accepted-step cadence of the step-statistics reports.
        save_every_n: The accepted-step cadence of the recorded steps. At least 1.
        save_burst: The number of consecutive steps that each save records
            (``io.save_burst``).
    """

    runtime_log_enabled: bool = False
    compile_active: bool = False
    perf_sync_every_n: int = 0
    io_progress_every_n: int = 0
    io_stats_every_n: int = 0
    save_every_n: int = 1
    save_burst: int = 1

    @classmethod
    def resolve(cls, solver: BaseSolver) -> RolloutCadence:
        """
        Resolve how often the rollout logs, syncs, records and reports statistics.

        Args:
            solver: The solver whose runtime logging and IO configuration set the
                cadence.

        Returns:
            The cadence. Its ``compile_active`` is the one of the solver.
        """
        logging = resolve_rollout_logging(
            runtime_log_cfg=solver.runtime_logging,
            suppress_rollout_logs=solver.runtime.suppress_rollout_logs,
            logger=solver.logger,
            device=solver.numeric.device,
        )
        io_cfg = solver.io_config
        return cls(
            runtime_log_enabled=logging.runtime_log_enabled,
            compile_active=solver.compile_active,
            perf_sync_every_n=logging.perf_sync_every_n,
            io_progress_every_n=logging.io_progress_every_n,
            io_stats_every_n=logging.io_stats_every_n,
            save_every_n=max(1, int(io_cfg.save_every_n)),
            save_burst=io_cfg.save_burst,
        )


def release_rollout(solver: BaseSolver, *, failed: bool) -> None:
    """
    End the rollout that the solver has open.

    The function closes the recorder, releases the telemetry and clears the session. A
    rollout that fails midway has files open. With the async HDF5 writer it also has a
    non-daemon worker thread that waits on its queue. The recorder aborts first, so that
    the worker stops and the file gets the stamp ``failed``. This must happen while the
    session still names the recorder. Calling the function again after the session is
    cleared is safe.

    Args:
        solver: The solver whose rollout ends.
        failed: Whether the rollout failed. A failed rollout aborts its recorder.
    """
    rollout = solver.rollout_state
    if rollout is not None:
        if failed:
            rollout.recorder.abort_rollout_recording(status="failed")
        rollout.release_runtime_telemetry(solver.runtime)
    solver.rollout_state = None


@dataclass(slots=True)
class RolloutState:
    """
    One rollout's state: its recorder, its telemetry, its limits and its cadence.

    The solver opens it at rollout entry, holds it as ``rollout_state`` for the
    duration, and clears it after the summary logging. It holds the IO and the telemetry
    together with the limits and the cadence of the loop. The code that records a step
    and the code that takes it see each other without going through the solver.

    Args:
        solver: The solver of the rollout.
        recorder: The result recorder of the rollout.
        limits: What bounds the rollout.
        cadence: How often the loop logs, syncs and records.
        save_results: Whether the rollout writes results to disk.
        experiment_tracker: The tracker that receives the rollout's scalars. ``None``
            tracks nothing.
        suppress_rollout_logs: Whether the run suppresses the rollout logs.
        dd_stage_sync_debug: Whether the solver runs its domain-decomposition debug
            (``solver.runtime.dd_stage_sync_debug``).
        stats_log_every_n: The accepted-step cadence of the statistics, which each bag
            carries.
        cell_maps_policy: What the run keeps of the cell maps.
        cell_map_means: The running window means of the cell maps.
        cell_map_figures: Where the window-mean cell maps are drawn. ``None`` plots
            nothing.
        flops_enabled: Whether the rollout reports FLOPs.
        flop_steps: The accepted steps counted for the FLOP rate.
        reported_checks: The statuses at which each state check was reported, so that
            each is said once.
    """

    solver: Any
    recorder: ResultRecorder
    limits: RolloutLimits = field(default_factory=RolloutLimits)
    cadence: RolloutCadence = field(default_factory=RolloutCadence)
    save_results: bool = False

    experiment_tracker: ExperimentTracker | None = None
    suppress_rollout_logs: bool = False
    dd_stage_sync_debug: bool = False
    stats_log_every_n: int = 0
    cell_maps_policy: ResolvedCellMapsPolicy = field(
        default_factory=ResolvedCellMapsPolicy
    )
    cell_map_means: CellMapMeans = field(default_factory=CellMapMeans)
    cell_map_figures: CellMapFigureSink | None = None
    flops_enabled: bool = False
    flop_steps: int = 0
    reported_checks: dict[str, set[str]] = field(default_factory=dict)

    @classmethod
    def open(cls, solver: BaseSolver) -> RolloutState:
        """
        Start a rollout over a solver, with a recorder pointed at it.

        Args:
            solver: The solver of the rollout.

        Returns:
            The new state.
        """
        from neurde.io.gather.recorder import ResultRecorder

        run = cls(
            solver=solver,
            recorder=ResultRecorder(solver.context, solver.logger),
        )
        run.cadence.compile_active = solver.compile_active
        run.suppress_rollout_logs = solver.runtime.suppress_rollout_logs
        run.dd_stage_sync_debug = solver.runtime.dd_stage_sync_debug
        return run

    def begin_simulation_statistics(self, *, log_every_n: int) -> SimulationStatistics:
        """
        Give each reporting class its own bag, and remember the cadence.

        The ``log_every_n`` value travels with each bag. A component reads it as a cheap
        gate that says whether anyone is listening, before it does the reductions that a
        step metric needs.

        Args:
            log_every_n: The accepted-step cadence of the statistics.

        Returns:
            The bag of the solver.
        """
        self.stats_log_every_n = log_every_n
        solver = self.solver
        solver.simulation_statistics = SimulationStatistics(
            log_every_n=self.stats_log_every_n
        )
        return solver.simulation_statistics

    def note_cell_maps(self, fields: Fields, *, accepted_step: int) -> None:
        """
        Accumulate this step's per-cell maps.

        The method plots the window means when a plot is due.

        Args:
            fields: The carrier after the step.
            accepted_step: The accepted steps taken so far.
        """
        policy = self.cell_maps_policy
        if not policy.plot or self.cell_map_figures is None:
            return
        self.cell_map_means.accumulate(
            {
                producer.cell_map_key: fields.mesoscopic[producer.cell_map_key]
                for producer in cell_map_producers(self.solver)
                if producer.cell_map_key in fields.mesoscopic
            }
        )
        if not policy.should_plot_at(accepted_step):
            return
        means = self.cell_map_means.take()
        if means:
            self.cell_map_figures.log(
                means, prefix=policy.tracker_prefix, step=accepted_step
            )

    def stats_reporting_components(self) -> dict[str, SimulationStatistics]:
        """
        List every bag that this rollout would merge, by the class that owns it.

        Returns:
            The bag of each statistics owner that has one.
        """
        return {
            name: owner.simulation_statistics
            for name, owner in self.solver.statistics_owners().items()
            if owner.simulation_statistics is not None
        }

    def merged_step_stats(self) -> SimulationStatistics | None:
        """
        Merge the metrics of every reporting class on this rank into one bag.

        The per-step readers use this bag. The cadence log reports the latest sample of
        this rank. Each component name has exactly one owner, so the merge reproduces
        what a single shared bag held, including which sample is ``latest``.

        Returns:
            The merged bag, or ``None`` when no class reports.
        """
        bags = self.stats_reporting_components()
        if not bags:
            return None
        merged = SimulationStatistics(log_every_n=self.stats_log_every_n)
        for bag in bags.values():
            merged.merge(bag)
        return merged

    def pull_stats_window(self) -> SimulationStatistics | None:
        """
        Return the step statistics since the last pull, over every rank.

        The window starts over. The cadence log reports the statistics: each metric's
        mean over the steps of the window and the maxima over them, as one run-wide bag
        (:meth:`reduced_step_stats`). The call is a collective. Every rank calls it at
        each step of the statistics cadence.

        Returns:
            The run-wide bag of the window, or ``None`` when no rank reports.
        """
        window = self.reduced_step_stats()
        for bag in self.stats_reporting_components().values():
            bag.reset_window()
        return window

    def reduced_step_stats(self) -> SimulationStatistics | None:
        """
        Return the run's step statistics over every rank.

        The result is :meth:`merged_step_stats` of each rank, reduced
        (:meth:`SimulationStatistics.across_ranks`). The call is a collective, so every
        rank must call it at the same point. The end-of-rollout summaries and the
        heartbeat do so, on a cadence of accepted steps that every rank shares.

        Returns:
            The reduced bag, or ``None`` when no rank reports.
        """
        local = self.merged_step_stats()
        per_rank = gather_across_ranks(
            local, world_size=self.solver.process_config.world_size
        )
        reporting = [bag for bag in per_rank if bag is not None]
        return SimulationStatistics.across_ranks(reporting) if reporting else None

    def begin_simulation_flops(self, *, enabled: bool) -> None:
        """
        Turn the FLOP report of this rollout on or off.

        The modules count into their statistics either way. The rollout keeps the
        accepted-step count, because that is the rollout's fact and not any one
        component's. The run half divides the total by it to get a rate per step.

        Args:
            enabled: Whether the rollout reports FLOPs.
        """
        self.flops_enabled = enabled
        self.flop_steps = 0

    def note_flop_step(self) -> None:
        """Count one more accepted step for the FLOP rate, when counting is on."""
        if self.flops_enabled:
            self.flop_steps += 1

    def flop_metrics(self, stats: SimulationStatistics | None) -> dict[str, float]:
        """
        Return the FLOPs of every rank in ``stats`` as tracker scalars.

        The result is empty when counting is off, which is the same on every rank.

        Args:
            stats: The reduced step statistics (:meth:`reduced_step_stats`).

        Returns:
            The FLOP scalars by tracker key.
        """
        return flop_log_dict(stats, self.flop_steps) if self.flops_enabled else {}

    def begin_telemetry(self, control: RolloutControl) -> None:
        """
        Start what the rollout keeps while it runs.

        This opens the step statistics, the conservation monitor, the cell maps and
        the FLOP count. It also hands each statistics owner of the solver its own bag.

        Args:
            control: What the invocation is asked to do. It names the sink of the
                cell-map figures.
        """
        solver = self.solver
        cadence = self.cadence
        solver.enable_dd_debug(self.dd_stage_sync_debug)
        cell_maps_policy = resolve_cell_maps_policy(
            runtime_log_cfg=solver.runtime_logging,
            io_cfg=solver.io_config,
            plots_cfg=solver.plots_config,
            suppress_rollout_logs=solver.runtime.suppress_rollout_logs,
        )
        if cell_maps_policy.disabled_by_override and cadence.runtime_log_enabled:
            solver.logger.warning(
                "%sruntime_logging.store_cell_maps=false; disabling %s "
                "(set store_cell_maps=true to enable retention, IO, and/or plots).",
                LogTag.ROLLOUT.prefix,
                ", ".join(cell_maps_policy.disabled_by_override),
            )

        stats = self.begin_simulation_statistics(log_every_n=cadence.io_stats_every_n)
        solver.begin_step_statistics(log_every_n=cadence.io_stats_every_n)
        attach_conservation_monitor(
            solver,
            mass_observable=solver.physics.populations.mass_observable,
            log_every_n=cadence.io_stats_every_n,
            runtime_log_enabled=cadence.runtime_log_enabled,
        )
        self.cell_maps_policy = cell_maps_policy
        self.cell_map_figures = control.cell_map_figures
        self.experiment_tracker = control.experiment_tracker
        for owner in solver.statistics_owners().values():
            if owner is not solver:
                owner.simulation_statistics = SimulationStatistics(
                    log_every_n=stats.log_every_n
                )
        for producer in cell_map_producers(solver):
            producer.store_cell_maps = cell_maps_policy.store
        self.begin_simulation_flops(enabled=not self.suppress_rollout_logs)

    def log_loop_entry(self, bounds: str) -> None:
        """
        Log that the accepted-step loop starts, and that ``torch.compile`` is active.

        Nothing is logged when the rollout's runtime logging is off.

        Args:
            bounds: What bounds the rollout, as :meth:`RolloutBounds.describe` words it.
        """
        cadence = self.cadence
        if not cadence.runtime_log_enabled:
            return
        logger = self.solver.logger
        if cadence.compile_active:
            logger.info(
                "%s torch.compile is active -- the first steps run eagerly until the "
                "layout of the fields settles. The first compiled step then triggers "
                "tracing + kernel compilation (HIP/nvcc). This can take several "
                "minutes.",
                LogTag.ROLLOUT,
            )
        logger.info(
            "%s entering rollout loop: %s, save_results=%s, "
            "io.save_every_n (save cadence)=%s, progress_every_n=%s, "
            "sim_stats_every_n=%s",
            LogTag.ROLLOUT,
            bounds,
            self.save_results,
            cadence.save_every_n,
            cadence.io_progress_every_n,
            cadence.io_stats_every_n,
        )

    def report_summary(self, fields: Fields) -> None:
        """
        Report what the rollout did, once its loop has ended.

        The report holds the step statistics, FLOPs, memory and conservation of the run.
        It goes to the tracker as scalars and to the log as summaries. The conservation
        drift is settled before the scalars reach the tracker. The step statistics are
        reduced across ranks here, so every rank calls this.

        Args:
            fields: The carrier the rollout ended on.
        """
        solver = self.solver
        enabled = self.cadence.runtime_log_enabled
        merged_stats = self.reduced_step_stats()
        stats_summary = {} if merged_stats is None else merged_stats.to_summary_dict()

        summary_scalars: dict[str, float] = {}
        for component, data in stats_summary.items():
            for key, value in data.items():
                summary_scalars[f"sim_stats_summary/{component}/{key}"] = value
        summary_scalars.update(self.flop_metrics(merged_stats))
        mem_metrics = self.recorder.telemetry.memory_log_dict()
        summary_scalars.update(mem_metrics)
        summary_scalars.update(
            finalize_conservation_rollout(
                solver.runtime.conservation_monitor,
                accepted_step=solver.rollout_stats.accepted_steps,
                observables=fields.observables,
                runtime_log_enabled=enabled,
            )
        )
        monitor = solver.runtime.conservation_monitor
        if monitor is not None:
            solver.rollout_stats.mass_rel_drift = monitor.mass_rel_drift
        if summary_scalars and self.experiment_tracker is not None:
            self.experiment_tracker.log_run_scalars(summary_scalars)

        log_rollout_component_summaries(solver, enabled=enabled)
        log_conservation_rollout_summary(solver, enabled=enabled)
        log_rollout_memory_summary(solver, enabled=enabled, metrics=mem_metrics or None)
        if self.save_results:
            log_rollout_perf_summary(
                solver,
                sync_each_step=(self.cadence.perf_sync_every_n == 1),
                enabled=enabled,
            )

    def release_runtime_telemetry(self, runtime: SolverRuntime) -> None:
        """
        Clear the statistics bags and FLOP counts of this rollout from the modules.

        Args:
            runtime: The runtime state, whose conservation monitor the method clears.
        """
        self.stats_log_every_n = 0
        self.flops_enabled = False
        self.flop_steps = 0
        for owner in self.solver.statistics_owners().values():
            owner.simulation_statistics = None
        runtime.conservation_monitor = None

    def check_state(self, fields: Fields, accepted_step: int) -> str | None:
        """
        Run the physics and solver checks on the state after an accepted step.

        Each check is reported once for each status it reaches: as a warning for a WARN
        and as an error for a FAIL. In ``strict`` validation mode a FAIL ends the
        rollout. In ``warn`` mode a FAIL is only reported, as at startup. The checks are
        off when the physics is ``None`` or the validation mode is ``off``.

        Args:
            fields: The carrier after the step.
            accepted_step: The accepted steps taken so far.

        Returns:
            The stop reason ``solver_stopped:<check name>`` for a FAIL in ``strict``
            mode, else ``None``.
        """
        solver = self.solver
        mode = solver.context.units.system.validation
        physics = solver.physics
        if physics is None or mode == "off":
            return None
        stop_reason = None
        for check in (
            *physics.rollout_checks(fields),
            *solver.rollout_checks(fields),
        ):
            if check.status == "FAIL" and mode == "strict":
                stop_reason = f"solver_stopped:{check.name}"
            seen = self.reported_checks.setdefault(check.name, set())
            if check.status == "PASS" or check.status in seen:
                continue
            seen.add(check.status)
            if solver.logger is not None:
                log = (
                    solver.logger.error
                    if check.status == "FAIL"
                    else solver.logger.warning
                )
                log(
                    "%s%s %s at step=%s: %s. FIX: %s",
                    LogTag.ROLLOUT.prefix,
                    check.name,
                    check.status,
                    accepted_step,
                    check.message,
                    check.remediation,
                )
        return stop_reason


__all__ = [
    "RolloutCadence",
    "RolloutLimits",
    "RolloutState",
]
