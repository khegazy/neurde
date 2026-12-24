# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define ``BaseSolver``, the family-neutral base of every solver.

``BaseSolver`` holds the context, the clock, the accept policy, the grid bookkeeping and
the hooks of the rollout loop. This file is separate from ``kinetic_solver.py`` because
``BaseSolver`` serves every family, a learned surrogate included. ``KineticSolver``
holds only what a velocity set needs.
"""

from __future__ import annotations

import abc
import time
from collections.abc import Callable, Collection, Mapping
from contextlib import AbstractContextManager
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, ClassVar

import torch

from neurde.checkpoints.site import NO_CHECKPOINTS, CheckpointSite
from neurde.config.components.plots import PlotsConfig
from neurde.config.tracks import control_track_kinds
from neurde.context.context import NeurdeContext
from neurde.fields import Fields, FieldValue, Signature
from neurde.fields.recording import RecordingPayload, RecordPolicy
from neurde.fields.variables.catalog import VariableCatalog
from neurde.io.rollout.geometry_metadata import assemble_recording_geometry
from neurde.io.rollout.run_attributes import run_attributes
from neurde.logging.log_tags import LogTag
from neurde.normalization import Normalize
from neurde.runtime.control.driven import driven_declarations
from neurde.runtime.control.engine import RuntimeControl
from neurde.runtime.distributed.debug import DdStageSync
from neurde.runtime.distributed.process import ProcessConfig
from neurde.simulation.clock import (
    advance_clock,
    clock_in_case_units,
    shared_step,
    time_of,
)
from neurde.simulation.component_log import component_log_tag, log_tagged_block
from neurde.simulation.exceptions import RolloutWalltimeExhaustedError
from neurde.simulation.lifecycle import (
    maybe_stop_rollout_after_step,
    resolve_rollout_checkpoints,
    save_control_requested_simulation_checkpoint,
    should_preempt_rollout_for_walltime,
    write_simulation_checkpoint,
)
from neurde.simulation.rollout_control import RolloutControl
from neurde.simulation.rollout_observable_snapshot import (
    find_nonfinite_rollout_observables,
)
from neurde.simulation.rollout_state import RolloutState
from neurde.simulation.rollout_statistics import RolloutStatistics
from neurde.simulation.rollout_telemetry import (
    RolloutHeartbeatAnchors,
    log_rollout_finish_summary,
    log_rollout_warmup_step,
    maybe_emit_rollout_heartbeat,
    record_rollout_step_metrics,
    rollout_heartbeat_due,
)
from neurde.simulation.scales import (
    check_lattice_unit_system,
    scale_report_of,
    startup_validation,
)
from neurde.simulation.solver_runtime import SolverRuntime
from neurde.simulation.stopping import (
    finalize_stop_reason,
    rollout_progress_spec,
    should_continue_rollout,
)
from neurde.solver.base.learned import LearnedComponent
from neurde.solver.base.protocols import Refinement, TimeSteppingPolicy
from neurde.solver.base.timestepping import FixedStep
from neurde.units.fluids import resolve_vapor_pressure
from neurde.utils.cadence import should_log_every_n_step, should_record_every_n_step
from neurde.utils.compile import compile_scope
from neurde.utils.nvtx import nvtx_range
from neurde.utils.signal_handler import shutdown_requested

if TYPE_CHECKING:
    from neurde.config.components.conservation_monitor import ConservationMonitorConfig
    from neurde.config.components.io import IOConfig
    from neurde.config.components.refinement import PatchConfig
    from neurde.config.components.runtime_control import RuntimeControlConfig
    from neurde.config.components.runtime_logging import RuntimeLoggingConfig
    from neurde.config.components.solver import SolverConfig
    from neurde.config.run_models import SolverRunConfig
    from neurde.grid.patch import Patch
    from neurde.io.gather.recorder import ResultRecorder
    from neurde.io.rollout.geometry_metadata import RecordingGeometry
    from neurde.lattice import Lattice
    from neurde.logging import NeurdeProcessLog
    from neurde.obstacles.case_obstacles import CaseObstacles
    from neurde.obstacles.geometry import BaseObstacle
    from neurde.physics_schemes.base.physics import BasePhysics
    from neurde.simulation.protocols import StatisticsOwner
    from neurde.simulation.rollout_entry import RolloutEntry
    from neurde.solver.base.obstacles import Obstacles
    from neurde.solver.base.protocols import ComponentState
    from neurde.units.scale_report import ScaleReport
    from neurde.units.validation import CheckResult, ValidationReport


@dataclass(frozen=True, slots=True)
class StepResult:
    """
    The outcome of one step.

    A step is one accepted step. A family that takes trials retries a refused one inside
    its own ``step``, so the loop never sees a trial. The loop reads how far time
    moved and how many trials were refused on the way. It also reads why a step that
    could not be taken stopped the run.

    Args:
        accepted: ``False`` only when the step could not be taken and the run has to
            stop.
        fields: The carrier that the step ended with. A refused trial may have restored
            it.
        dt: The time that the step advanced by. Zero for a step that was not taken.
        rejects: The trials refused on the way to this outcome.
        stop_reason: Why a step that was not taken stopped the run.
    """

    accepted: bool
    fields: Fields
    dt: float
    rejects: int = 0
    stop_reason: str | None = None


class BaseSolver(Normalize, abc.ABC):
    """
    The base of every solver, with the step and the run around it.

    The solvers are lattice Boltzmann, finite volume and learned surrogate. One accepted
    step is a sequence of trials that the time-stepping policy of the solver judges
    (:meth:`step`). A subclass implements :meth:`trial`. A family that never refuses a
    trial keeps the default policy, :class:`FixedStep`. Physical families inherit
    :class:`KineticSolver`, which supplies the collide/advect trial.

    What does not depend on how a trial is taken is also here, because a run has one
    object that holds both. The solver owns the unit system and the conversions out of
    it, the recorder and the rollout, the experiment tracker and the runtime-control
    engine. :meth:`advance` opens the normalization bracket and takes the step inside
    it. :meth:`forward` runs a rollout. :meth:`from_run` builds a solver of a family
    and binds it to its run.

    Every family takes the same arguments and reads from the run what it builds from. The
    run's normalization is the feature normalization of the solver.

    Args:
        run_cfg: The composed run config.
        context: The finished context that the solver is built on.
        process_config: The process and rank settings.
        obstacles: The case's obstacles at step zero, built once on the grid of the
            context. A family that has no use for them steps none.
        logger: The process log.
        site: The checkpoint site of a training run. The default keeps no files. A family
            with no learned part ignores it.
        channel_dependent: Whether the running statistics hold one number per channel
            and not one scalar per variable.

    Attributes:
        rollout: The class of the rollout orchestration of this family. The run half makes
            one instance for each solver, and the solver is where a family declares
            which one it runs under.
        name: The registry name, set by ``@register_solver``.
        supports_domain_decomposition: Whether a run of this family can be split over
            ranks, with a halo exchange in its step.
        settles_scales: Whether the run half builds the scale report of this family and
            checks it at startup. Lattice Boltzmann streams one cell per step, so its
            lattice units pin dx = dt = 1 and the report and the lattice fixed-point
            check describe it. A finite-volume mesh and a learned surrogate are not
            stepped that way.
        kinetic_method: Whether a rollout file describes the velocity set, the
            physics and the obstacles of this family. A family that steps on a velocity
            set does. A learned surrogate predicts the observables directly, so its files
            carry none of them, even when it binds a physics and a lattice to project
            the observables it extracts.
        context: The context of the run.
        logger: The process log.
        field_catalog: The catalog of the variables that a carrier of this solver holds.
        process_config: The process and rank settings.
        dd_debug: The stage trace of the halo exchange.
        rollout_stats: The statistics of the rollout in progress.
        settled_layouts: The layouts of a carrier that an accepted step returned
            unchanged. A compiled step runs eagerly on any other.
        physics: The physics of the solver. ``None`` for a family with none.
        lattice: The velocity set that this solver steps on. ``None`` for a family with
            none.
        obstacles: The obstacles that this solver steps. ``None`` for a family that
            steps none.
        runtime: The runtime state of the run.
        runtime_logging: The runtime-logging config.
        io_config: The IO config.
        plots_config: The plots config.
        rollout_entry: The rollout orchestration of this family, which ``forward``
            invokes.
        scale_report: The scale report. ``None`` until the solver settles the scales,
            and for a family that does not settle them.
        normalization_report: The startup validation report. ``None`` under the same
            conditions as ``scale_report``.
        runtime_control: The runtime-control engine. ``None`` when the run has none.
        conservation_monitor_config: The conservation monitor config. ``None`` when the
            run has none.
        control_stop_reason: The stop reason that a runtime-control action set. ``None``
            until one fires.
        control_checkpoint_request: The label of a checkpoint that runtime control asked
            for. The loop clears it after it saves.
        runtime_control_step_offset: The steps that runtime control adds to the accepted
            steps of a rollout. It starts at 0.
        rollout_state: The state of the open rollout. ``None`` outside a rollout.
        block_size: The steps of the clock that one accepted step advances. A block
            surrogate takes several.
        step_policy: The policy that decides whether a trial becomes an accepted step.
            It is ``FixedStep`` unless the family states its own.
        refinement: The refined patch that the grid of this solver carries. Its trial
            replaces the solver's own. ``None`` for a run on one grid.
    """

    rollout: ClassVar[type]
    name: ClassVar[str]
    supports_domain_decomposition: ClassVar[bool] = True
    settles_scales: ClassVar[bool] = False
    kinetic_method: ClassVar[bool] = False
    context: NeurdeContext
    logger: NeurdeProcessLog
    field_catalog: VariableCatalog
    process_config: ProcessConfig
    dd_debug: DdStageSync
    rollout_stats: RolloutStatistics
    settled_layouts: set[Signature]
    physics: BasePhysics[Any] | None
    lattice: Lattice | None
    obstacles: Obstacles[Any, Any] | None
    runtime: SolverRuntime
    runtime_logging: RuntimeLoggingConfig
    io_config: IOConfig
    plots_config: PlotsConfig
    rollout_entry: RolloutEntry
    scale_report: ScaleReport | None
    normalization_report: ValidationReport | None
    runtime_control: RuntimeControl | None
    conservation_monitor_config: ConservationMonitorConfig | None
    control_stop_reason: str | None
    control_checkpoint_request: str | None
    runtime_control_step_offset: int
    rollout_state: RolloutState | None
    block_size: int
    step_policy: TimeSteppingPolicy
    refinement: Refinement | None

    # -------------------------------------------------------------------------------- #
    #                                   CONSTRUCTION                                   #
    # -------------------------------------------------------------------------------- #

    def __init__(
        self,
        run_cfg: SolverRunConfig,
        *,
        context: NeurdeContext,
        process_config: ProcessConfig,
        obstacles: CaseObstacles,
        logger: NeurdeProcessLog,
        site: CheckpointSite = NO_CHECKPOINTS,
        channel_dependent: bool = False,
    ) -> None:
        super().__init__(
            normalization_type=run_cfg.normalization,
            channel_dependent=channel_dependent,
            context=context,
            logger=logger,
        )
        del obstacles, site
        self.logger = logger
        self.physics = None
        self.process_config = process_config
        self.dd_debug = DdStageSync(
            device=self.numeric.device, process_config=process_config
        )
        self.runtime = SolverRuntime()
        self.rollout_state = None
        self.scale_report = None
        self.normalization_report = None
        self.runtime_control = None
        self.conservation_monitor_config = None
        self.control_stop_reason = None
        self.control_checkpoint_request = None
        self.runtime_control_step_offset = 0
        self.block_size = 1
        self.rollout_stats = RolloutStatistics()
        self.settled_layouts = set()
        self.step_policy = FixedStep()
        self.refinement = None

    @classmethod
    def class_for(cls, solver_config: SolverConfig) -> type[BaseSolver]:
        """
        Return the class that builds the run of a solver block.

        A family with one class returns itself. A family that has a class for each model
        returns the class of the model.

        Args:
            solver_config: The solver block of the case.

        Returns:
            The class whose ``from_run`` builds the solver.
        """
        del solver_config
        return cls

    @classmethod
    def from_run(
        cls,
        run_cfg: SolverRunConfig,
        *,
        context: NeurdeContext,
        process_config: ProcessConfig,
        obstacles: CaseObstacles,
        logger: NeurdeProcessLog,
        site: CheckpointSite = NO_CHECKPOINTS,
        plots_config: PlotsConfig | None = None,
    ) -> BaseSolver:
        """
        Build the solver of this family on a finished context, and bind it to its run.

        The constructor of the family makes the solver from *run_cfg*. The run-level blocks
        then come from *run_cfg*: IO, runtime logging, runtime control and the conservation
        monitor. The method declares the variables of the run, seals the
        units of the context and settles the scales. The solver is ready to roll out
        when it returns.

        Args:
            run_cfg: The composed run config.
            context: The finished context, from ``build_context`` or, for a run
                described by a mesh, ``lattice_context``.
            process_config: The process and rank settings.
            obstacles: The case's obstacles at step zero, built once on the grid of the
                context. The solver steps those same objects.
            logger: The process log of the build.
            site: The checkpoint site of a training run. The default keeps no files.
            plots_config: The plots config. ``None`` uses the default ``PlotsConfig``.

        Returns:
            The solver. A run with out-of-plane components and a learned part raises
            ``NotImplementedError``.
        """
        logger.info(f"Building solver {run_cfg.simulation.solver.type}")
        solver = cls(
            run_cfg,
            context=context,
            process_config=process_config,
            obstacles=obstacles,
            logger=logger,
            site=site,
        )
        solver._bind_run(run_cfg, plots_config=plots_config)
        return solver

    def _bind_run(
        self, run_cfg: SolverRunConfig, *, plots_config: PlotsConfig | None
    ) -> None:
        """
        Take the run-level blocks of *run_cfg*, seal the context and settle the scales.

        Only :meth:`from_run` calls it, once, right after the constructor. The order is
        the one that the context needs. Runtime control and the variables of the run
        declare what they write before the units table is sealed. Settling the scales
        needs the physics' pressure convention, which exists once the solver is built.

        Args:
            run_cfg: The composed run config.
            plots_config: The plots config. ``None`` uses the default ``PlotsConfig``.

        Raises:
            NotImplementedError: If the run has out-of-plane components and a learned
                part.
        """
        context = self.context
        self.runtime_logging = run_cfg.runtime_logging
        self.io_config = run_cfg.io
        self.plots_config = plots_config or PlotsConfig()
        self.rollout_entry = type(self).rollout()
        fluid = context.units.system.density_fluid
        self.bind_cavitation_reference(
            vapor_pressure=resolve_vapor_pressure(
                fluid, si=context.units.system.si_factors
            ),
            fluid=fluid,
        )
        if context.grid.components != context.grid.D and (
            isinstance(self, LearnedComponent) or self.learned_components()
        ):
            raise NotImplementedError(
                f"the physics carries {context.grid.components} components on a "
                f"{context.grid.D}-D grid, and the learned parts read as many channels "
                "as the grid has axes: a run with out-of-plane components has no "
                "learned closure, collision or surrogate"
            )
        runtime_control = self.host_runtime_control(run_cfg.runtime_control)
        if runtime_control is not None:
            D = context.grid.D
            self.runtime_control = RuntimeControl.from_config(
                runtime_control,
                spatial_ndim=D,
                track_kinds=control_track_kinds(
                    runtime_control, run_cfg.simulation_name
                ),
            )
            driven, dimensions = driven_declarations(
                tuple(runtime_control.bindings), D=D
            )
            context.declare(driven, dimensions)
        self.declare_run_variables(
            runtime_logging=self.runtime_logging,
            io=self.io_config,
            plots=self.plots_config,
        )
        context.seal()
        self.refuse_unmet_reads(context.variables.catalog)
        if self.settles_scales:
            self._settle_scales()
        self.conservation_monitor_config = run_cfg.simulation.conservation_monitor
        # The weights go to the device of the run. The context already names it, so the
        # move does not override the numeric that every component shares.
        torch.nn.Module.to(self, self.numeric.device)
        self.log_built()

    @classmethod
    def default_record_policy(cls, context: NeurdeContext) -> RecordPolicy:
        """
        Return what a simulate run of this family writes to disk.

        It is every leaf, unless the family keeps fewer of the physics'.

        Args:
            context: The context of the run. It names the physics.

        Returns:
            The record policy.
        """
        del context
        return RecordPolicy()

    # -------------------------------------------------------------------------------- #
    #                                     THE STEP                                     #
    # -------------------------------------------------------------------------------- #

    # ``kwargs`` are the keywords of `RolloutControl.from_forward_kwargs`, twenty of them.
    def forward(
        self,
        fields: Fields,
        pred_length: int | None = 1,
        *,
        control: RolloutControl | None = None,
        **kwargs: Any,  # noqa: ANN401
    ) -> Fields:
        """
        Run one rollout: the accepted-step loop, inside the entry of this solver family.

        A :class:`RolloutControl` says what the invocation is asked to do. The
        :class:`~neurde.simulation.rollout_entry.RolloutEntry` of the family sets a
        rollout up and closes it. The entry states the limits and the cadence on the
        open :class:`~neurde.simulation.rollout_state.RolloutState`.

        The loop takes one accepted step for each repeat, through :meth:`advance`. It
        stops at ``pred_length`` accepted steps, at ``t_end`` or at
        ``max_accepted_steps``. It also stops on a shutdown signal, a control action,
        a non-finite observable, an exhausted walltime or a step that the solver could
        not take. A family that takes trials retries a refused one inside its own
        step, so the loop sees only accepted steps. The counts are the solver's
        :class:`~neurde.simulation.rollout_statistics.RolloutStatistics`, which the
        solver keeps as it steps.

        The call advances *fields* itself, and it does not copy it, because a copy of
        every observable on each call would cost the hot path. The steps rebind the
        entries of ``fields.observables`` (``density``, ``velocity``, the clock and the
        others) to new tensors, and the rollout adds the clock entries that the field
        lacks. So after the call the painted state is gone from *fields*, and a
        reference that you took from ``fields.observables`` before the call is not the
        stepped state. Clone what you need of the initial state before you call.
        Stepping the returned carrier again continues the clock, unless the call asked
        for the forecast (``record_forecast=True``). The forecast replaces the state on
        the carrier with the recorded frames. A caller that sets it reads them and does
        not step that carrier on.

        Args:
            fields: The carrier that the rollout starts from. The call changes it.
            pred_length: The accepted steps to take. ``control`` replaces it when given.
            control: What the invocation is asked to do. ``None`` builds it from
                ``pred_length`` and ``kwargs``.
            **kwargs: The keywords of ``RolloutControl.from_forward_kwargs``, used when
                ``control`` is ``None``.

        Returns:
            *fields* itself for the built-in solvers, advanced by the steps. It holds the
            last accepted state, and a second call continues from it. With
            ``record_forecast=True`` it holds the recorded forecast instead. The
            forecast has one frame per recorded step and starts after the first step,
            not at the seed. A variable that the record policy leaves out keeps its
            value after the last step.
        """
        if control is None:
            control = RolloutControl.from_forward_kwargs(
                pred_length=pred_length, **kwargs
            )
        self.rollout_stats.reset()
        if not control.resume_simulation:
            self.reset_component_states()
        with self.rollout_entry.session(self, fields, control) as (state, fields):
            pred_length = state.limits.pred_length
            t_end = state.limits.t_end
            max_accepted_steps = state.limits.max_accepted_steps
            record_length = state.limits.record_length
            save_results = state.save_results
            runtime_log_enabled = state.cadence.runtime_log_enabled
            compile_active = state.cadence.compile_active
            perf_sync_every_n = state.cadence.perf_sync_every_n
            io_progress_every_n = state.cadence.io_progress_every_n
            save_every_n = state.cadence.save_every_n
            save_burst = state.cadence.save_burst

            # What bounds the rollout, and the clocks the heartbeat and the progress lines read.
            if record_length is None:
                record_length = (
                    pred_length if pred_length is not None else max_accepted_steps or 1
                )

            stats = self.rollout_stats
            stop_reason = "target_reached" if t_end is not None else "completed"
            step_target, t_end_target = rollout_progress_spec(
                pred_length=pred_length,
                t_end=state.limits.t_end_case,
                max_accepted_steps=max_accepted_steps,
            )

            rec = self.recorder
            mark_start = rec.telemetry.mark_loop_start
            mark_start()
            _rollout_wall_t0 = rec.rollout_perf.wall_clock_t0 or time.perf_counter()
            heartbeat_anchors = RolloutHeartbeatAnchors(
                wall_t0=_rollout_wall_t0,
                anchor_t=_rollout_wall_t0,
            )
            warmed_up = False

            fields = self.start_runtime_control(fields)

            while should_continue_rollout(
                observables=fields.observables,
                accepted_step=stats.accepted_steps,
                pred_length=pred_length,
                max_accepted_steps=max_accepted_steps,
                t_end=t_end,
            ):
                # 1. A shutdown or a walltime preemption ends the rollout between steps.
                if save_results and stats.accepted_steps > 0:
                    if shutdown_requested() or should_preempt_rollout_for_walltime(
                        self, stats.accepted_steps
                    ):
                        stop_reason = "shutdown"
                        stats.interrupted_at_step = stats.accepted_steps
                        if runtime_log_enabled and self.logger is not None:
                            self.logger.warning(
                                "%sGraceful stop between accepted steps: "
                                "last completed step=%s.",
                                LogTag.ROLLOUT.prefix,
                                stats.accepted_steps,
                            )
                        break

                # 2. One accepted step, and the rejected trials it took.
                step_t0 = time.perf_counter()
                warm = fields.signature in self.settled_layouts or not compile_active
                result = self.advance(fields, t_end=t_end)
                fields = result.fields
                if not result.accepted:
                    assert result.stop_reason is not None
                    stop_reason = result.stop_reason
                    break
                if save_results:
                    if should_log_every_n_step(stats.accepted_steps, perf_sync_every_n):
                        torch.cuda.synchronize()
                    rec.rollout_perf.compute_s += time.perf_counter() - step_t0
                if rollout_heartbeat_due(
                    stats.accepted_steps, io_progress_every_n=io_progress_every_n
                ):
                    rec.telemetry.update_memory_stats()

                if warm and not warmed_up:
                    warmed_up = True
                    log_rollout_warmup_step(
                        self,
                        anchors=heartbeat_anchors,
                        accepted_step=stats.accepted_steps,
                        runtime_log_enabled=runtime_log_enabled,
                        compile_active=compile_active,
                    )

                # 3. Runtime control drives the new state; the clock advances after it.
                with nvtx_range("runtime_control"):
                    fields = self.advance_runtime_control(
                        fields, accepted_step=stats.accepted_steps
                    )

                # After runtime control, which was handed this clock value: a track is
                # evaluated at the start of the step it drives.
                advance_clock(fields.observables)
                self.derive_time_channels(fields)

                req = self.control_checkpoint_request
                if req is not None and save_results:
                    self.control_checkpoint_request = None
                    save_control_requested_simulation_checkpoint(
                        self,
                        fields,
                        label=str(req),
                        save_results=save_results,
                        accepted_step=stats.accepted_steps,
                        pred_length=pred_length,
                        total_pred_length=rec.total_pred_length,
                        resume_completed_sim_steps=rec.resume_completed_sim_steps,
                        record_length=record_length,
                    )

                # 4. The state is checked: non-finite observables, then the physics' own checks.
                with nvtx_range("nonfinite_check"):
                    nonfinite = find_nonfinite_rollout_observables(self, fields)
                if nonfinite:
                    if runtime_log_enabled and self.logger is not None:
                        detail = ", ".join(
                            f"{key} bad={bad}/{total}" for key, bad, total in nonfinite
                        )
                        self.logger.error(
                            "%snon-finite observables at step=%s: %s",
                            LogTag.ROLLOUT.prefix,
                            stats.accepted_steps,
                            detail,
                        )
                    stop_reason = "solver_stopped:nonfinite_observables"
                    break
                check_stop = state.check_state(fields, stats.accepted_steps)
                if check_stop is not None:
                    stop_reason = check_stop
                    break
                record_rollout_step_metrics(
                    self, accepted_step=stats.accepted_steps, fields=fields
                )

                # 5. The step is recorded.
                will_continue = (
                    self.control_stop_reason is None
                    and should_continue_rollout(
                        observables=fields.observables,
                        accepted_step=stats.accepted_steps,
                        pred_length=pred_length,
                        max_accepted_steps=max_accepted_steps,
                        t_end=t_end,
                    )
                )
                should_record = should_record_every_n_step(
                    stats.accepted_steps,
                    save_every_n,
                    burst=save_burst,
                    force_final=not will_continue,
                )
                if should_record and (save_results or rec.record_forecast):
                    try:
                        with nvtx_range("record"):
                            self.record_step(
                                rec,
                                stats.accepted_steps,
                                fields,
                                record_length,
                            )
                    except RolloutWalltimeExhaustedError:
                        stats.interrupted_at_step = stats.accepted_steps
                        stop_reason = "shutdown"
                        if self.logger is not None:
                            self.logger.warning(
                                "%sGraceful stop at accepted step=%s while waiting "
                                "on HDF5 async queue.",
                                LogTag.ROLLOUT.prefix,
                                stats.accepted_steps,
                            )
                        break

                # 6. What the step cost and how it went: flops, cell maps, heartbeat,
                # statistics, the conservation monitor.
                state.note_flop_step()

                state.note_cell_maps(fields, accepted_step=stats.accepted_steps)

                at_rollout_heartbeat = maybe_emit_rollout_heartbeat(
                    self,
                    fields=fields,
                    stats=stats,
                    anchors=heartbeat_anchors,
                    accepted_step=stats.accepted_steps,
                    step_target=step_target,
                    t_end_target=t_end_target,
                    runtime_log_enabled=runtime_log_enabled,
                    io_progress_every_n=io_progress_every_n,
                    max_accepted_steps=max_accepted_steps,
                )

                sim_stats = (
                    state.pull_stats_window()
                    if should_log_every_n_step(
                        stats.accepted_steps,
                        state.stats_log_every_n,
                        skip_nonpositive=True,
                    )
                    else None
                )
                if sim_stats is not None:
                    if (
                        runtime_log_enabled
                        and self.logger is not None
                        and not at_rollout_heartbeat
                    ):
                        if t_end_target is not None:
                            _sim_t = clock_in_case_units(self, fields.observables)[0]
                            _sim_pct = (
                                100.0 * _sim_t / t_end_target
                                if t_end_target > 0
                                else 0.0
                            )
                            self.logger.info(
                                "%sdiagnostics step=%s t=%.6f/%.6f (%.1f%%)",
                                LogTag.ROLLOUT.prefix,
                                stats.accepted_steps,
                                _sim_t,
                                t_end_target,
                                min(_sim_pct, 100.0),
                            )
                        else:
                            self.logger.info(
                                "%sdiagnostics step=%s/%s",
                                LogTag.ROLLOUT.prefix,
                                stats.accepted_steps,
                                step_target,
                            )
                    if runtime_log_enabled and self.logger is not None:
                        for component in sim_stats.console_components():
                            log_tagged_block(
                                self.logger,
                                component_log_tag(component),
                                sim_stats.to_log_lines(component),
                            )
                    self.log_tracker_metrics(
                        sim_stats.to_tracker_metrics(),
                        step=stats.accepted_steps,
                    )

                cons_mon = self.runtime.conservation_monitor
                if cons_mon is not None and cons_mon.should_sample(
                    stats.accepted_steps
                ):
                    cons_metrics = cons_mon.observe(
                        stats.accepted_steps,
                        fields.observables,
                        emit_log=runtime_log_enabled,
                    )
                    self.log_tracker_metrics(
                        cons_metrics,
                        step=stats.accepted_steps,
                    )

                # 7. A walltime stop after the step.
                if maybe_stop_rollout_after_step(
                    self,
                    save_results=save_results,
                    t_step=stats.accepted_steps,
                    pred_length=record_length,
                ):
                    stop_reason = "shutdown"
                    break

                # 8. A stop that runtime control asked for ends the rollout after the step has
                # been recorded: the step was accepted, so the file holds it as its last frame.
                if self.control_stop_reason is not None:
                    stop_reason = self.control_stop_reason
                    stats.stop_requested = True
                    break

            stop_reason = finalize_stop_reason(
                observables=fields.observables,
                accepted_step=stats.accepted_steps,
                stop_reason=stop_reason,
                pred_length=pred_length,
                max_accepted_steps=max_accepted_steps,
                t_end=t_end,
            )

            self.on_rollout_finished(rec, stop_reason=stop_reason, fields=fields)
            log_rollout_finish_summary(
                self.logger,
                stats,
                stop_reason=stop_reason,
                enabled=runtime_log_enabled,
            )
        return fields

    def advance(self, fields: Fields, *, t_end: float | None = None) -> StepResult:
        """
        Take one accepted step: the solver's physics inside the unit bracket.

        The rollout statistics of the solver count the step (``solver.rollout_stats``).
        A step that returns the layout of its carrier unchanged makes that layout a
        settled one (``solver.settled_layouts``), which a compiled step waits for. The
        bracket is here and not in :meth:`step`, because this method knows what
        system the case is written in. :meth:`step` only works in the system it was
        bound to.

        Args:
            fields: The carrier to step.
            t_end: The end time of the rollout in lattice units. ``None`` for a
                fixed-step run.

        Returns:
            The result of the solver's step.
        """
        with nvtx_range("step"):
            applied = self.normalize(fields)
            entered = fields.signature
            try:
                with self.kernel_compile_scope():
                    result = self.step(fields, t_end=t_end)
            finally:
                # `judge` can hand back a restored backup, so this undoes the
                # bracket on whatever the step actually ended with.
                self.denormalize(fields, applied)
        if result.accepted and result.fields.signature == entered:
            self.settled_layouts.add(entered)
        self.rollout_stats.note_step(accepted=result.accepted, rejects=result.rejects)
        for owner in self.statistics_owners().values():
            if owner.simulation_statistics is not None:
                owner.simulation_statistics.settle()
        return result

    def step(self, fields: Fields, *, t_end: float | None = None) -> StepResult:
        """
        Take one accepted step.

        The solver runs trials until the time-stepping policy takes one or gives up. A
        refused trial hands back the carrier it started from, so the next trial retries
        the same step. The conversion bracket belongs to :meth:`advance` and spans every trial. See
        :meth:`advance`.

        Args:
            fields: The carrier to step.
            t_end: The time a bounded run is heading for. An adaptive policy clips its
                last step to it. A fixed-step policy ignores it.

        Returns:
            The result. It is not accepted when the policy gave up, and it then names
            the reason.
        """
        time_left = None if t_end is None else t_end - time_of(fields.observables)
        self.step_policy.begin_step(time_left=time_left)
        refusals = self.step_policy if self.refinement is None else self.refinement
        rejects = 0
        while True:
            if self.refinement is None:
                accepted, fields = self.trial(fields)
            else:
                accepted, fields = self.refinement.trial(fields, time_left=time_left)
            if accepted:
                return StepResult(
                    accepted=True,
                    fields=fields,
                    dt=fields.observables["dt"],
                    rejects=rejects,
                )
            rejects += 1
            should_stop, reason = refusals.on_reject(consecutive_fails=rejects)
            refusals.log_reject(
                t=clock_in_case_units(self, fields.observables)[0],
                accepted_steps=self.rollout_stats.accepted_steps,
                fail_index=self.rollout_stats.reject_count + rejects,
            )
            if should_stop:
                return StepResult(
                    accepted=False,
                    fields=fields,
                    dt=0.0,
                    rejects=rejects,
                    stop_reason=reason,
                )

    @abc.abstractmethod
    def trial(self, fields: Fields) -> tuple[bool, Fields]:
        """
        Take one attempt at a step.

        The time-stepping policy decides whether it takes the attempt.

        Args:
            fields: The carrier that the attempt starts from.

        Returns:
            Whether the attempt is accepted, and the carrier. A refused attempt returns
            the carrier that it started from.

        Raises:
            NotImplementedError: Always. Each family implements it.
        """
        raise NotImplementedError

    def record_step(
        self,
        recorder: ResultRecorder,
        accepted_step: int,
        fields: Fields,
        pred_length: int,
    ) -> None:
        """
        Hand the snapshot of an accepted step to the recorder.

        A file takes the snapshot in the units of the case, and the geometry when it
        changed since the last frame. The in-memory forecast takes the snapshot as it is.

        Args:
            recorder: The result recorder of the rollout.
            accepted_step: The accepted step to record.
            fields: The carrier after the step.
            pred_length: The time slots that the loop writes into.
        """
        saving = recorder.save_results
        payload = self.recording_payload(fields, forecast=not saving)
        recorder.record_results(
            accepted_step,
            self.payload_for_file(payload) if saving else payload,
            pred_length,
            geometry=(
                self.recording_geometry()
                if saving and recorder.geometry_changed
                else None
            ),
        )

    def recording_payload(
        self, fields: Fields, *, forecast: bool = False
    ) -> RecordingPayload:
        """
        Take the snapshot of a carrier that the recorder keeps.

        A family overrides it to change what it records. The base class takes the leaves
        that the variable catalog marks as recorded.

        Args:
            fields: The carrier after an accepted step.
            forecast: Whether the snapshot is a step of the forecast that the rollout
                keeps in memory. A file records fewer variables than that forecast.

        Returns:
            The snapshot, in the units and the populations of the run.
        """
        return fields.for_recording(forecast=forecast)

    def on_rollout_finished(
        self,
        recorder: ResultRecorder,
        *,
        stop_reason: str,
        fields: Fields,
    ) -> None:
        """
        Store the stop reason and the forecast steps of a rollout.

        The method writes both into the rollout statistics.

        Args:
            recorder: The result recorder of the rollout.
            stop_reason: Why the rollout ended.
            fields: The final carrier. The base class ignores it.
        """
        del fields
        rollout = self.rollout_stats
        rollout.stop_reason = stop_reason
        rollout.recorded_forecast_steps = list(recorder.recorded_forecast_steps)

    # -------------------------------------------------------------------------------- #
    #                                  ROLLOUT SETUP                                   #
    # -------------------------------------------------------------------------------- #

    def begin_rollout(self, fields: Fields, control: RolloutControl) -> None:
        """
        Run what a family does at rollout entry.

        The units are entered and the carrier is not yet converted. The method does
        nothing by default.

        Args:
            fields: The carrier of the rollout.
            control: What the invocation is asked to do.
        """
        del fields, control

    def begin_step_statistics(self, *, log_every_n: int) -> None:
        """
        Switch on the extra measurements that a family makes of a step.

        They go beyond the statistics of its components. The rollout reports every
        *log_every_n* steps. The method does nothing by default.

        Args:
            log_every_n: The reporting cadence of the rollout, in accepted steps.
        """
        del log_every_n

    def prepare_initial_state(
        self,
        fields: Fields,
        *,
        resume: bool,
        population_corrector: Callable[..., Any] | None = None,
    ) -> Fields:
        """
        Prepare the initial carrier of a rollout before the first step.

        The carrier is in the solver's units. A family that seeds populations says how.
        By default the carrier is left as it is.

        Args:
            fields: The initial carrier.
            resume: Whether the rollout resumes from a checkpoint.
            population_corrector: The analytic population corrector of the initial
                condition. ``None`` for none.

        Returns:
            The carrier to start from.
        """
        del resume, population_corrector
        return fields

    def make_fields(
        self,
        *,
        dists: Mapping[str, FieldValue] | None = None,
        mesoscopic: Mapping[str, FieldValue] | None = None,
        observables: Mapping[str, FieldValue] | None = None,
        obstacles: Mapping[str, FieldValue] | None = None,
        units: str | None = None,
    ) -> Fields:
        """
        Build a catalog-backed carrier for this solver.

        The variables must be sealed. A call before that raises ``RuntimeError``. A
        porous medium publishes its fields into the observables.

        Args:
            dists: The populations, by name. ``None`` means none.
            mesoscopic: The mesoscopic fields, by name. ``None`` means none.
            observables: The observables, by name. ``None`` means none.
            obstacles: The obstacle fields, by name. ``None`` means none.
            units: The name of the unit system that tags the carrier. ``None`` uses the
                name of the context's unit system, or ``none`` when it has no name.

        Returns:
            The carrier.
        """
        medium = self.context.grid.porous_medium
        return Fields.build(
            catalog=self.field_catalog,
            dists=dists,
            mesoscopic=mesoscopic,
            observables=(
                observables if medium is None else medium.publish(observables or {})
            ),
            obstacles=obstacles,
            units=units
            if units is not None
            else (self.context.units.system.name or "none"),
            normalization_type="none",
        )

    def enter_solver_units(self) -> None:
        """
        Move what this solver derives from the parameters into the solver's units.

        The rollout entry calls it right after the context moved into the solver's
        units. It does nothing by default. A family with a physics moves the values of
        the physics.
        """

    def leave_solver_units(self) -> None:
        """Undo ``enter_solver_units``, before the context moves back at the exit."""

    # -------------------------------------------------------------------------------- #
    #                             TIME CHANNELS AND FACTS                              #
    # -------------------------------------------------------------------------------- #

    def reads_step(self) -> bool:
        """
        Tell whether the physics read the step of the rollout.

        Reading the step is more than reading the elapsed number of steps. The samples
        of a batch must then start at the same step.

        Returns:
            ``True`` when the physics read the step.
        """
        return False

    def derive_time_channels(self, fields: Fields) -> None:
        """
        Recompute the channels derived from ``time``.

        The loop advances the clock first. The base class does nothing.

        Args:
            fields: The carrier whose clock advanced.
        """
        del fields

    @property
    def convection_time_ref(self) -> float | torch.Tensor | None:
        """
        The convective crossing time of the solver.

        The value is ``None`` on learned families. ``KineticSolver`` overrides it.
        """
        return None

    def ensure_rollout_time_observables(self, fields: Fields) -> None:
        """
        Give the carrier its clock at rollout entry.

        Physical families override it. The base class does nothing.

        Args:
            fields: The carrier of the rollout.
        """
        del fields

    def fluid_mask(self) -> torch.Tensor | None:
        """
        Return the cells that hold fluid.

        What counts only those cells, such as a loss or an alarm, reads the mask.

        Returns:
            The mask, ``True`` where a cell holds fluid. ``None`` when every cell does.
        """
        return None

    @property
    def acts_on_clock(self) -> bool:
        """
        Whether the run acts on the clock, so that the samples of a batch must share it.

        Runtime-control tracks and a forcing law driven by the step act on the clock.
        Such a run takes its samples one at a time (:mod:`neurde.training.accumulation`).
        """
        return self.runtime_control is not None or self.reads_step()

    def _resolve_rollout_t0_index(
        self, observables: Mapping[str, FieldValue], *, dt: float
    ) -> int | torch.Tensor:
        """
        Return the step that a rollout starts from.

        The result is one int when the samples of the batch share the step. Otherwise it
        is one step per sample (:func:`~neurde.simulation.clock.start_clock`).

        Args:
            observables: The observables of the carrier.
            dt: The time step.

        Returns:
            The start step. It is ``0`` when the observables hold no clock.
        """
        if "time_index" in observables:
            return shared_step(torch.as_tensor(observables["time_index"]))
        if "time" in observables and dt > 0:
            return shared_step(torch.round(torch.as_tensor(observables["time"]) / dt))
        cref = self.convection_time_ref
        if "time_convection" in observables and cref is not None:
            return shared_step(
                torch.round(torch.as_tensor(observables["time_convection"]) * cref)
            )
        return 0

    # -------------------------------------------------------------------------------- #
    #                               RECORDING AND FILES                                #
    # -------------------------------------------------------------------------------- #

    def whole_populations(self, dists: Mapping[str, Any]) -> dict[str, Any]:
        """
        Return populations as a rollout file holds them.

        A family that stores a population as its departure from rest, for low
        precision, returns it whole. The default stores none, so it returns the populations as they are.

        Args:
            dists: The populations by label, each ``[B, Q, ...]`` with the time axis, if
                any, after ``Q``.

        Returns:
            A new mapping.
        """
        return dict(dists)

    def payload_for_file(self, payload: RecordingPayload) -> RecordingPayload:
        """
        Return a snapshot as a rollout file holds it.

        The file holds the whole populations, whatever the run stored, and every value in
        the units of the case. The snapshot of the in-memory forecast keeps the units and
        the populations of the run. The solver converts it once the rollout ends
        (:meth:`merge_recording`), to the same populations and units as the file.

        Args:
            payload: The snapshot, in the units and the populations of the run.

        Returns:
            A new snapshot. The input is unchanged.
        """
        mesoscopic = payload.mesoscopic
        dists = mesoscopic.get("dists")
        if isinstance(dists, dict):
            mesoscopic = {**mesoscopic, "dists": self.whole_populations(dists)}
        if self.normalization_type == "batch":
            return replace(payload, mesoscopic=mesoscopic)

        def case_units(bag: Mapping[str, Any]) -> dict[str, Any]:
            # A leaf that is an int, a str or a bool has no factor, and the conversion
            # passes it through. A registered name is still checked.
            converted = self.to_case_units(
                {k: v for k, v in bag.items() if not isinstance(v, Mapping)}
            )
            return {
                k: case_units(v) if isinstance(v, Mapping) else converted[k]
                for k, v in bag.items()
            }

        return replace(
            payload,
            observables=case_units(payload.observables),
            mesoscopic=case_units(mesoscopic),
            forcing=case_units(payload.forcing),
            obstacles=case_units(payload.obstacles),
            boundary=case_units(payload.boundary),
        )

    def file_attributes(
        self, save_config: Mapping[str, object] | None
    ) -> dict[str, str | int | float]:
        """
        Collect what a rollout file says about the run.

        Args:
            save_config: The config that the rollout saves with its results. Only a
                ``dict`` adds the reference metadata to the attributes.

        Returns:
            The identity, discretization, units, scales, solver and lattice of the run.
        """
        physics = self.physics if self.kinetic_method else None
        return run_attributes(
            self.context,
            solver_type=self.name,
            scale_report=self.scale_report,
            pressure_convention=(
                None if physics is None else physics.pressure_convention.recorded
            ),
            lattice=self.lattice if self.kinetic_method else None,
            save_config=save_config,
        )

    def file_obstacles(self) -> list[BaseObstacle] | None:
        """
        List the geometry of the obstacles that a rollout file records.

        Returns:
            The geometry of every obstacle, or ``None`` without obstacles.
        """
        return None if self.obstacles is None else self.obstacles.geometries()

    def merge_recording(self) -> tuple[dict[str, Any], dict[str, Any]]:
        """
        Close the output of the rollout, or merge its in-memory forecast.

        The recorder closes the file and returns nothing. This method then writes the
        visualization sidecar. Without a file, the recorder returns the forecast that it
        kept, and this method gives it the whole populations and the units of the case,
        in the precision that the run stored it in.

        Returns:
            The populations and the other variables of the forecast, as
            :meth:`~neurde.io.gather.recorder.ResultRecorder.merge_save_results` returns
            them. Both are empty when a file was written.
        """
        dists, variables = self.recorder.merge_save_results()
        self.recorder.write_viz_sidecar()
        stored = {key: value.dtype for key, value in dists.items()}
        dists = {
            key: value.to(stored[key]) if key in stored else value
            for key, value in self.whole_populations(dists).items()
        }
        if self.normalization_type != "batch":
            return self.to_case_units(dists), self.to_case_units(variables)
        return dists, variables

    def recording_geometry(self) -> RecordingGeometry:
        """
        Return the solid mask and the styled overlays of a rollout file.

        The file records them beside the fields. By default nothing is solid and nothing
        is drawn. A family with a boundary or an immersed obstacle says what it has.

        Returns:
            The recording geometry.
        """
        return assemble_recording_geometry(
            self.context.layout.local_grid, numeric=self.numeric
        )

    def recording_geometry_changed(self) -> None:
        """
        Tell the recorder that a remask or marker rebuild changed the geometry.

        The geometry is the masks and the overlays. The recorder stores it with the next
        frame that it writes. Nothing records outside a rollout.
        """
        if self.rollout_state is None:
            return
        self.rollout_state.recorder.note_geometry_changed()

    def open_recorder(self) -> ResultRecorder | None:
        """
        Return the recorder of the open rollout.

        Returns:
            The recorder, or ``None`` outside a rollout.
        """
        return None if self.rollout_state is None else self.rollout_state.recorder

    @property
    def recorder(self) -> ResultRecorder:
        """The open rollout's recorder, which exists only inside a rollout."""
        recorder = self.open_recorder()
        if recorder is None:
            raise RuntimeError("no active rollout session")
        return recorder

    # -------------------------------------------------------------------------------- #
    #                         CHECKPOINTS AND COMPONENT STATE                          #
    # -------------------------------------------------------------------------------- #

    def save_interrupted_checkpoint(
        self,
        fields: Fields,
        *,
        save_results: bool,
        resume_completed_sim_steps: int,
        interrupted_step: int | None,
        pred_length: int,
        total_pred_length: int,
    ) -> None:
        """
        Write the checkpoint of a rollout that a shutdown interrupted.

        A resume starts where the rollout stopped. The function writes nothing for a
        rollout that was not interrupted or does not save.

        Args:
            fields: The carrier to save.
            save_results: Whether the rollout writes results to disk.
            resume_completed_sim_steps: The steps that earlier runs completed.
            interrupted_step: The accepted step at which the shutdown interrupted the
                rollout. ``None`` when it did not.
            pred_length: The steps of this run.
            total_pred_length: The steps of the whole simulation.
        """
        checkpoints = resolve_rollout_checkpoints(self)
        if interrupted_step is None or not (save_results and checkpoints):
            return
        write_simulation_checkpoint(
            self,
            fields,
            checkpoints,
            sim_done=resume_completed_sim_steps + interrupted_step,
            segment_pred_length=pred_length,
            total_pred_length=total_pred_length,
        )

    def checkpoint_component_states(self) -> dict[str, dict[str, Any]]:
        """
        Collect what each component needs to resume, by the name it is known under.

        A component with nothing to carry writes nothing. The section names only what a
        resume has to put back.

        Returns:
            The checkpoint payload of each component that has one.
        """
        out: dict[str, dict[str, Any]] = {}
        for name, component in self.stateful_components().items():
            payload = component.checkpoint_state()
            if payload:
                out[name] = payload
        return out

    def load_component_states(self, payload: Mapping[str, Any]) -> None:
        """
        Hand each section back to the component it came from.

        A section for a component that this run does not have means that the run is
        configured differently from the one that wrote the checkpoint. The method says
        so and does not ignore it.

        Args:
            payload: The checkpoint sections, by component name.

        Raises:
            KeyError: If a section names a component that this run does not have.
        """
        components = self.stateful_components()
        for name, state in payload.items():
            component = components.get(name)
            if component is None:
                raise KeyError(
                    f"checkpoint carries state for {name!r}, which this run has "
                    f"no component for; it has {sorted(components)}"
                )
            component.load_checkpoint_state(state)

    def localize_component_states(
        self, slice_fn: Callable[[torch.Tensor], torch.Tensor]
    ) -> None:
        """
        Cut the tensor state of every component down to this rank's sub-domain.

        The entry slices the partitions of the carrier. The state of a component is not
        on the carrier, so the method has to ask each component. It walks the same list
        as the checkpoint.

        Args:
            slice_fn: The function that cuts one tensor down to this rank's sub-domain.
        """
        for component in self.stateful_components().values():
            component.localize_state(slice_fn)

    def reset_component_states(self) -> None:
        """
        Return every component to its just-built condition.

        A rollout that is not a resume starts cold. Without this call, a second rollout
        on the same solver would begin from the leftovers of the first. A maxent warm
        start would describe the state in which the last run *ended*, which is a guess
        for the wrong observables. The same call would then give two different answers.
        """
        for component in self.stateful_components().values():
            component.reset_state()

    def stateful_components(self) -> dict[str, ComponentState]:
        """
        Name everything that carries something from one step to the next.

        The names are the sections of a simulation checkpoint, so they are stable.
        Renaming one makes an existing checkpoint lose the state of that component. A
        family adds the components it has to what is here, which is none.

        Returns:
            The components, by name.
        """
        return {}

    def statistics_owners(self) -> dict[str, StatisticsOwner]:
        """
        Name every module that keeps step statistics and counts FLOPs.

        The statistics are those of a rollout. The solver's own entry comes first.

        Returns:
            The modules, by the name under which their bag is reported.
        """
        return {"solver": self}

    def learned_components(self) -> dict[str, LearnedComponent]:
        """
        Name the learned components that this solver holds besides itself.

        The names are the ones that the run's ``weights`` gives them, such as the label
        of a population or ``collision``. Whatever trains, loads, saves or sets the
        precision of the components of a run loops over this method. None enumerates the
        kinds.

        Returns:
            The components, by name.
        """
        return {}

    # -------------------------------------------------------------------------------- #
    #                                 RUNTIME CONTROL                                  #
    # -------------------------------------------------------------------------------- #

    def host_runtime_control(
        self, runtime_control: RuntimeControlConfig | None
    ) -> RuntimeControlConfig | None:
        """
        Return the runtime control that this solver applies.

        It is the run's, unless the solver has nothing that a track could drive.

        Args:
            runtime_control: The runtime control config of the run, or ``None`` for
                none.

        Returns:
            The runtime control of the run, or ``None`` for none.
        """
        return runtime_control

    @torch.compiler.disable
    def start_runtime_control(self, fields: Fields) -> Fields:
        """
        Drive the first step: apply the tracks at the clock the rollout starts from.

        Control otherwise runs after an accepted step, for the step after it. Without
        this call the first step would run on the case's own values, and the first value
        of a track would be one step late. The method applies only the tracks. Alarms
        and signals watch accepted steps. A family can evaluate its forcing before the
        loop, as the LBM does for its initial equilibrium. It then calls this method
        first, and the call of the loop at the same clock applies the same values again.

        Args:
            fields: The carrier that the rollout starts from.

        Returns:
            The carrier, with the tracks applied.
        """
        if self.runtime_control is None or not self.runtime_control.compiled_bindings:
            return fields
        t, dt = clock_in_case_units(self, fields.observables)
        self.runtime_control.apply_bindings(
            self,
            fields,
            t=t,
            accepted_step=self.runtime_control_step_offset,
            dt=dt,
        )
        return fields

    @torch.compiler.disable
    def advance_runtime_control(self, fields: Fields, *, accepted_step: int) -> Fields:
        """
        Apply the Hydra ``runtime_control`` tracks after an accepted step.

        A track drives the step that follows. The method hands it the clock that this
        step starts from, in the case's units: this step's start plus its ``dt``. The
        loop advances the carrier's clock to the same value right after. So a
        ``physical_time`` track and an ``accepted_step`` track agree on which step they
        drive.

        Args:
            fields: The carrier after the step.
            accepted_step: The accepted steps taken in this rollout.

        Returns:
            The carrier, with the tracks applied.
        """
        if self.runtime_control is None:
            return fields
        t, dt = clock_in_case_units(self, fields.observables)
        global_step = self.runtime_control_step_offset + accepted_step
        self.runtime_control.step(
            self,
            t=t + dt,
            accepted_step=global_step,
            fields=fields,
            dt=dt,
        )
        self.dd_debug.stage("after_runtime_control")
        with self.kernel_compile_scope():
            self.after_runtime_control(fields)
        return fields

    def after_runtime_control(self, fields: Fields | None = None) -> None:
        """
        Refresh anything that a runtime-control action may have invalidated.

        Args:
            fields: The carrier of the rollout, when the caller has one.
        """
        del fields

    # -------------------------------------------------------------------------------- #
    #                                    REFINEMENT                                    #
    # -------------------------------------------------------------------------------- #

    def refinement_patch(
        self, config: PatchConfig, *, periodic_axes: Collection[int]
    ) -> Patch:
        """
        Build the patch that a case asks for on the grid of this solver.

        The patch has the padding and the spanned axes that this family needs. The
        family refuses a patch that it cannot step.

        Args:
            config: The patch config of the case.
            periodic_axes: The axes of the coarse level that wrap.

        Returns:
            The patch.

        Raises:
            NotImplementedError: If the family does not refine its grid.
        """  # noqa: DOC202
        del config, periodic_axes
        raise NotImplementedError(f"{type(self).__name__} does not refine its grid")

    def refined_run[R: SolverRunConfig](self, run_cfg: R, patch: Patch) -> R:
        """
        Return the run of the solver that steps a patch.

        The run is this run on the cells of the padded patch, with what else this family
        changes.

        Args:
            run_cfg: The run config of the coarse level.
            patch: The padded patch.

        Returns:
            The run config of the patch.

        Raises:
            NotImplementedError: If the family does not refine its grid.
        """  # noqa: DOC202
        del run_cfg, patch
        raise NotImplementedError(f"{type(self).__name__} does not refine its grid")

    def refine(self, fine: BaseSolver, patch: Patch) -> None:
        """
        Carry a refined patch of this solver's grid.

        *fine* steps the patch. It is a solver of the same family,
        built on the padded patch (:meth:`refined_run`).

        Args:
            fine: The solver of the patch.
            patch: The padded patch.

        Raises:
            NotImplementedError: If the family does not refine its grid.
        """
        del fine, patch
        raise NotImplementedError(f"{type(self).__name__} does not refine its grid")

    # -------------------------------------------------------------------------------- #
    #                                CHECKS AND REPORTS                                #
    # -------------------------------------------------------------------------------- #

    def validation_checks(self, plan: ScaleReport) -> list[CheckResult]:
        """
        Run the startup checks that depend on how this solver steps.

        The rows follow those of the physics
        (:meth:`~neurde.physics_schemes.base.physics.BasePhysics.validation_checks`). The
        run half calls the method only for a family whose ``settles_scales`` is true.
        The default is no check.

        Args:
            plan: The scale report of the run.

        Returns:
            The check rows.
        """
        del plan
        return []

    def rollout_checks(self, fields: Fields) -> list[CheckResult]:
        """
        Check a rollout state that depends on how the solver holds populations.

        The checks cover the state of a running rollout. The default is no check. The
        checks are reported with
        :meth:`~neurde.physics_schemes.base.physics.BasePhysics.rollout_checks`, which
        covers the limits of the physics model. Both use the same
        :class:`~neurde.units.validation.CheckResult` rows.

        Args:
            fields: The carrier of the rollout.

        Returns:
            The check rows.
        """
        del fields
        return []

    def refuse_unmet_reads(self, catalog: VariableCatalog) -> None:
        """
        Refuse a run that reads a variable the sealed catalog lacks.

        The components of the run read the variable.

        The check is
        :meth:`~neurde.fields.variables.catalog.VariableCatalog.refuse_unmet_reads`. The
        base class does nothing. A family says what its components read.

        Args:
            catalog: The sealed variable catalog.
        """

    def declare_run_variables(
        self,
        *,
        runtime_logging: RuntimeLoggingConfig,
        io: IOConfig,
        plots: PlotsConfig,
    ) -> None:
        """
        Declare the variables that the run settings ask of this family.

        The settings are the logging, IO and plots settings. The run half calls it before
        it seals the units table. The base class declares none. A family that has
        components which publish variables on request declares them here.

        Args:
            runtime_logging: The runtime logging config.
            io: The IO config.
            plots: The plots config.
        """

    def log_built(self) -> None:
        """
        Log what was built, once the run half has bound it.

        A learned family logs its size.
        """

    def tracker_run_scalars(self) -> dict[str, float]:
        """
        Return how the run was normalized, as run-level scalars for a tracker.

        These are the ``units/*`` conversion factors and similarity parameters of the
        scale report, and the ``validation/*`` check values of the startup validation.
        Only numeric values go in, so an MLflow backend accepts them.

        Returns:
            The scalars by tracker key. Empty before the scales settle.
        """
        scalars: dict[str, float] = {}
        if self.scale_report is not None:
            scalars.update(self.scale_report.tracker_scalars())
        report = self.normalization_report
        if report is not None and report.results:
            scalars.update(
                {
                    key: float(value)
                    for key, value in report.to_dict().items()
                    if isinstance(value, (int, float)) and not isinstance(value, bool)
                }
            )
        return scalars

    def log_tracker_metrics(
        self,
        metrics: dict[str, float],
        *,
        step: int | None = None,
    ) -> None:
        """
        Log scalars to the tracker of the open rollout.

        The method does nothing when ``metrics`` is empty or no rollout is open with a
        tracker.

        Args:
            metrics: The scalars by tracker key.
            step: The accepted step of the scalars. ``None`` passes no step to the
                tracker.
        """
        rollout = self.rollout_state
        if not metrics or rollout is None or rollout.experiment_tracker is None:
            return
        rollout.experiment_tracker.log_metrics(metrics, step=step)

    def _settle_scales(self) -> None:
        """
        Build the run's scale report, check the lattice fixed point, validate.

        The solver exists by now, so the report carries the physics' pressure convention
        and reference from the start rather than being back-filled.
        """
        self.scale_report = scale_report_of(self)
        check_lattice_unit_system(self)
        self.normalization_report = startup_validation(self, self.scale_report)

    # -------------------------------------------------------------------------------- #
    #                                      ENGINE                                      #
    # -------------------------------------------------------------------------------- #

    def kernel_compile_scope(self) -> AbstractContextManager[None]:
        """
        Return the scope that :meth:`advance` runs an accepted step in.

        Where the run compiles, the kernels that have a compiled path take this scope
        (:func:`~neurde.utils.compile.compile_scope`). A family that scopes it more
        narrowly overrides the method.

        Returns:
            The context manager of the scope.
        """
        return compile_scope(self.compile_active)

    def enable_dd_debug(self, enabled: bool) -> None:
        """
        Switch the halo-exchange stage trace on or off for a rollout.

        Args:
            enabled: Whether the trace is on.
        """
        self.dd_debug.enabled = enabled

    def refresh_spatial(self, *, moved: bool) -> None:
        """
        Rebuild what this solver derives from ``context.grid``.

        The run half calls it after it settles the grid. The solver never holds the grid
        itself.

        Args:
            moved: Whether the context now describes a different grid.
        """
        del moved


__all__ = ["BaseSolver"]
