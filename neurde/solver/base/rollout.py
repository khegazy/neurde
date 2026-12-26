# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The rollout of a solver that takes physical trials.

It covers the entry, the recording, the accepted-step loop and the close.

Every kinetic family (lattice Boltzmann, finite-volume solver) runs one rollout. The
context moves into the solver's units, the carrier is converted and seeded, and the
run's statistics and recorder open. The accepted-step loop
(:meth:`neurde.solver.base.solver.BaseSolver.forward`) runs, and the output is merged and summarized.
The family states what differs in two places. One is the solver's hooks
(:meth:`~neurde.solver.base.solver.BaseSolver.begin_rollout`,
:meth:`~neurde.solver.base.solver.BaseSolver.enable_dd_debug` and others). The other is a
subclass of :class:`KineticRollout` that bounds the run differently. The finite-volume solver may end on a
physical time and reserves its time axis from an estimate.

The file is separate from ``kinetic_solver.py``, which names :class:`KineticRollout` as
its default ``rollout``. ``FiniteVolumeRollout`` and the refinement hierarchy import this file
too, and the entry code stays out of the solver class.
"""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import torch

from neurde.simulation.clock import step_of
from neurde.simulation.rollout_results import (
    resolve_rollout_return_dists,
    write_predictions_onto,
)
from neurde.simulation.rollout_state import (
    RolloutCadence,
    RolloutLimits,
    RolloutState,
    release_rollout,
)

if TYPE_CHECKING:
    from neurde.fields import Fields
    from neurde.simulation.rollout_control import RolloutControl
    from neurde.solver.base import BaseSolver
    from neurde.solver.base.kinetic_solver import KineticSolver


@dataclass(frozen=True, slots=True)
class RolloutBounds:
    """
    How far a rollout goes, and how many time slots its output reserves.

    Args:
        record_length: The time slots the loop writes into.
        total_slots: The time slots the output holds. It is the whole run's, and a
            resumed rollout takes the part that is left.
        pred_length: The accepted steps to take. ``None`` for a run bounded by an end
            time.
        t_end: The case's end time, when it bounds the run.
        max_accepted_steps: The cap on accepted steps of a run bounded by an end time.
    """

    record_length: int
    total_slots: int
    pred_length: int | None = None
    t_end: float | None = None
    max_accepted_steps: int | None = None

    def limits(self, solver: BaseSolver) -> RolloutLimits:
        """
        State the bounds as the accepted-step loop reads them.

        The end time is the case's. The carrier's clock is in lattice units, and the stop
        rule compares the two, so the loop also holds the end time in lattice units.

        Args:
            solver: The solver that converts the end time to lattice units.

        Returns:
            The limits of the loop.
        """
        t_end = (
            None
            if self.t_end is None
            else float(
                solver.scalar_to(
                    "time", torch.as_tensor(self.t_end, dtype=torch.float64)
                )
            )
        )
        return RolloutLimits(
            pred_length=self.pred_length,
            t_end=t_end,
            t_end_case=self.t_end,
            max_accepted_steps=self.max_accepted_steps,
            record_length=self.record_length,
        )

    def describe(self) -> str:
        """
        Describe what bounds the run, for the entry log.

        Returns:
            The end time and the step cap, or the step count.
        """
        if self.t_end is not None:
            return (
                f"t_end={self.t_end} (max_steps preempt cap={self.max_accepted_steps})"
            )
        return f"pred_length={self.pred_length}"


class KineticRollout:
    """
    The rollout of a kinetic solver that a step count bounds.

    Every accepted trial is an accepted step, and the recorder reserves exactly that
    many slots. A family whose run is bounded otherwise overrides :meth:`bounds` and the
    hooks that follow from it (:meth:`start_clock`, :meth:`open_output`,
    :meth:`merge_output` and :meth:`segment_steps`).
    """

    @contextmanager
    def session(
        self,
        solver: BaseSolver,
        fields: Fields,
        control: RolloutControl,
    ) -> Generator[tuple[RolloutState, Fields]]:
        """
        Open one rollout, for the caller to run the accepted-step loop inside.

        Entering the block enters the solver's units and converts the carrier. It seeds
        the populations, opens the recorder and the output, and states the limits and
        cadence of the loop. Leaving the block merges the output, reports, and saves a
        checkpoint if a signal interrupted the run. If the block or the closing fails,
        the rollout aborts the recording and re-raises.

        Args:
            solver: The solver that owns the run.
            fields: The carrier to start from, in the case's units or already in the
                solver's.
            control: What the invocation is asked to do.

        Yields:
            The open session and the seeded carrier. A forecast recorded in memory is
            put on the carrier when the block ends.
        """
        solver = cast("KineticSolver", solver)
        self.check_supported(solver, control)
        with self.in_solver_units(solver):
            solver.begin_rollout(fields, control)

            # The entry conversion: the case's numbers become the solver's. The
            # carrier says which system it is in, so a resumed rollout, already in
            # lattice units, passes through untouched.
            solver.normalize_units_data(fields, data=False)
            self.start_clock(solver, fields, control)

            # Seed F = Feq (+ optional analytic corrector) from an observable-only IC,
            # project the initial observables, and rebuild Feq from them without
            # overwriting F, so an analytic fneq survives. See
            # docs/utils/normalization.qmd, "Initialization policy".
            fields = solver.prepare_initial_state(
                fields,
                resume=control.resume_simulation,
                population_corrector=control.population_corrector,
            )
            bounds = self.bounds(solver, fields, control)

            cons_mon = solver.runtime.conservation_monitor
            if cons_mon is not None:
                cons_mon.seed(fields.observables)

            output_device = control.recording_device(solver.numeric.device)

            session = RolloutState.open(solver)
            session.cadence = RolloutCadence.resolve(solver)
            solver.rollout_state = session
            try:
                session.begin_telemetry(control)
                session.recorder.record_policy = control.record_policy
                self.open_output(solver, fields, control, bounds, output_device)
                if solver.refinement is not None:
                    solver.refinement.begin_recording(control, bounds, output_device)

                session.limits = bounds.limits(solver)
                session.save_results = control.save_results
                session.log_loop_entry(bounds.describe())
                yield session, fields

                self.merge_output(solver, fields, control, bounds)
                if solver.refinement is not None:
                    solver.refinement.end_recording()
                session.report_summary(fields)
                solver.save_interrupted_checkpoint(
                    fields,
                    save_results=control.save_results,
                    resume_completed_sim_steps=control.resume_completed_sim_steps,
                    interrupted_step=solver.rollout_stats.interrupted_at_step,
                    pred_length=self.segment_steps(solver, bounds),
                    total_pred_length=bounds.total_slots,
                )
            # Any exit, KeyboardInterrupt included, aborts the recorder; then re-raise.
            except BaseException:
                release_rollout(solver, failed=True)
                if solver.refinement is not None:
                    solver.refinement.abort_recording()
                raise
            finally:
                release_rollout(solver, failed=False)

    @contextmanager
    def in_solver_units(self, solver: BaseSolver) -> Generator[None]:
        """
        Hold the outermost bracket of the rollout.

        The context and the solver are in the solver's units inside it. The context
        moves into the solver's units before anything is derived from it. The derived
        values are the convection clock of the physics, then the grid-dependent
        transport scales that the forcing reads. The carrier is converted later, inside
        the bracket. On any exit, a resume and an exception included, the context goes
        back to the case's units with the derived values of the physics.

        Args:
            solver: The solver whose context and derived values the bracket moves.

        Yields:
            Nothing. The body of the ``with`` runs in the solver's units.
        """
        moved = solver.context.to_solver_units()
        try:
            solver.enter_solver_units()
            solver.refresh_spatial(moved=False)
            solver.runtime.dd_stage_sync_debug = solver.io_config.dd_stage_sync_debug
            solver.enable_dd_debug(solver.runtime.dd_stage_sync_debug)
            solver.dd_debug.stage("forward_enter")
            yield
        finally:
            solver.leave_solver_units()
            if moved:
                solver.context.to_case_units()

    # --- what a family bounds differently -------------------------------------------

    def check_supported(self, solver: BaseSolver, control: RolloutControl) -> None:
        """
        Refuse a run that this rollout cannot bound.

        This rollout takes a step count.

        The method also calls ``control.effective_pred_length``, which refuses a control
        without a step count.

        Args:
            solver: The solver that owns the run.
            control: What the invocation is asked to do.

        Raises:
            NotImplementedError: If the time stepping of the context is adaptive.
        """
        if solver.context.time.adaptive:
            raise NotImplementedError(
                f"discretization.temporal.type='adaptive' is not supported by "
                f"{type(solver).__name__}. Use a finite-volume case (``python -m "
                "neurde.apps.simulate sim=<group>/default``) or set "
                "temporal.type to 'provided'."
            )
        control.effective_pred_length()

    def bounds(
        self, solver: BaseSolver, fields: Fields, control: RolloutControl
    ) -> RolloutBounds:
        """
        Return what bounds this rollout, once the carrier is seeded.

        The step count is the effective ``pred_length`` of the control. The output holds
        the control's ``rollout_total_pred_length`` slots, or the step count when it has
        none.

        Args:
            solver: The solver that owns the run. This rollout ignores it.
            fields: The seeded carrier. This rollout ignores it.
            control: What the invocation is asked to do.

        Returns:
            The bounds of the rollout.
        """
        del solver, fields
        pred_length = control.effective_pred_length()
        total = (
            control.rollout_total_pred_length
            if control.rollout_total_pred_length is not None
            else pred_length
        )
        return RolloutBounds(
            pred_length=pred_length, record_length=pred_length, total_slots=total
        )

    def segment_steps(self, solver: BaseSolver, bounds: RolloutBounds) -> int:
        """
        Return the accepted steps of this rollout's segment of the output.

        Args:
            solver: The solver that owns the run. This rollout ignores it.
            bounds: The bounds of the rollout.

        Returns:
            The step count of the bounds.
        """
        del solver
        assert bounds.pred_length is not None
        return bounds.pred_length

    def start_clock(
        self, solver: BaseSolver, fields: Fields, control: RolloutControl
    ) -> None:
        """
        Give the carrier its clock, and start what the tracks drive at it.

        The clock, and what the tracks drive at it, come before anything evaluates the
        forcing law. Seeding the populations shifts them by the half force of the
        sources at the clock that the rollout starts from. That clock is the value of
        the tracks there and not the default of the law.

        Args:
            solver: The solver that owns the run.
            fields: The carrier to give the clock.
            control: What the invocation is asked to do. This rollout ignores it.
        """
        del control
        solver.ensure_rollout_time_observables(fields)
        if solver.runtime_control is not None:
            solver.runtime_control_step_offset = step_of(fields.observables)
        solver.start_runtime_control(fields)

    def open_output(
        self,
        solver: BaseSolver,
        fields: Fields,
        control: RolloutControl,
        bounds: RolloutBounds,
        output_device: torch.device,
    ) -> None:
        """
        Open the recorder on the output that this rollout writes.

        Args:
            solver: The solver that owns the run.
            fields: The seeded carrier.
            control: What the invocation is asked to do.
            bounds: The bounds of the rollout.
            output_device: The device that holds the recorded steps.
        """
        rec = solver.recorder
        if control.save_results:
            rec.make_output_file(
                solver.payload_for_file(fields.for_recording()),
                control.save_dir,
                control.save_config,
                bounds.record_length,
                output_device,
                process_config=solver.process_config,
                io_config=solver.io_config,
                resume_simulation=control.resume_simulation,
                resume_completed_sim_steps=control.resume_completed_sim_steps,
                total_pred_length=control.rollout_total_pred_length,
                output_path=control.output_path,
                attributes=solver.file_attributes(control.save_config),
                geometry=solver.recording_geometry(),
                obstacles=solver.file_obstacles(),
            )
        else:
            rec.begin_rollout(
                control.save_config,
                bounds.record_length,
                io_config=solver.io_config,
                resume_simulation=control.resume_simulation,
                resume_completed_sim_steps=control.resume_completed_sim_steps,
                total_pred_length=control.rollout_total_pred_length,
            )
        solver.dd_debug.stage("after_make_output_file")
        rec.initialize_recording(
            record_forecast=control.record_forecast,
            record_forecast_every=control.record_forecast_every,
            record_forecast_steps=control.record_forecast_steps,
            output_device=output_device,
        )
        rec.telemetry.update_memory_stats()

    def merge_output(
        self,
        solver: BaseSolver,
        fields: Fields,
        control: RolloutControl,
        bounds: RolloutBounds,
    ) -> None:
        """
        Close the output, and install the in-memory forecast when the caller asked.

        A rollout with ``record_forecast`` off leaves the carrier as the loop ended it:
        the last accepted state, which the next rollout continues. With it on, the
        forecast replaces the state on the carrier, one frame for each recorded step.

        Args:
            solver: The solver that owns the run.
            fields: The carrier that receives the recorded forecast.
            control: What the invocation is asked to do.
            bounds: The bounds of the rollout.
        """
        rec = solver.recorder
        rec.stage_rollout_finish_attrs(
            save_results=control.save_results,
            interrupted=solver.rollout_stats.interrupted_at_step is not None,
            accepted_steps=solver.rollout_stats.accepted_steps,
            pred_length=self.segment_steps(solver, bounds),
            total_pred_length=bounds.total_slots,
            resume_completed_sim_steps=control.resume_completed_sim_steps,
        )
        results_dists, results_variables = solver.merge_recording()
        results_dists = resolve_rollout_return_dists(
            results_dists,
            fields,
            cast("KineticSolver", solver).physics.populations.labels,
        )
        write_predictions_onto(fields, results_dists, results_variables)


__all__ = ["RolloutBounds", "KineticRollout"]
