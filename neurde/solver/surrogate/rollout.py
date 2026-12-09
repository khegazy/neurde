# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The rollout of a learned surrogate.

Every network evaluation is an accepted step, so this rollout has the fixed-step shape.
A step count bounds the run, and the recorder reserves exactly that many slots. The
rollout opens the shared recorder, hands it the recording policy, and runs the same
accepted-step loop as the two physical families.

It is separate from ``neurde.solver.base.rollout`` because a physical trial needs what a
surrogate lacks. A surrogate has no physics frame to enter and leave, no halo debug and
no cell maps. It moves an obstacle only to keep the mask that its network reads. ``SurrogateSolver`` names this class as its
``rollout``.
"""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from typing import TYPE_CHECKING

from neurde.simulation.clock import step_of
from neurde.simulation.rollout_results import (
    resolve_rollout_return_dists,
    write_predictions_onto,
)
from neurde.simulation.rollout_state import (
    RolloutLimits,
    RolloutState,
    release_rollout,
)

if TYPE_CHECKING:
    from neurde.fields import Fields
    from neurde.simulation.rollout_control import RolloutControl
    from neurde.solver.base import BaseSolver


class SurrogateRollout:
    """One rollout of a learned surrogate through the shared host."""

    @contextmanager
    def session(
        self,
        solver: BaseSolver,
        fields: Fields,
        control: RolloutControl,
    ) -> Generator[tuple[RolloutState, Fields]]:
        """
        Open one rollout, for the caller to run the accepted-step loop inside.

        Entering the block opens the recorder and the output and states the limits of the
        loop. Leaving it installs the forecast on the carrier when the caller asked for one. If the block or the
        closing fails, the rollout aborts the recording and re-raises.

        Args:
            solver: The solver that owns the run.
            fields: The carrier to start from, in the case's units.
            control: What the invocation is asked to do.

        Yields:
            The open session and the carrier. The forecast is written onto the
            carrier when the block ends, if the caller asked for one.
        """
        pred_length = control.effective_pred_length()

        solver.ensure_rollout_time_observables(fields)
        # The tracks of the run are at the clock the rollout starts from.
        if solver.runtime_control is not None:
            solver.runtime_control_step_offset = step_of(fields.observables)
        solver.start_runtime_control(fields)
        output_device = control.recording_device(solver.numeric.device)

        # The clock above is the carrier's, in the case's units. The context then
        # moves for the whole loop -- each step's bracket finds it moved -- so the
        # parameters convert once per rollout rather than around every step; the
        # carrier still converts at each step, which is where it is handed over.
        session = RolloutState.open(solver)
        solver.rollout_state = session
        moved = solver.context.to_solver_units()
        try:
            rec = solver.recorder
            rec.record_policy = control.record_policy
            if control.save_results:
                rec.make_output_file(
                    solver.payload_for_file(fields.for_recording()),
                    control.save_dir,
                    control.save_config,
                    pred_length,
                    output_device,
                    process_config=solver.process_config,
                    io_config=solver.io_config,
                    output_path=control.output_path,
                    attributes=solver.file_attributes(control.save_config),
                    geometry=solver.recording_geometry(),
                    obstacles=solver.file_obstacles(),
                )
            else:
                rec.begin_rollout(
                    control.save_config, pred_length, io_config=solver.io_config
                )
            rec.initialize_recording(
                record_forecast=control.record_forecast,
                record_forecast_every=control.record_forecast_every,
                record_forecast_steps=control.record_forecast_steps,
                output_device=output_device,
            )
            rec.telemetry.mark_loop_start()

            session.limits = RolloutLimits(
                pred_length=pred_length, record_length=pred_length
            )
            session.save_results = control.save_results
            yield session, fields

            results_dists, results_variables = solver.merge_recording()
            results_dists = resolve_rollout_return_dists(
                results_dists,
                fields,
                solver.field_catalog.partition_names("dists"),
            )
            write_predictions_onto(fields, results_dists, results_variables)
        # Any exit, KeyboardInterrupt included, aborts the recorder; then re-raise.
        except BaseException:
            release_rollout(solver, failed=True)
            raise
        finally:
            release_rollout(solver, failed=False)
            if moved:
                solver.context.to_case_units()


__all__ = ["SurrogateRollout"]
