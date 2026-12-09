# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The rollout of a finite-volume run.

The file holds the reservation of the time axis and the end-time bound.

The file holds :class:`FiniteVolumeRollout`. A finite-volume run chooses its time step from the CFL
condition at every trial, so the run does not know how far it gets when it starts. An
end time or an accepted-step count bounds it. The recorder reserves a time axis from an
estimate and not from a fixed slot count. The rest is the kinetic rollout's
(:class:`~neurde.solver.base.rollout.KineticRollout`).

It is a separate file because ``FiniteVolumeSolver`` selects the class through its ``rollout``
class attribute, and no other solver uses it. It overrides the start of the clock for
adaptive steps. A merge into ``solver.py`` would put the recorder code in the step script.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, override

from neurde.io.gather.time_axis import run_max_steps
from neurde.simulation.clock import ensure_clock, start_clock, step_of
from neurde.solver.base.rollout import KineticRollout, RolloutBounds
from neurde.utils.tensor import dtype_eps

if TYPE_CHECKING:
    from collections.abc import Mapping
    from typing import Any

    import torch

    from neurde.config.components.io import IOConfig
    from neurde.fields import Fields
    from neurde.grid import TimeAxis
    from neurde.simulation.rollout_control import RolloutControl
    from neurde.solver.base import BaseSolver
    from neurde.solver.finite_volume.solver import FiniteVolumeSolver


def _slots_from_dt(t_end: float, dt: float, *, safety_factor: float = 1.25) -> int:
    """Return the accepted-step reservation of a CFL ``dt`` lower bound and a margin."""
    dt_safe = max(dt, dtype_eps(float))
    # +3: safety_factor headroom, the step that crosses ``t_end``, and rounding.
    return math.ceil(t_end / dt_safe * safety_factor) + 3


def estimate_io_time_slots(
    solver: FiniteVolumeSolver,
    time: TimeAxis,
    *,
    observables: Mapping[str, Any] | None = None,
    safety_factor: float = 1.25,
) -> int:
    """
    Return an upper bound on the time slots of an adaptive rollout to ``t_end``.

    The function takes the larger step count of two CFL lower bounds on ``dt``. The
    larger count reserves more slots.

    * **Rest lattice.** The bound is ``cfl * dx / v_max`` at ``u = 0`` and
      ``T = T_L``, where ``v_max`` is the largest lattice velocity component times
      ``sqrt(3)``. A shock can develop up to lattice speeds.
    * **Initial observables.** When *observables* is given, the bound is the step of
      :meth:`~neurde.solver.finite_volume.timestepping.policy.FiniteVolumeTimeStepping.compute_dt` on
      the initial ``u`` and ``T``. It catches high-speed initial data such as the
      Lax left state.

    The result is at least 1 and at most :func:`run_max_steps`. It is a reservation
    for the writer and not the expected sample count. The recorder trims unused
    slots after the rollout.

    When ``io.expandable_time_axis`` is set, the file has a resizable time axis.
    This is the default for gathers with an adaptive ``t_end``. The axis grows if
    the running minimum ``dt`` implies more steps than reserved. A resize changes
    metadata only and reads no full array. A good estimate keeps growth rare. The
    async write queue dominates the host RAM during a gather, at
    ``io.async_queue_memory_fraction`` times the snapshot size.

    Args:
        solver: The finite-volume solver. Its step policy, grid and lattice give the bounds.
        time: The time axis of the run. Its end time must be set.
        observables: The initial observables, with ``velocity`` and ``temperature``.
            ``None`` skips the second bound.
        safety_factor: The multiplier on each step count.

    Returns:
        The number of time slots to reserve.

    Raises:
        ValueError: If ``time.end_time`` is ``None``.
    """
    t_end = time.end_time
    if t_end is None:
        raise ValueError("adaptive IO estimate requires discretization.temporal.length")
    cfl = solver.step_policy.cfl
    dx = solver.context.grid.dx
    # The finite-volume solver Eq. 3 at T/T_L = 1 and u = 0: a conservative bound on max |c_i|.
    v_max = float(solver.lattice.velocities.abs().max().item()) * math.sqrt(3.0)
    dt_rest = cfl * dx / v_max
    estimate = _slots_from_dt(t_end, dt_rest, safety_factor=safety_factor)

    if observables is not None:
        dt_ic = float(solver.step_policy.compute_dt(observables=observables))
        estimate = max(
            estimate, _slots_from_dt(t_end, dt_ic, safety_factor=safety_factor)
        )

    estimate = min(estimate, run_max_steps(time))
    return max(estimate, 1)


def resolve_io_time_slots(
    solver: FiniteVolumeSolver,
    time: TimeAxis,
    io_cfg: IOConfig,
    *,
    observables: Mapping[str, Any] | None = None,
) -> int:
    """
    Return the time-axis length for :meth:`ResultRecorder.make_output_file`.

    The length is :func:`run_max_steps` when ``io.adaptive_time_slots`` is off.
    Otherwise it is the estimate of :func:`estimate_io_time_slots`.

    Args:
        solver: The finite-volume solver.
        time: The time axis of the run.
        io_cfg: The ``io:`` block.
        observables: The initial observables, as :func:`estimate_io_time_slots` reads
            them.

    Returns:
        The number of time slots to reserve.
    """
    if not io_cfg.adaptive_time_slots:
        return run_max_steps(time)
    return estimate_io_time_slots(solver, time, observables=observables)


class FiniteVolumeRollout(KineticRollout):
    """The adaptive finite-volume rollout, either to a time or for a step count."""

    @override
    def check_supported(self, solver: BaseSolver, control: RolloutControl) -> None:
        """Accept both bounds, an end time and a step count."""

    @override
    def start_clock(
        self, solver: BaseSolver, fields: Fields, control: RolloutControl
    ) -> None:
        """Start the clock from zero, from a checkpoint or from a running sum."""
        observables = fields.observables
        if control.pred_length is None and not control.resume_simulation:
            # A run bounded by an end time counts from zero. No step has a size yet.
            start_clock(
                observables,
                index=0,
                dt=0.0,
                dtype=solver.numeric.dtype,
                device=solver.numeric.device,
            )
            start_step = 0
        elif control.pred_length is None:
            # The clock is where the checkpoint left it. So is the size of the step that
            # took it there. Control derives a rate from it before the first step.
            start_step = ensure_clock(
                observables,
                dt=float(observables["dt"]),
                dtype=solver.numeric.dtype,
                device=solver.numeric.device,
            )
        else:
            # A variable step is a running sum, so an inherited ``time`` is kept.
            ensure_clock(
                observables,
                dt=0.0,
                dtype=solver.numeric.dtype,
                device=solver.numeric.device,
            )
            start_step = step_of(observables)
        solver.derive_time_channels(fields)
        # The tracks of the run are at the clock the rollout starts from.
        solver.runtime_control_step_offset = start_step
        # The consistent initialization steps the solver before the first step of the
        # run. Those steps read the law at the value that the tracks hold at the clock.
        solver.start_runtime_control(fields)

    @override
    def bounds(
        self, solver: BaseSolver, fields: Fields, control: RolloutControl
    ) -> RolloutBounds:
        """
        Bound the rollout by a step count, or by the end time of the case.

        Returns:
            The bounds of the segment, with the time slots that the output reserves.

        Raises:
            ValueError: If the run has no step count and the case has no end time.
        """
        if control.pred_length is not None:
            # The file holds the whole run. This segment is what is left of it.
            total = control.rollout_total_pred_length or control.pred_length
            return RolloutBounds(
                pred_length=control.pred_length,
                record_length=control.pred_length,
                total_slots=total,
            )
        # The case's end time: the loop converts it to the carrier's clock itself.
        t_end = solver.context.time.case.end_time
        if t_end is None:
            raise ValueError(
                "adaptive finite-volume rollout requires discretization.temporal.length"
            )
        slots, run_cap = self.reserve_time_axis(solver, observables=fields.observables)
        return RolloutBounds(
            t_end=t_end,
            # The cap is on the whole run. A resumed segment has what the others left.
            max_accepted_steps=run_cap - control.resume_completed_sim_steps,
            record_length=slots,
            total_slots=slots,
        )

    @override
    def segment_steps(self, solver: BaseSolver, bounds: RolloutBounds) -> int:
        """Count the accepted steps of the segment from the solver's own statistics."""
        return solver.rollout_stats.accepted_steps

    @staticmethod
    def reserve_time_axis(
        solver: BaseSolver, *, observables: Mapping[str, Any] | None = None
    ) -> tuple[int, int]:
        """
        Reserve the time axis of the output.

        Args:
            solver: The solver of the run. It must be a ``FiniteVolumeSolver``.
            observables: The observables that the estimate of the slots reads. ``None`` reads
                none.

        Returns:
            The number of time slots reserved and the step cap of the whole run.
        """
        from neurde.solver.finite_volume.solver import FiniteVolumeSolver

        assert isinstance(solver, FiniteVolumeSolver)
        time = solver.context.time
        slots = resolve_io_time_slots(
            solver,
            time,
            solver.io_config,
            observables=observables,
        )
        return slots, run_max_steps(time)

    @override
    def open_output(
        self,
        solver: BaseSolver,
        fields: Fields,
        control: RolloutControl,
        bounds: RolloutBounds,
        output_device: torch.device,
    ) -> None:
        """Open the recorder with the time axis that this rollout reserves."""
        rec = solver.recorder
        rec.rollout_io.time_axis = None
        rec.rollout_io.pending_summary = None
        solver.runtime.output_address = None
        time = solver.context.time
        rec.configure_time_axis_session(
            time,
            solver.io_config,
            reserved=bounds.total_slots,
            max_steps=run_max_steps(time),
        )
        if control.save_results:
            from neurde.solver.finite_volume.solver import FiniteVolumeSolver

            assert isinstance(solver, FiniteVolumeSolver)
            solver.runtime.output_address = rec.make_output_file(
                solver.payload_for_file(solver.recording_payload(fields)),
                control.save_dir,
                control.save_config,
                bounds.total_slots,
                output_device,
                process_config=solver.process_config,
                io_config=solver.io_config,
                resume_simulation=control.resume_simulation,
                resume_completed_sim_steps=control.resume_completed_sim_steps,
                total_pred_length=bounds.total_slots,
                output_path=control.output_path,
                attributes=solver.file_attributes(control.save_config),
                geometry=solver.recording_geometry(),
                obstacles=solver.file_obstacles(),
            )
        else:
            rec.begin_rollout(
                control.save_config,
                bounds.total_slots,
                io_config=solver.io_config,
                resume_simulation=control.resume_simulation,
                resume_completed_sim_steps=control.resume_completed_sim_steps,
                total_pred_length=bounds.total_slots,
            )
        rec.initialize_recording(
            record_forecast=control.record_forecast,
            record_forecast_every=control.record_forecast_every,
            record_forecast_steps=control.record_forecast_steps,
            output_device=output_device,
        )

    @override
    def merge_output(
        self,
        solver: BaseSolver,
        fields: Fields,
        control: RolloutControl,
        bounds: RolloutBounds,
    ) -> None:
        """Close the output and write the visualization sidecar."""
        if not control.save_results:
            super().merge_output(solver, fields, control, bounds)
            return
        rec = solver.recorder
        rec.stage_rollout_finish_attrs(
            save_results=True,
            interrupted=solver.rollout_stats.interrupted_at_step is not None,
            accepted_steps=solver.rollout_stats.accepted_steps,
            pred_length=self.segment_steps(solver, bounds),
            total_pred_length=bounds.total_slots,
            resume_completed_sim_steps=control.resume_completed_sim_steps,
        )
        rec.merge_save_results()
        final_path = solver.runtime.output_address or rec.rollout_io.output_path
        if final_path:
            rec.rollout_io.output_path = final_path
        rec.write_viz_sidecar()


__all__ = ["FiniteVolumeRollout"]
