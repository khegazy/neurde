# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The finite-volume time-stepping policy: propose a CFL step, judge it, recover or refuse.

The finite-volume solver builds :class:`FiniteVolumeTimeStepping`. It is a separate file from the solver
because it is the half of the finite-volume step that is not physics. The host loop of
:class:`~neurde.solver.base.solver.BaseSolver` calls its hooks. The method is that of
[@Kallikounis2022].

A trial takes a backup at ``t^n`` and proposes ``dt = cfl * min_d(spacing_d / max |v_d|)``.
After the collide and the advect, the policy accepts or refuses the candidate. An
accepted trial commits its observables and lets the CFL number creep back toward the number
that the case configured. A refused trial is restored from its backup and retried at
half the CFL number.

The run stops when it is too far gone to continue. It stops on any of three conditions:

* A refusal on a CFL number below ``cfl_min``.
* A refused step too small to advance the clock. The step is below ``min_dt``. By default
  it is below the machine epsilon of the dtype times the larger of the clock and the
  first step.
* A run that has taken ``stall_steps`` accepted steps in a row on a CFL number under
  ``stall_cfl_ratio`` of the configured one. The CFL number creeps back 5 % in an
  accepted step. A state that refuses every larger step makes it saw-tooth at its limit,
  and it never reaches ``cfl_min``.

A count of refusals in a row needs no limit of its own. Each refusal halves the CFL
number, so ``n`` refusals in a row take it from ``cfl_base`` to ``cfl_base 2^-n``. With
``cfl_min`` at the machine epsilon, the run stops after ``ceil(log2(cfl_base / eps))``
refusals. That is 50 for ``0.2`` in float64 and 21 in float32.

:class:`FiniteVolumeTimeStepping` is the host's
:class:`~neurde.solver.base.protocols.TimeSteppingPolicy` for this family. The adapted CFL
number is state that a resume must restore, so it is also a
:class:`~neurde.solver.base.protocols.ComponentState`. It holds what a trial reads by
reference: the work slot of the step, the rollout counters and the diagnostics. It does
not hold the solver that owns it.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any

import torch

from neurde.constants import (
    TRIAL_SINGULAR_DENSITY_OVERFLOW,
    TRIAL_SINGULAR_SPEED_OVERFLOW,
    TRIAL_SINGULAR_TEMP_OVERFLOW,
)
from neurde.solver.finite_volume.timestepping.backup import TrialBackup

if TYPE_CHECKING:
    from neurde.context.context import NeurdeContext
    from neurde.context.numeric import Numeric
    from neurde.fields import Fields
    from neurde.logging import NeurdeProcessLog
    from neurde.solver.finite_volume.diagnostics import StabilizerDiagnostics
    from neurde.solver.finite_volume.populations.kinetics import Kinetics
    from neurde.solver.finite_volume.step.work import FiniteVolumeStepWork

Tensor = torch.Tensor

CFL_CREEP = 1.05
"""How much an accepted step relaxes the adapted CFL number back toward its base."""

CFL_REFUSAL_FACTOR = 0.5
"""What a refused trial multiplies the CFL number by."""


class FiniteVolumeTimeStepping:
    """
    Trial, acceptance and recovery for the finite-volume step.

    **Ordering:** backup, ``compute_dt``, collide and advect, accept, then commit or
    restore.

    Args:
        numeric: The precision, the device and the guards of the run.
        kinetics: The kinetics of the populations. It gives the peculiar velocities.
        context: The context of the run. It gives the grid.
        cfl: The CFL number that the case configures. It is the base of the adapted CFL.
        cfl_min: The CFL number below which a refusal stops the run.
        min_dt: The smallest step, in lattice time. ``None`` takes the limit of the clock
            itself, see the ``min_dt`` attribute.
        stall_cfl_ratio: The fraction of the base CFL number under which an accepted step
            counts toward a stall.
        stall_steps: The number of accepted steps in a row under that fraction that stops
            the run.
        work: The work slot of the step. The policy sets its ``dt``.
        diagnostics: The stabilizer diagnostics. The policy records a failed step there.
        dist_labels: The labels of the populations that the solver advects.
        logger: The logger of the run, or ``None`` for no log of an abort.
        blanked_solid: The function that returns the blanked cells of the immersed
            obstacles when called, or ``None`` when there are none. The obstacles attach
            after the policy is built, so the policy calls it at each check.
    """

    def __init__(
        self,
        numeric: Numeric,
        kinetics: Kinetics,
        context: NeurdeContext,
        *,
        cfl: float,
        cfl_min: float,
        min_dt: float | None,
        stall_cfl_ratio: float,
        stall_steps: int,
        work: FiniteVolumeStepWork,
        diagnostics: StabilizerDiagnostics,
        dist_labels: tuple[str, ...],
        logger: NeurdeProcessLog | None,
        blanked_solid: Callable[[], Tensor | None],
    ) -> None:
        self.numeric = numeric
        self.kinetics = kinetics
        self.context = context
        self.cfl: float = cfl
        """
        The CFL number this run is currently taking steps at.

        It is *adapted*, not configured: a rejected step halves it and an accepted
        one creeps it back toward `cfl_base`. That makes it state the run carries,
        and a resume that started again from `cfl_base` would re-take the steps the
        original run had already learned not to take.
        """
        self.cfl_base: float = cfl
        """What the case configured, which the adapted value creeps back toward."""
        self.cfl_min = cfl_min
        self.min_dt = min_dt
        """
        An absolute floor on the step, in lattice time, or ``None`` for the clock's own:

        a step must advance the clock, and in floating point ``t + dt == t`` once
        ``dt < eps t`` (``eps`` of the run's dtype), so the abort is
        ``dt < eps max(t, first_dt)``, where ``first_dt`` stands in for ``t`` at the
        start of a run.
        """
        self.stall_cfl_ratio = stall_cfl_ratio
        self.stall_steps = stall_steps
        self.stalled_steps: int = 0
        """
        Accepted steps in a row taken on a CFL number under ``stall_cfl_ratio`` of
        ``cfl_base``.

        A resume starts it again from zero: the adapted CFL is what a
        backup keeps, and a run still stalled refuses and counts again.
        """
        self.clock: float = 0.0
        """The time, in lattice units, of the state the current trial started from."""
        self.first_dt: float = 0.0
        """The first positive step this run proposed (lattice units), the scale of the
        clock while it is still at zero."""
        self.work = work
        self.diagnostics = diagnostics
        self.dist_labels = dist_labels
        self.logger = logger
        self.blanked_solid = blanked_solid
        self.step_max_dt: float | None = None
        self.refusal: str | None = None
        """
        The reason the time scheme gave to refuse the trial in flight, or ``None``.

        :meth:`refuse_trial` sets it and :meth:`judge` clears it.
        """
        self.trial_dt: float = 0.0
        """
        The step this trial is taking, in lattice units.

        It becomes the carrier's ``dt`` only if the trial is accepted, so a refused
        trial never moves the clock, and the refusal is judged on the step that
        failed rather than on the last one that worked.
        """

    # --------------------------- component state ----------------------------- #

    def checkpoint_state(self) -> dict[str, Any] | None:
        """
        Return the adapted CFL number, if it moved away from the configured one.

        Returns:
            ``{"cfl": value}``, or ``None`` when the CFL number equals the configured one.
        """
        if self.cfl == self.cfl_base:
            return None
        return {"cfl": self.cfl}

    def load_checkpoint_state(self, raw: Mapping[str, Any]) -> None:
        """
        Restore the adapted CFL number from a checkpoint.

        Args:
            raw: The state that :meth:`checkpoint_state` returned. A missing ``cfl`` key changes
                nothing.
        """
        cfl = raw.get("cfl")
        if cfl is not None:
            self.cfl = float(cfl)

    def localize_state(self, fn: Callable[[Tensor], Tensor]) -> None:
        """
        Leave the state as it is.

        A CFL number is not a field, and a rank slice skips it.

        Args:
            fn: The function that slices a field to a rank. The policy does not call it.
        """
        del fn

    def reset_state(self) -> None:
        """Reset the CFL number, the stall count and the first step."""
        self.cfl = self.cfl_base
        self.stalled_steps = 0
        self.first_dt = 0.0

    # ------------------------------ the CFL step ------------------------------ #

    @torch.compiler.disable
    def compute_dt(self, *, observables: Mapping[str, Any]) -> float:
        """
        Compute the CFL-limited ``dt`` from the macroscopic state.

        For each axis ``d``, the method takes ``spacing[d] / max |v_{i,d}|`` over the cells and
        the lattice directions. The step is ``cfl * min_d(spacing[d] / max_speed[d])``.

        The speed needs no floor. The peculiar velocities of the lattice scale with
        ``sqrt(clamp_floor(T))``. So even a cold, static vacuum has the signal speed of the
        smallest admissible temperature, because a speed squared is a temperature. The step
        stays finite.

        The method is that of [@Kallikounis2022]. The benchmarks use ``CFL = 0.2``.

        Args:
            observables: The observables of the cells. ``velocity`` has shape ``(B, D, *spatial)``
                and ``temperature`` has shape ``(B, 1, *spatial)``.

        Returns:
            The step, in lattice time.
        """
        velocity = observables["velocity"]
        temperature = observables["temperature"]
        spacing = torch.as_tensor(
            self.context.grid.spacings,
            device=velocity.device,
            dtype=velocity.dtype,
        ).reshape(-1)
        spatial_dim = spacing.numel()
        v_full = self.kinetics.peculiar_velocities(velocity, temperature)
        v = v_full[:, :, :spatial_dim]
        component_dim = 2
        reduce_dims = tuple(i for i in range(v.ndim) if i != component_dim)
        max_speed = torch.abs(v).amax(dim=reduce_dims)
        return self.cfl * (spacing / max_speed).min().item()

    def compute_dt_for_step(
        self,
        *,
        observables: Mapping[str, Any],
        max_dt: float | None,
    ) -> float:
        """
        Compute the CFL-limited ``dt``, cut to the time left in the run.

        Args:
            observables: The observables of the cells, see :meth:`compute_dt`.
            max_dt: The largest step allowed, in lattice time, or ``None`` for no limit.

        Returns:
            The step, in lattice time. It is never above ``max_dt``, and ``max_dt`` counts as 0 if
            it is negative.
        """
        dt = self.compute_dt(observables=observables)
        if max_dt is not None:
            dt = min(dt, max(max_dt, 0.0))
        return dt

    def set_trial_dt(self, dt: float, *, like: torch.Tensor) -> None:
        """
        Set the step of this trial as a float and as a 0-d tensor.

        The policy takes the float and the kernels take the tensor.

        The tensor is on the device of the carrier and in its dtype. A compiled kernel then
        reads a new value each trial without recompiling.

        Args:
            dt: The step, in lattice time.
            like: The tensor that gives the device and the dtype of the 0-d tensor.
        """
        self.trial_dt = dt
        self.work.dt = torch.as_tensor(
            self.trial_dt, device=like.device, dtype=like.dtype
        )

    # --------------------------------- loop setup ----------------------------- #

    def begin_step(self, *, time_left: float | None) -> None:
        """
        Clip the coming step so that it cannot overshoot the end time of a bounded run.

        A value of ``None`` means that a step count bounds the run. The CFL number alone then
        decides the step.

        Args:
            time_left: The time to the end of the run, in lattice time, or ``None``.
        """
        self.step_max_dt = None
        if time_left is not None:
            self.step_max_dt = max(time_left, 0.0)

    # -------------------------------- per trial ------------------------------- #

    def begin_trial(self, fields: Fields) -> TrialBackup:
        """
        Take a backup at ``t^n`` and set the ``dt`` of this trial.

        The backup is what a refused trial is restored from. The policy takes it before
        anything else touches the carrier.

        Args:
            fields: The carrier at ``t^n``.

        Returns:
            The backup of the carrier.
        """
        save = TrialBackup.from_fields(
            fields=fields,
            dist_keys=self.dist_labels,
        )
        self.set_trial_dt(
            self.compute_dt_for_step(
                observables=fields.observables,
                max_dt=self.step_max_dt,
            ),
            like=fields.observables[self.kinetics.populations.mass_observable],
        )
        self.clock = float(fields.observables["time"])
        if self.first_dt <= 0.0:
            self.first_dt = self.trial_dt
        return save

    def refuse_trial(self, reason: str) -> None:
        """
        Ask :meth:`judge` to refuse the trial in flight, whatever its state.

        A time scheme that solves for its stages calls the method when the solve fails or
        a stage leaves the states that the nodes can represent. The trial still ends in
        the collide, the advect and the observables finalize, so the scheme stages the populations
        that it started from. The refusal then halves the CFL number like any other.

        Args:
            reason: What failed, for the log.
        """
        self.refusal = reason

    def judge(self, backup: TrialBackup, fields: Fields) -> tuple[bool, Fields]:
        """
        Accept the candidate of this trial, or refuse it and restore the backup.

        A refusal records the failed cell, restores the backup and halves the CFL number. A
        trial that its time scheme refused (:meth:`refuse_trial`) is refused the same way. An
        acceptance commits the clamped observables and counts the step. It relaxes the CFL number
        toward its base and stamps the step on the clock, which the host advances by.

        Args:
            backup: The backup that :meth:`begin_trial` returned.
            fields: The candidate that the trial produced.

        Returns:
            Whether the trial is accepted, and the carrier. A refused trial returns the restored
            carrier.
        """
        refused, self.refusal = self.refusal, None
        if refused is not None and self.logger is not None:
            self.logger.info(
                "finite-volume trial refused by the time scheme: %s", refused
            )
        if refused is not None or not self.candidate_is_acceptable(fields):
            self.diagnostics.capture_step_failure_snapshot(
                fields=fields,
                mass_observable=self.kinetics.populations.mass_observable,
                dist_labels=self.dist_labels,
                bad_mask=self.bad_state_mask(fields),
                floor=self.numeric.floor,
                grid=self.context.grid,
                device=self.numeric.device,
                dtype=self.numeric.dtype,
                dt=self.trial_dt,
                cfl=self.cfl,
            )
            self.restore_backup(backup, fields=fields)
            self.cfl *= CFL_REFUSAL_FACTOR
            return False, fields

        mass = self.kinetics.populations.mass_observable
        density = fields.observables[mass]
        temperature = fields.observables["temperature"]
        fields.observables[mass] = self.numeric.clamp_floor(density)
        fields.observables["temperature"] = self.numeric.clamp_floor(temperature)
        if self.cfl < self.stall_cfl_ratio * self.cfl_base:
            self.stalled_steps += 1
        else:
            self.stalled_steps = 0
        # Recover CFL toward base after accepted steps (Results of [@Kallikounis2022]: CFL=0.2).
        if self.cfl < self.cfl_base:
            self.cfl = min(self.cfl * CFL_CREEP, self.cfl_base)
        fields.observables["dt"] = self.trial_dt
        return True, fields

    def restore_backup(self, save: TrialBackup, *, fields: Fields) -> None:
        """
        Put the carrier back as a backup held it.

        Args:
            save: The backup to restore.
            fields: The carrier. The call updates it in place.
        """
        save.restore_fields(fields=fields)

    # ------------------------------ the bad state ------------------------------ #

    def _blanked_solid_cell_mask(self, fields: Fields) -> Tensor | None:
        """
        Broadcast the blanked solid mask of the IBM obstacles to the layout of *fields*.

        The method skips the face-probe ``Fields``, whose spatial shape differs from the shape
        of the cell mask.

        Args:
            fields: The fields that the mask must match.

        Returns:
            The mask, or ``None`` if there is none or the shapes differ.
        """
        solid = self.blanked_solid()
        if solid is None:
            return None
        density = fields.observables.get(self.kinetics.populations.mass_observable)
        if density is None:
            return None
        cell_spatial = tuple(solid.shape)
        field_spatial = tuple(density.shape[2:])
        if field_spatial != cell_spatial:
            return None
        return solid.to(device=density.device, dtype=torch.bool).view(
            1, 1, *solid.shape
        )

    def bad_state_mask(self, fields: Fields) -> Tensor:
        """
        Mark the cells with an invalid macroscopic or discrete state.

        A cell is valid when its ``density``, ``temperature`` and ``velocity`` are finite, its
        ``density`` and ``temperature`` are strictly positive, and its populations are finite.
        Its temperature must also be above the positivity floor. Its observables must be below the
        overflow scale. A temperature on the floor is the clamp of a state whose energy left
        none, a negative internal energy. It is not a near vacuum. The same holds for an internal
        energy on the floor, where the physics carries one. The frame of such a cell has
        a Hermite basis that scales as ``1 / T^2``. So the reframe of that cell is the
        ``inf`` of the next step. The method of [@Kallikounis2022] has no such check.
        The policy uses it for trial acceptance.

        A negative population is not a bad state. The Grad transform
        [@Kallikounis2022, Sec. II C] is a truncated Hermite expansion. A cold cell seen
        from a hotter frame has no non-negative representation. Its second moment is about 0, while every node of the frame
        carries ``c_i^2 > 0``. So every strong-shock case of the paper runs with negative
        populations. Refusing them halves the CFL number on every trial until the run aborts
        (``docs/finite-volume/solver.qmd``).

        The blanked solid cells of the immersed obstacles are never bad. They are a fixed
        reservoir and not a degree of freedom of the trial.

        Args:
            fields: The candidate state of the cells.

        Returns:
            A boolean mask with one entry for each cell, true where the state is invalid.
        """
        density = fields.observables[self.kinetics.populations.mass_observable]
        temperature = fields.observables["temperature"]
        velocity = fields.observables["velocity"]
        vel_finite = torch.isfinite(velocity).all(dim=1)
        speed = torch.linalg.vector_norm(velocity, dim=1)
        bad = (
            ~torch.isfinite(density)
            | ~torch.isfinite(temperature)
            | ~vel_finite
            | (density <= 0)
            | (temperature <= 0)
        )
        # A frame at the positivity floor (same ulp window as the face corrector).
        at_floor = self.numeric.floor * (1.0 + 8.0 * self.numeric.eps)
        bad = bad | (temperature <= at_floor)
        # A physics that carries its internal energy floors that, not the temperature:
        # the temperature of a cell with none left is ``(gamma - 1) floor / rho``, which
        # is above its own floor wherever the density is under ``gamma - 1``.
        internal_energy = fields.observables.get("internal_energy")
        if internal_energy is not None:
            bad = bad | (internal_energy <= at_floor)
        bad = bad | (density > TRIAL_SINGULAR_DENSITY_OVERFLOW)
        bad = bad | (temperature > TRIAL_SINGULAR_TEMP_OVERFLOW)
        bad = bad | (speed > TRIAL_SINGULAR_SPEED_OVERFLOW)
        for name in self.dist_labels:
            if name not in fields.dists:
                continue
            population = fields.dists.tensor(name)
            # What leads the grid axes (the nodes, and the components of a vector
            # population) is reduced: a cell fails if any of its entries does.
            nonfinite = ~torch.isfinite(population)
            leading = population.ndim - (bad.ndim - 2) - 1
            bad = bad | nonfinite.flatten(1, leading).any(dim=1, keepdim=True)
        # Blanked IBM solid is a fixed reservoir, not a trial DOF — ignore it so
        # Grad negatives inside the obstacle cannot drive CFL cuts (pops are also
        # overwritten post-advect; this is defense in depth).
        blanked = self._blanked_solid_cell_mask(fields)
        if blanked is not None:
            bad = bad & ~blanked
        return bad

    def candidate_is_acceptable(self, fields: Fields) -> bool:
        """
        Tell whether no cell fails :meth:`bad_state_mask`.

        Args:
            fields: The candidate state of the cells.

        Returns:
            ``True`` if no cell is invalid.
        """
        return not bool(self.bad_state_mask(fields).any().item())

    # --------------------------------- refusal -------------------------------- #

    def on_reject(self, *, consecutive_fails: int) -> tuple[bool, str | None]:
        """
        Decide after a refused trial whether the run stops.

        The run stops at the ``dt`` floor or the CFL floor. It also stops when it has crawled on
        a tiny CFL number for ``stall_steps`` accepted steps. The method checks the three
        conditions in that order and logs a warning when one holds.

        Args:
            consecutive_fails: The number of refused trials in a row, for the log.

        Returns:
            Whether the run stops, and the reason: ``solver_stopped:min_dt``,
            ``solver_stopped:cfl_min`` or ``solver_stopped:cfl_stalled``. The reason is ``None``
            when the run continues.
        """
        dt_floor = (
            self.min_dt
            if self.min_dt is not None
            else self.numeric.eps * max(self.clock, self.first_dt)
        )
        if self.trial_dt < dt_floor:
            reason = "solver_stopped:min_dt"
        elif self.cfl < self.cfl_min:
            reason = "solver_stopped:cfl_min"
        elif self.stalled_steps >= self.stall_steps:
            reason = "solver_stopped:cfl_stalled"
        else:
            return False, None
        if self.logger is not None:
            self.logger.warning(
                "finite-volume rollout abort: %s (consecutive_fails=%s dt=%.3e cfl=%.3e)",
                reason,
                consecutive_fails,
                self.trial_dt,
                self.cfl,
            )
        return True, reason

    def log_reject(self, *, t: float, accepted_steps: int, fail_index: int) -> None:
        """
        Log the detail of the cell that failed a refused step.

        Args:
            t: The time of the run, in the units of the case.
            accepted_steps: The number of steps accepted so far.
            fail_index: The number of refusals so far, with the refusals of the step in progress.
        """
        self.diagnostics.emit_step_failure_reject_detail(
            logger=self.logger,
            t=t,
            steps=accepted_steps,
            fails=fail_index,
        )


__all__ = ["FiniteVolumeTimeStepping"]
