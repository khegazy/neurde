# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The applicator that stages the continuum forcing of a finite-volume solver as sources.

The file holds :class:`FiniteVolumeForceApplicator`, which owns the staging before a step and the
finish of the trapezoid corrector, and :class:`StagedLaw`, the record of a driven law.

It is a separate file because the applicator is bound to one solver and keeps state between
steps, and ``staging.py`` holds the stateless functions it calls. ``policy.py`` builds it.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch

from neurde.config.components.forcing import ForceCentering
from neurde.fields import Fields
from neurde.solver.finite_volume.forcing.context import ForceBuildContext
from neurde.solver.finite_volume.forcing.sources.momentum import momentum_acceleration
from neurde.solver.finite_volume.forcing.staged import TRANSFORM_HALF_STEP
from neurde.solver.finite_volume.forcing.staging import (
    assemble_merged_grid_sources,
    clear_grid_source_scratch,
    mechanical_forcing_dict,
    sources_dict_to_momentum_energy,
    stage_with_centering,
)
from neurde.solver.finite_volume.populations.kinetics import ForceShift

if TYPE_CHECKING:
    from neurde.solver.finite_volume.solver import FiniteVolumeSolver


@dataclass(frozen=True, slots=True)
class StagedLaw:
    """
    What a step staged of a driven law, for the new level that control then sets.

    Args:
        dt: The step.
        observables: The state that the sources of the law were taken at. It is a shallow
            copy, so the tensors are not moved.
        sources: The law's own sources at the level that the step started from.
        shift: The cell shift that the step recovered its observables with, the law's and the
            obstacles'. ``None`` when there is none.
    """

    dt: float
    observables: dict[str, torch.Tensor]
    sources: dict[str, torch.Tensor]
    shift: ForceShift | None


class FiniteVolumeForceApplicator:
    """
    The staging before a step and the finish of the trapezoid corrector, for one solver.

    :func:`~neurde.solver.finite_volume.forcing.policy.attach_forcing` builds it. At stage time it
    reads ``solver.force_centering``, the continuum ``solver.forcing_term`` and the IBM
    manager.

    Args:
        solver: The finite-volume solver that owns the applicator.
    """

    def __init__(self, solver: FiniteVolumeSolver) -> None:
        self.solver = solver
        self.offset_dt: float | None = None
        """
        The step that the stored populations are offset by.

        Their ``(dt/2) S`` is the half of that step. ``None`` until an accepted step has
        set it.
        """
        self.unoffset = False
        """
        Whether the populations were seeded from observables and carry no offset yet.

        The first step then moves them by its own half source, with the step of its
        trial and the values of the tracks at the clock it starts from. A checkpoint
        does not carry the flag. A resume starts it false, and a seed sets it.
        """
        self.staged_law: StagedLaw | None = None

    def build_context(
        self,
        *,
        dt: float,
        centering: ForceCentering | None = None,
    ) -> ForceBuildContext:
        """
        Build the context of one staging evaluation.

        Args:
            dt: The step, in solver units.
            centering: The time centering. ``None`` selects ``solver.force_centering``.

        Returns:
            The context.
        """
        solver = self.solver
        cen = centering if centering is not None else solver.force_centering
        return ForceBuildContext.from_solver(
            solver,
            dt=dt,
            centering=cen,
        )

    def checkpoint_state(self) -> dict[str, Any] | None:
        """
        Return the state that a checkpoint keeps.

        Returns:
            The offset step. ``None`` before an accepted step has set it.
        """
        return None if self.offset_dt is None else {"offset_dt": self.offset_dt}

    def load_checkpoint_state(self, raw: Mapping[str, Any]) -> None:
        """
        Restore the offset step from a checkpoint.

        Args:
            raw: The state that :meth:`checkpoint_state` returned.
        """
        self.offset_dt = raw["offset_dt"]
        self.unoffset = False

    def localize_state(self, fn: Callable[[torch.Tensor], torch.Tensor]) -> None:
        """
        Do nothing, because the applicator holds no tensor of the sub-domain.

        Args:
            fn: The slicing function that a caller applies to each tensor. Unused.
        """
        del fn

    def reset_state(self) -> None:
        """Forget the offset step."""
        self.offset_dt = None

    def stage(self, fields: Fields) -> bool:
        """
        Assemble the continuum sources and stage the population sources.

        The population sources are ``S^f`` and ``S^g``.

        Args:
            fields: The cell carrier at the start of the step.

        Returns:
            Whether the step staged any source.

        Raises:
            RuntimeError: If the solver has no physics attached.
        """
        solver = self.solver
        if solver.physics is None:
            raise RuntimeError("finite-volume grid sources require an attached physics")

        scratch = solver.work.require_scratch()
        if scratch.force_corrector_pending and (
            scratch.grid_sf is not None
            or scratch.grid_sg is not None
            or scratch.grid_zeroth is not None
        ):
            return True

        law = solver.forcing_term
        if law is not None and law.stateful and law.carry is None:
            # dt = 0 opens the trajectory at this step without advancing it; a
            # resume has its carry restored and never gets here.
            step = fields.observables.get("time_index", 0)
            law.sources(
                solver.stated_observables(fields.observables), dt=0.0, step=step
            )

        self.staged_law = None
        dt = float(solver.work.require_dt())
        merged = assemble_merged_grid_sources(solver, fields, dt=dt)
        if not merged and not solver.staged_zeroth(fields.observables):
            clear_grid_source_scratch(solver)
            return False

        ctx = self.build_context(dt=dt)
        staged = stage_with_centering(solver, fields, merged, ctx=ctx)
        if staged:
            self.rebase_offset(fields, dt)
            self.staged_law = self.stage_driven_law(fields, dt)
        return staged

    def rebase_offset(self, fields: Fields, dt: float) -> None:
        """
        Move the stored populations to the offset of this step.

        The populations move from the offset that they hold.

        The transformed population ``phi~ = phi - (dt/2)(Omega + S)`` takes the step that
        advances it. An adaptive step is not the one that the populations were left at.
        A quiescent box under a constant force fell behind ``a t`` by up to a percent as
        the speed shortened ``dt``. The source is the source of this step. The move is
        therefore ``-(dt - dt_prev)/2 S``. For populations seeded from observables it is the
        whole ``-(dt/2) S``. The backup of the trapezoid corrector, which the second
        pass restores, moves with the carrier.

        Args:
            fields: The cell carrier, updated in place.
            dt: The step of this trial.
        """
        previous = 0.0 if self.unoffset else self.offset_dt
        if previous is None or previous == dt:
            return
        solver = self.solver
        scratch = solver.work.require_scratch()
        backup = solver.force_corrector_backup
        sources = solver.kinetics.population_sources(scratch.grid_sf, scratch.grid_sg)
        if scratch.grid_zeroth:
            sources = {
                **sources,
                **solver.kinetics.zeroth_sources(scratch.grid_zeroth, fields.dists),
            }
        for label, source in sources.items():
            move = 0.5 * (dt - previous) * source
            fields.dists[label] = fields.dists[label] - move
            if backup is not None:
                backup.core.dists[label] = backup.core.dists[label] - move

    def stage_driven_law(self, fields: Fields, dt: float) -> StagedLaw | None:
        """
        Record what this step took of a law that control drives.

        Args:
            fields: The cell carrier at the start of the step.
            dt: The step of this trial.

        Returns:
            The record. ``None`` for a law that control does not drive, and when there is
            no law.
        """
        solver = self.solver
        law = solver.forcing_term
        if law is None or not law.steered:
            return None
        return StagedLaw(
            dt=dt,
            observables={
                name: value.clone() if isinstance(value, torch.Tensor) else value
                for name, value in fields.observables.items()
            },
            sources=mechanical_forcing_dict(
                solver, fields, dt=dt, commit_state=False, observables=None
            ),
            shift=solver.staged_force_shift(at="cell"),
        )

    def recenter(self, fields: Fields) -> None:
        """
        Put the half-step shift of a driven law at the level that control has just set.

        The transformed populations advance with the source of the start of the step
        alone. That is what the transformation is for. A track is read at the start of the
        step it drives, so the source is right. The recovery of the observables uses the half
        source of the *end* of the step, ``(dt/2) S^{n+1}``, which is the level that
        control has set by now. With ``S^n`` the observables lag by half a step, which is first
        order for every centering.

        The law is evaluated again at the state it was staged at. Only its dependence on
        the clock moves. Obstacles and the centering keep their own shifts. The velocity
        ``u`` and the temperature ``T`` take the difference of the shifts as the recovery
        forms them, ``delta`` and ``delta^2 / 2 C_v``. The populations follow them into
        the new frame.

        Args:
            fields: The cell carrier, updated in place.
        """
        record, self.staged_law = self.staged_law, None
        solver = self.solver
        law = solver.forcing_term
        if record is None or law is None:
            return
        new = mechanical_forcing_dict(
            solver,
            fields,
            dt=record.dt,
            commit_state=False,
            observables=record.observables,
        )
        momentum_new, energy_new = sources_dict_to_momentum_energy(new)
        momentum_old, energy_old = sources_dict_to_momentum_energy(record.sources)
        half = TRANSFORM_HALF_STEP["cell"] * record.dt
        observables = fields.observables
        velocity, temperature = observables["velocity"], observables["temperature"]
        move = torch.zeros_like(velocity)
        heating = torch.zeros_like(temperature)
        if momentum_new is not None and momentum_old is not None:
            acceleration = momentum_acceleration(
                momentum_new - momentum_old,
                record.observables[solver.kinetics.populations.mass_observable],
            )
            move = acceleration * half
            if solver.physics.populations.has_gas_energy:
                work = 0.5 * (move * move).sum(dim=1, keepdim=True)
                if record.shift is not None and record.shift.velocity is not None:
                    work = work + (record.shift.velocity * move).sum(
                        dim=1, keepdim=True
                    )
                heating = work / solver.kinetics.Cv
        if energy_new is not None and energy_old is not None:
            rho = solver.numeric.clamp_floor(
                observables[solver.kinetics.populations.mass_observable]
            )
            heating = heating + half * (energy_new - energy_old) / (
                rho * solver.kinetics.Cv
            )
        observables["velocity"] = velocity + move
        observables["temperature"] = solver.numeric.clamp_floor(temperature + heating)
        solver.frames.transform_to_new_frame(
            fields, old_velocity=velocity, old_temperature=temperature
        )
        solver.kinetics.pressure(observables)
        solver.compute_equilibrium_populations(fields)


__all__ = ["FiniteVolumeForceApplicator", "StagedLaw"]
