# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
A coarse level and a refined patch of it, as the refinement of a solver.

The hierarchies of the two families share the part that is not about how the levels
exchange. That part is the carrier and the clock of the patch between steps, and its
seeding from the coarse level or from the checkpoint. It is also the move of the context
and the solver of the patch into the solver's units with the run's. It is what the patch
carries and counts, and its own rollout file. Last, it is the composite trial that the
retry loop of the solver takes (:class:`~neurde.solver.base.protocols.Refinement`). The
hierarchy of a family says how a step of the two levels is taken and how the first
carrier of the patch is made.

The solver of the patch records the patch. It uses the same rollout steps that record the coarse
level, and it writes ``patches/0/patch.h5`` beside the file of the run. The clock of the
patch is the clock of the coarse level in the patch's own units. A slot of the patch is
therefore the coarse step it belongs to.

The file is separate from the family hierarchies in ``neurde.solver.lbm.amr`` and
``neurde.solver.finite_volume.amr``, which subclass it.
"""

from __future__ import annotations

import abc
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

from neurde.io.dataset.layout import patch_rollout_path
from neurde.simulation.rollout_state import RolloutState, release_rollout
from neurde.solver.base.refinement.state import PatchState
from neurde.solver.base.rollout import KineticRollout

if TYPE_CHECKING:
    import torch

    from neurde.fields import Fields
    from neurde.grid.patch import Patch
    from neurde.simulation.protocols import StatisticsOwner
    from neurde.simulation.rollout_control import RolloutControl
    from neurde.solver.base.kinetic_solver import KineticSolver
    from neurde.solver.base.protocols import ComponentState
    from neurde.solver.base.rollout import RolloutBounds


class Hierarchy[S: KineticSolver](abc.ABC):
    """
    A coarse level, the solver of a run, and the solver of a patch of it.

    Args:
        coarse: The solver of the run, the coarse level.
        fine: The solver of the patch.
        patch: The box of the coarse level that the patch refines.

    Attributes:
        coarse: The solver of the coarse level.
        fine: The solver of the patch.
        patch: The box of the coarse level that the patch refines.
        state: The carrier of the patch between the steps of a run.
    """

    def __init__(self, coarse: S, fine: S, patch: Patch) -> None:
        self.coarse = coarse
        self.fine = fine
        self.patch = patch
        self.state = PatchState(fine)
        self._fine_moved = False
        """Whether entering the solver's units moved the patch's context."""
        self._control: RolloutControl | None = None
        """The rollout's control and bounds, while the patch is recorded."""
        self._bounds: RolloutBounds | None = None

    @property
    def entry(self) -> KineticRollout:
        """
        The rollout steps of the patch's family.

        They record the patch as they do the coarse level.
        """
        entry = self.fine.rollout_entry
        assert isinstance(entry, KineticRollout)
        return entry

    @property
    def clock_ratio(self) -> int:
        """
        The steps of the patch's clock in one step of the coarse level's clock.

        The lattice step of a patch is a ``ratio``-th as long, so the lattice hierarchy
        sets the value to the ratio. The finite-volume step is the same one, so the
        value is 1.
        """
        return 1

    @abc.abstractmethod
    def initial_patch(self, coarse: Fields) -> Fields:
        """
        Make the initial carrier of the patch from the coarse carrier.

        Args:
            coarse: The seeded carrier of the coarse level.

        Returns:
            The carrier of the patch.
        """

    @abc.abstractmethod
    def step(
        self, coarse: Fields, fine: Fields, *, time_left: float | None = None
    ) -> tuple[Fields, Fields, bool]:
        """
        Take one step of the coarse level and the steps of the patch in it.

        The carriers are explicit. A refusal gives back both levels as they were.

        Args:
            coarse: The carrier of the coarse level.
            fine: The carrier of the patch.
            time_left: The time to the end of a bounded run, when the step is not fixed.

        Returns:
            The carrier of the coarse level, the carrier of the patch, and whether the
            step is accepted.
        """

    @abc.abstractmethod
    def on_reject(self, *, consecutive_fails: int) -> tuple[bool, str | None]:
        """
        Decide after a refused step whether the run stops.

        Args:
            consecutive_fails: The number of refused steps in a row.

        Returns:
            Whether the run stops, and the reason. The reason is ``None`` when the run
            continues.
        """

    @abc.abstractmethod
    def log_reject(self, *, t: float, accepted_steps: int, fail_index: int) -> None:
        """
        Log why a step was refused.

        Args:
            t: The time of the run, in the units of the case.
            accepted_steps: The number of steps accepted so far.
            fail_index: The number of refusals so far, with those of the step in
                progress.
        """

    def set_clock(
        self, patch: Fields, *, time: torch.Tensor, dt: float, index: int
    ) -> None:
        """
        Put the clock of the coarse level on the patch's carrier.

        The clock is in the patch's units. The method multiplies *time* and *index* by
        :attr:`clock_ratio` and stores *dt* as given.

        Args:
            patch: The carrier of the patch.
            time: The time of the coarse level.
            dt: The time step.
            index: The time index of the coarse level.
        """
        ratio = self.clock_ratio
        patch.observables["time"] = time * ratio
        patch.observables["dt"] = dt
        patch.observables["time_index"] = index * ratio
        self.fine.derive_time_channels(patch)

    def trial(self, fields: Fields, *, time_left: float | None) -> tuple[bool, Fields]:
        """
        Take one composite trial of the run.

        The trial is :meth:`step` from the carrier of the coarse level and the patch's
        own, which the hierarchy keeps. The patch gets the clock that the coarse carrier
        will have once the solver has advanced it. An accepted trial stores the new
        carrier of the patch.

        Args:
            fields: The carrier of the coarse level.
            time_left: The time to the end of a bounded run, or ``None`` when a step
                count bounds it.

        Returns:
            Whether the trial is accepted, and the carrier of the coarse level.

        Raises:
            RuntimeError: If the patch has no carrier, because no rollout seeded it.
        """
        patch = self.state.fields
        if patch is None:
            raise RuntimeError(
                "the patch has no carrier: the rollout seeds it from the coarse level "
                "(or a resume loads it)"
            )
        coarse, patch, accepted = self.step(fields, patch, time_left=time_left)
        self.state.fields = patch
        if accepted and "time" in coarse.observables:
            clock = coarse.observables
            self.set_clock(
                patch,
                time=clock["time"] + clock["dt"],
                dt=clock["dt"],
                index=int(clock["time_index"]) + 1,
            )
        return accepted, coarse

    def seed(self, fields: Fields, *, resume: bool) -> None:
        """
        Give the patch its carrier from the seeded carrier of the coarse level.

        A run that resumes has the carrier of the checkpoint already.

        Args:
            fields: The seeded carrier of the coarse level.
            resume: Whether the run resumes from a checkpoint.

        Raises:
            ValueError: If the run resumes and the checkpoint carries no patch.
        """
        if resume:
            if self.state.fields is None:
                raise ValueError(
                    "the checkpoint carries no patch: it was written by a run on one grid"
                )
            return
        patch = self.initial_patch(fields)
        if "time" in fields.observables:
            clock = fields.observables
            self.set_clock(
                patch,
                time=clock["time"],
                dt=clock["dt"],
                index=int(clock["time_index"]),
            )
        self.state.fields = patch

    def states(self) -> dict[str, ComponentState]:
        """
        Name what the patch carries from step to step.

        A checkpoint keeps each part under its name.

        Returns:
            The carrier of the patch under ``patch``, and what the components of its
            solver carry under ``patch/<name>``.
        """
        return {
            "patch": self.state,
            **{
                f"patch/{name}": component
                for name, component in self.fine.stateful_components().items()
            },
        }

    def statistics_owners(self) -> dict[str, StatisticsOwner]:
        """
        Name the modules of the patch solver that keep statistics.

        Returns:
            The modules, under the name ``patch/<name>`` that they report with.
        """
        return {
            f"patch/{name}": owner
            for name, owner in self.fine.statistics_owners().items()
        }

    def enter_solver_units(self) -> None:
        """
        Move the patch's context and derived values into the solver's units.

        The derived values are what its solver derives from the context. The rollout
        does the same for the coarse level.
        """
        self._fine_moved = self.fine.context.to_solver_units()
        self.fine.enter_solver_units()
        self.fine.refresh_spatial(moved=False)

    def leave_solver_units(self) -> None:
        """Undo :meth:`enter_solver_units`."""
        self.fine.leave_solver_units()
        if self._fine_moved:
            self.fine.context.to_case_units()
            self._fine_moved = False

    # ------------------------------------------------------------------- recording

    def begin_recording(
        self,
        control: RolloutControl,
        bounds: RolloutBounds,
        output_device: torch.device,
    ) -> None:
        """
        Open the patch's file, for a run that writes one.

        The rollout of the patch solver opens like that of the coarse solver. It uses the
        same slots and policies and writes beside the coarse file. A run that saves no
        results, or a patch with no carrier, opens nothing.

        Args:
            control: What the invocation is asked to do.
            bounds: The bounds of the rollout.
            output_device: The device that holds the recorded steps.

        Raises:
            ValueError: If the run saves results and the control has no ``output_path``.
        """
        patch = self.state.fields
        if not control.save_results or patch is None:
            return
        fine = self.fine
        fine.rollout_state = RolloutState.open(fine)
        fine.recorder.record_policy = control.record_policy
        if control.output_path is None:
            raise ValueError("a rollout that saves results needs an output_path")
        output = patch_rollout_path(Path(control.output_path))
        save_config = control.save_config
        if save_config is not None:
            save_config = {
                **save_config,
                "patch": {
                    "lo": list(self.patch.lo),
                    "hi": list(self.patch.hi),
                    "ratio": self.patch.ratio,
                    "ghost": self.patch.ghost,
                },
            }
        patch_control = replace(
            control,
            save_dir=str(output.parent),
            output_path=str(output),
            save_config=save_config,
        )
        self.entry.open_output(fine, patch, patch_control, bounds, output_device)
        self._control, self._bounds = patch_control, bounds

    def record_step(self, accepted_step: int, record_length: int) -> None:
        """
        Record the patch's state at a coarse step, if the patch is recorded.

        Args:
            accepted_step: The accepted step of the coarse level.
            record_length: The time slots that the loop writes into.
        """
        patch = self.state.fields
        if self._control is None or patch is None:
            return
        self.fine.record_step(self.fine.recorder, accepted_step, patch, record_length)

    def end_recording(self) -> None:
        """
        Close the patch's file.

        The steps and the stop of the coarse level are the patch's too.
        """
        control, bounds, patch = self._control, self._bounds, self.state.fields
        if control is None or bounds is None or patch is None:
            return
        stats, own = self.coarse.rollout_stats, self.fine.rollout_stats
        own.accepted_steps = stats.accepted_steps
        own.interrupted_at_step = stats.interrupted_at_step
        self.fine.on_rollout_finished(
            self.fine.recorder, stop_reason=stats.stop_reason or "", fields=patch
        )
        self.entry.merge_output(self.fine, patch, control, bounds)
        release_rollout(self.fine, failed=False)
        self._control = self._bounds = None

    def abort_recording(self) -> None:
        """Mark the patch's file failed, when the rollout of the run did not finish."""
        if self._control is not None:
            release_rollout(self.fine, failed=True)
            self._control = self._bounds = None
