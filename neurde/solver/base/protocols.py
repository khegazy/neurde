# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define the protocols that a solver and the components it carries speak.

:class:`ComponentState` is what a component owns between steps. :class:`TimeSteppingPolicy` is how a solver decides
whether a trial is a step. :class:`Refinement` is what a refined patch offers. The file
holds contracts and no code, so the solver and the solver families import
it without importing one another. ``timestepping.py`` holds the code of the default
policy.

A class that carries something from one step to the next keeps it as a member. It does
not keep it in a shared bag. :class:`ComponentState` says what the solver may ask of such
a class: the value that a resume has to restore.

Private state carries no unit. The ``forward`` of a model opens the unit bracket before
its body runs. Anything that the model keeps for its own next call was therefore
created, read and written in one unit system, the target of the model. It never crosses
a frame, so it needs no :class:`~neurde.fields.variables.spec.VariableSpec`. What a model
*returns* is the opposite case. It goes in a :class:`~neurde.fields.Fields` partition and
is declared with a unit.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

import torch

if TYPE_CHECKING:
    from neurde.fields import Fields
    from neurde.simulation.protocols import StatisticsOwner
    from neurde.simulation.rollout_control import RolloutControl
    from neurde.solver.base.rollout import RolloutBounds


@runtime_checkable
class ComponentState(Protocol):
    """
    A component that carries state across steps and can be resumed.

    :meth:`~neurde.solver.base.solver.BaseSolver.stateful_components` enumerates the
    implementations. Its keys name the sections of a simulation checkpoint.
    """

    def checkpoint_state(self) -> dict[str, Any] | None:
        """
        Return what a resume needs.

        The values are in the own unit system of the component. The payload therefore
        holds no unit metadata. The ``units_signature`` of the checkpoint already refuses a
        resume under a different normalization context.

        Returns:
            The state to save, or ``None`` when there is nothing to carry.
        """
        ...

    def load_checkpoint_state(self, raw: Mapping[str, Any]) -> None:
        """
        Restore what :meth:`checkpoint_state` wrote.

        Args:
            raw: The state that :meth:`checkpoint_state` returned.
        """
        ...

    def localize_state(self, fn: Callable[[torch.Tensor], torch.Tensor]) -> None:
        """
        Slice the tensor members to the sub-domain of this rank.

        The rollout calls it once at entry when the initial condition was built on the
        global grid. A component that creates its state lazily on the local grid has
        nothing to do.

        Args:
            fn: The function that slices a tensor to the sub-domain of this rank.
        """
        ...

    def reset_state(self) -> None:
        """Drop the carry and return the component to its just-built condition."""
        ...


class TimeSteppingPolicy(Protocol):
    """
    The policy of one solver for trial, acceptance and recovery.

    It decides whether a trial becomes an accepted step, and what happens when it does
    not.

    Lattice Boltzmann accepts every trial: one step, one accepted step, fixed dt. A
    finite-volume run proposes a CFL time step and checks the candidate state after the
    fact. It may restore a checkpoint and retry at half the step. These are two policies
    over one trial loop, not two loops, and this is the seam between them.

    The loop is :meth:`~neurde.solver.base.solver.BaseSolver.step`. A policy belongs to a
    solver, which states it. ``BaseSolver`` defaults to ``FixedStep``. The methods are
    the five hooks that the loop calls, in the order it calls them. ``begin_step`` runs
    before the trial sequence of each accepted step. ``begin_trial`` and ``judge`` run
    for each trial. ``on_reject`` and ``log_reject`` run when a trial is refused.
    """

    def begin_step(self, *, time_left: float | None) -> None:
        """
        Run once before the trials of each accepted step.

        Args:
            time_left: The lattice time to the end time of the run. ``None`` when a step
                count bounds the run.
        """
        ...

    # The backup is a family's own (the finite-volume policy hands back a physics checkpoint):
    # `begin_trial` makes it and `judge` takes it back, and the loop never reads it.
    def begin_trial(self, fields: Fields) -> Any:  # noqa: ANN401
        """
        Back up the state and set up the trial.

        The backup belongs to the family. The finite-volume policy hands back a physics
        checkpoint. ``begin_trial`` makes it, ``judge`` takes it back, and the loop
        never reads it.

        Args:
            fields: The carrier that the trial starts from.

        Returns:
            The backup, which the loop passes to ``judge``.
        """
        ...

    def judge(self, backup: Any, fields: Fields) -> tuple[bool, Fields]:  # noqa: ANN401
        """
        Accept or refuse the candidate, and recover it if the policy can.

        Args:
            backup: The value that ``begin_trial`` returned.
            fields: The candidate carrier of the trial.

        Returns:
            Whether the trial is accepted, and the carrier.
        """
        ...

    def on_reject(self, *, consecutive_fails: int) -> tuple[bool, str | None]:
        """
        Decide after a refused trial whether the run stops.

        Args:
            consecutive_fails: The number of refused trials in a row.

        Returns:
            Whether the run stops, and the reason. The reason is ``None`` when the run
            continues.
        """
        ...

    def log_reject(self, *, t: float, accepted_steps: int, fail_index: int) -> None:
        """
        Log a refused trial.

        Args:
            t: The time of the run, in the units of the case.
            accepted_steps: The number of steps accepted so far.
            fail_index: The number of refusals so far, with those of the step in progress.
        """
        ...


class Refinement(Protocol):
    """
    A refined patch of the grid of a kinetic solver.

    The refinement also owns the step that takes both levels. The coarse level is the
    solver's own, and the carrier that the solver steps is its. The refinement owns
    whatever the patch needs between steps, such as its carrier and its exchange with
    the coarse level. A composite step is a trial, so the loop that retries a refused
    one is the solver's (:meth:`~neurde.solver.base.kinetic_solver.KineticSolver.step`).
    The refinement decides what a refusal means for the two levels, and when the run
    gives up.
    """

    def trial(self, fields: Fields, *, time_left: float | None) -> tuple[bool, Fields]:
        """
        Take one composite trial from the coarse carrier.

        The method says whether the trial is taken. A refused trial gives back the
        coarse carrier as it was and leaves the patch as it was.

        Args:
            fields: The carrier of the coarse level.
            time_left: The time to the end time of the run. ``None`` when a step count
                bounds the run.

        Returns:
            Whether the trial is taken, and the carrier of the coarse level.
        """
        ...

    def on_reject(self, *, consecutive_fails: int) -> tuple[bool, str | None]:
        """
        Decide after a refused trial whether the run stops.

        Args:
            consecutive_fails: The number of refused trials in a row.

        Returns:
            Whether the run stops, and the reason. The reason is ``None`` when the run
            continues.
        """
        ...

    def log_reject(self, *, t: float, accepted_steps: int, fail_index: int) -> None:
        """
        Log a refused trial.

        Args:
            t: The time of the run, in the units of the case.
            accepted_steps: The number of steps accepted so far.
            fail_index: The number of refusals so far, with those of the step in progress.
        """
        ...

    def seed(self, fields: Fields, *, resume: bool) -> None:
        """
        Give the patch its carrier from the coarse carrier.

        The rollout has seeded the coarse carrier. A resume has the carrier of the
        checkpoint already.

        Args:
            fields: The seeded carrier of the coarse level.
            resume: Whether the run resumes from a checkpoint.
        """
        ...

    def states(self) -> dict[str, ComponentState]:
        """
        Name what the patch carries from step to step.

        Returns:
            The components, by the name that a checkpoint keeps them under.
        """
        ...

    def statistics_owners(self) -> dict[str, StatisticsOwner]:
        """
        Name the modules of the patch that keep step statistics.

        Returns:
            The modules, by the name that they report under.
        """
        ...

    def enter_solver_units(self) -> None:
        """
        Move the patch's context and derived values into the solver's units.

        The derived values are what the solver of the patch derives from the context.
        """
        ...

    def leave_solver_units(self) -> None:
        """Undo :meth:`enter_solver_units`."""
        ...

    def begin_recording(
        self,
        control: RolloutControl,
        bounds: RolloutBounds,
        output_device: torch.device,
    ) -> None:
        """
        Open the patch's own file beside the file of the run.

        The method opens it when the run writes one.

        Args:
            control: What the invocation is asked to do.
            bounds: The bounds of the rollout.
            output_device: The device that holds the recorded steps.
        """
        ...

    def record_step(self, accepted_step: int, record_length: int) -> None:
        """
        Record the state of the patch at a coarse accepted step.

        The patch records only when the run records it.

        Args:
            accepted_step: The accepted step of the coarse level.
            record_length: The time slots that the loop writes into.
        """
        ...

    def end_recording(self) -> None:
        """Close the file of the patch once the file of the run is closed."""
        ...

    def abort_recording(self) -> None:
        """Mark the file of the patch failed when the rollout did not finish."""
        ...


__all__ = ["ComponentState", "Refinement", "TimeSteppingPolicy"]
