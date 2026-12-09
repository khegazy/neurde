# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
A coarse level and one refined patch of it, stepped together.

``FiniteVolumeHierarchy`` is the finite-volume family of the base ``Hierarchy``, and
``FiniteVolumeSolver`` builds it when a case asks for a patch. It is a separate file because the
lattice family has its own hierarchy in ``neurde/solver/lbm/amr``. The flux register and
the transfer spaces are in their own modules, and this file composes them.

The method is the simplest block-structured AMR for a conservative explicit scheme with
time refinement [@Berger1984; @Berger1989]. The coarse level takes
one step. The patch then takes as many equal steps as its own CFL condition asks, which is
``ratio`` steps when the wave speeds are the same on both levels. Each patch step starts
from ghost cells filled from the coarse level. The fill interpolates linearly in time
between the coarse states before and after its step. The fine solution is then averaged
down onto the coarse cells under the patch. The coarse cells beside the patch are
corrected with the fine flux summed over the patch's steps
(:class:`~neurde.solver.finite_volume.amr.register.FluxRegister`).

Each level is a :class:`~neurde.solver.finite_volume.solver.FiniteVolumeSolver` on its own context. Every
quantity that depends on the cell size is the level's own, such as the numerical viscosity
and the vacuum. The patch solver is built on the padded patch with an open boundary, and
the hierarchy overwrites its ghost cells. The unchanged step then reproduces the interior
of a larger grid exactly. This holds once the ghost cells hold the data that a
reconstruction of radius ``r`` reads, which is ``r + 1`` cells.

Transfers act on the *coordinates* of the populations
(:mod:`neurde.solver.finite_volume.amr.space`). In the fixed gauge every cell holds its
populations in one frame, and the coordinates are the populations.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, override

import torch

from neurde.grid.transfer import prolong, restrict
from neurde.simulation.clock import start_clock
from neurde.solver.base.refinement.hierarchy import Hierarchy
from neurde.solver.finite_volume.amr.register import FluxRegister
from neurde.solver.finite_volume.amr.space import PopulationSpace

if TYPE_CHECKING:
    from neurde.fields import Fields
    from neurde.grid.patch import Patch
    from neurde.solver.finite_volume.solver import FiniteVolumeSolver

Tensor = torch.Tensor


@dataclass(frozen=True)
class CoarseState:
    """
    The coarse level's populations as the transfers see them.

    Args:
        coordinates: The coordinates of each population by label, ``(B, M, *cells)``.
    """

    coordinates: dict[str, Tensor]

    def between(self, later: CoarseState, theta: float) -> CoarseState:
        """
        Interpolate linearly in time between this state and a later one.

        The state is this one at ``theta = 0`` and *later* at ``theta = 1``. The
        interpolation is linear, because the coordinates are linear in the populations.

        Args:
            later: The coarse state after the step.
            theta: The fraction of the coarse step, from 0 to 1.

        Returns:
            The state at ``theta``.
        """
        return CoarseState(
            {
                label: (1.0 - theta) * values + theta * later.coordinates[label]
                for label, values in self.coordinates.items()
            }
        )


class FiniteVolumeHierarchy(Hierarchy["FiniteVolumeSolver"]):
    """
    A coarse finite-volume solver level and a refined *patch* of it.

    Args:
        coarse: The solver of the run's level.
        fine: The solver of the patch, built on the padded patch with an open boundary.
        patch: The box of the coarse level that the fine level refines.

    Raises:
        ValueError: If the levels differ in populations, dimension or fluid, if the
            patch solver's cell count or cell size does not match the patch, or if the
            patch has fewer ghost cells than a face reads.
        NotImplementedError: If the patch spans an axis, or the patch and its halo do not
            lie inside the domain along every axis.
    """

    def __init__(
        self, coarse: FiniteVolumeSolver, fine: FiniteVolumeSolver, patch: Patch
    ) -> None:
        super().__init__(coarse, fine, patch)
        self.labels = tuple(coarse.kinetics.populations.labels)
        self.register = FluxRegister(patch)
        self._patch_step = 0.0
        """
        The length of the patch step in flight.

        The register weights its fluxes by it.
        """
        self._validate()
        self.coarse_space, self.fine_space = (
            PopulationSpace(solver) for solver in (coarse, fine)
        )

    @staticmethod
    def require_interior(patch: Patch) -> None:
        """
        Refuse a patch that spans an axis, before a solver is built for it.

        Args:
            patch: The patch to check.

        Raises:
            NotImplementedError: If the patch spans an axis of the coarse level.
        """
        if patch.through:
            raise NotImplementedError(
                "a finite-volume patch lies inside the domain along every axis, not "
                f"through axes {patch.through}"
            )

    def _validate(self) -> None:
        coarse, fine, patch = self.coarse, self.fine, self.patch
        if tuple(fine.kinetics.populations.labels) != self.labels:
            raise ValueError("the two levels hold different populations")
        self.require_interior(patch)
        grid, fine_grid = coarse.context.grid, fine.context.grid
        if patch.dim != grid.D or fine_grid.D != grid.D:
            raise ValueError("the patch and both levels need the same dimension")
        if fine_grid.counts != patch.shape:
            raise ValueError(
                f"the patch solver has {fine_grid.counts} cells, the padded patch {patch.shape}"
            )
        if abs(fine_grid.dx * patch.ratio - grid.dx) > 1e-12 * grid.dx:
            raise ValueError(
                f"the patch cell {fine_grid.dx} is not the coarse cell {grid.dx} over {patch.ratio}"
            )
        nu_coarse = coarse.physics.kinematic_viscosity_lattice
        nu_fine = fine.physics.kinematic_viscosity_lattice
        if nu_coarse is not None and nu_fine is not None:
            if not torch.allclose(nu_coarse, nu_fine, rtol=1e-9):
                raise ValueError(
                    f"the levels describe different fluids: a kinematic viscosity of {float(nu_coarse):.6g} "
                    f"on the coarse level and {float(nu_fine):.6g} on the patch (a Reynolds "
                    "number is measured on physics.parameters.reference.length, which the "
                    "patch's case states as the coarse level's; unstated, on the domain's "
                    "first length, which a patch does not share)"
                )
        reach = fine.transport.reach
        if patch.ghost < reach:
            raise ValueError(
                f"{patch.ghost} ghost cells are fewer than the {reach} a face reads"
            )
        for axis, (low, high, count) in enumerate(
            zip(patch.lo, patch.hi, grid.counts, strict=True)
        ):
            if low < patch.halo + 1 or high > count - patch.halo - 1:
                raise NotImplementedError(
                    f"the patch and its halo must lie inside the domain along axis {axis}"
                )

    def _record_fine(self, axis: int, fluxes: Sequence[tuple[Tensor, Tensor]]) -> None:
        self.register.record_fine(axis, fluxes, self._patch_step)

    # ------------------------------------------------------------------ transfers

    def _window(self) -> tuple[slice, ...]:
        """Select the coarse cells that the padded patch is interpolated from."""
        patch = self.patch
        reach = patch.halo + 1
        return tuple(
            slice(low - reach, high + reach)
            for low, high in zip(patch.lo, patch.hi, strict=True)
        )

    def coarse_state(self, coarse: Fields) -> CoarseState:
        """
        Read the coordinates of the coarse level's cells.

        Args:
            coarse: The coarse level's carrier.

        Returns:
            The coarse state of *coarse*.
        """
        return CoarseState(self.coarse_space.encode(coarse))

    def prolonged(self, coarse: CoarseState) -> dict[str, Tensor]:
        """
        Interpolate the coordinates of the padded patch's populations.

        The coordinates are the populations.

        Args:
            coarse: The coarse state to interpolate from.

        Returns:
            The coordinates by label, over the padded patch.
        """
        window = (slice(None), slice(None), *self._window())
        return {
            label: prolong(coordinates[window], self.patch.ratio, self.patch.dim)
            for label, coordinates in coarse.coordinates.items()
        }

    def refresh(self, solver: FiniteVolumeSolver, fields: Fields) -> None:
        """
        Recompute the observables and equilibria that the populations of *fields* imply.

        Args:
            solver: The solver of the level that holds *fields*.
            fields: The carrier to update in place.
        """
        solver.kinetics.conserved_from_pops(fields)
        solver.kinetics.pressure(fields.observables)
        solver.compute_equilibrium_populations(fields)

    def _patch_cells(self, *, interior: bool) -> Tensor:
        """Mask the patch's own cells or its ghost ring, ``(1, 1, *cells)``."""
        patch = self.patch
        cells = torch.zeros(
            (1, 1, *patch.shape), dtype=torch.bool, device=self.fine.numeric.device
        )
        cells[
            (
                0,
                0,
                *(slice(patch.ghost, patch.ghost + n) for n in patch.interior),
            )
        ] = True
        return cells if interior else ~cells

    def match_step(
        self, fields: Fields, cells: Tensor | None, *, dt_from: float, dt_to: float
    ) -> None:
        """
        Move the non-equilibrium part of the populations from one step to another.

        The stored population is ``phi~ = phi - (dt / 2) Omega``, and a collision reads it as
        the population of the step that it takes. Its non-equilibrium part is
        ``(1 + dt / 2 t)`` times that of ``phi``, with ``t`` the viscous time of the
        population. The two levels take steps of different lengths. A population that moves
        from one level to the other therefore keeps ``phi`` and changes this factor. The
        non-equilibrium part is multiplied by ``(2 t + dt_to) / (2 t + dt_from)``. The
        equilibrium is that of the observables of *fields*, which the move leaves as they are.
        Only a gas with a heat flux that relaxes at a time of its own, and a source, move
        by a different factor, and the method does not account for them.

        Args:
            fields: The patch's carrier, updated in place. Its observables and equilibria are
                current.
            cells: A boolean mask over the cells to move, ``(1, 1, *cells)``. ``None``
                selects all of them.
            dt_from: The step that the populations of *fields* are stored for.
            dt_to: The step that they are stored for after the move.
        """
        collision = self.fine.collision
        collision.cell_viscous_time(fields, dt_to)
        taus = collision.population_taus(fields, dt_to)
        for population in self.fine.kinetics.populations.populations:
            tau = taus[population.label]
            scale = (2.0 * tau + dt_to) / (2.0 * tau + dt_from)
            equilibrium = fields.dists[population.equilibrium]
            moved = equilibrium + scale * (fields.dists[population.label] - equilibrium)
            fields.dists[population.label] = (
                moved
                if cells is None
                else torch.where(cells, moved, fields.dists[population.label])
            )

    def fill_ghosts(
        self, fine: Fields, coarse: CoarseState, *, coarse_dt: float, fine_dt: float
    ) -> None:
        """
        Overwrite the ghost cells of the patch with the interpolated coarse level.

        The ghost cells take the non-equilibrium part of the step of the patch
        (:meth:`match_step`).

        Args:
            fine: The patch's carrier, updated in place.
            coarse: The coarse state at the time of the patch step.
            coarse_dt: The step that the coarse populations are stored for.
            fine_dt: The step that the patch is about to take.
        """
        inside = (slice(None), slice(None), *self.patch.inside)
        coordinates = self.prolonged(coarse)
        for label, own in self.fine_space.encode(fine).items():
            coordinates[label][inside] = own[inside]
        ring = self._patch_cells(interior=False)
        self.fine_space.decode(fine, coordinates, ring)
        self.refresh(self.fine, fine)
        self.match_step(fine, ring, dt_from=coarse_dt, dt_to=fine_dt)

    @override
    def initial_patch(self, coarse: Fields) -> Fields:
        """
        Build the patch's carrier at the start from the interpolated coarse populations.

        The populations take the non-equilibrium part of the patch's step
        (:meth:`match_step`). The step of the coarse level is its own CFL step, and that of
        the patch is the ratio of it.

        Args:
            coarse: The coarse level's carrier.

        Returns:
            The carrier of the padded patch.
        """
        state = self.coarse_state(coarse)
        fine = self.fine.seed_populations_from_observables(
            self.fine.initialize_from_primitives(self._primitives(coarse)),
            settle=False,
        )
        self.fine_space.decode(fine, self.prolonged(state), None)
        self.refresh(self.fine, fine)
        coarse_dt = float(
            self.coarse.step_policy.compute_dt(observables=coarse.observables)
        )
        self.match_step(
            fine, None, dt_from=coarse_dt, dt_to=coarse_dt / self.patch.ratio
        )
        return fine

    def _primitives(self, coarse: Fields) -> dict[str, Tensor]:
        """Make placeholder observables of the padded patch."""
        # The populations replace these observables.
        like = coarse.observables
        shape = self.patch.shape
        return {
            name: torch.ones(
                (1, like[name].shape[1], *shape),
                dtype=like[name].dtype,
                device=like[name].device,
            )
            if name != "velocity"
            else torch.zeros(
                (1, like[name].shape[1], *shape),
                dtype=like[name].dtype,
                device=like[name].device,
            )
            for name in (
                self.fine.kinetics.populations.mass_observable,
                "velocity",
                "temperature",
            )
        }

    def average_down(
        self, coarse: Fields, fine: Fields, *, coarse_dt: float, fine_dt: float
    ) -> None:
        """
        Replace the coarse cells under the patch with the fine mean.

        Each coarse cell takes the mean of the fine cells in it. The mean is taken of the
        populations at the non-equilibrium part of the coarse step (:meth:`match_step`).

        Args:
            coarse: The coarse level's carrier, updated in place.
            fine: The patch's carrier.
            coarse_dt: The step that the coarse populations are stored for.
            fine_dt: The step that the patch populations are stored for.
        """
        patch = self.patch
        fine_inside = (slice(None), slice(None), *patch.inside)
        coarse_inside = (slice(None), slice(None), *patch.covered)
        fine = fine.clone()
        self.refresh(self.fine, fine)
        self.match_step(fine, None, dt_from=fine_dt, dt_to=coarse_dt)
        fine_coordinates = self.fine_space.encode(fine)
        coordinates = self.coarse_space.encode(coarse)
        for label in self.labels:
            coordinates[label][coarse_inside] = restrict(
                fine_coordinates[label][fine_inside], patch.ratio, patch.dim
            )
        beneath = torch.zeros(
            (1, 1, *coordinates[self.labels[0]].shape[2:]),
            dtype=torch.bool,
            device=self.coarse.numeric.device,
        )
        beneath[coarse_inside] = True
        self.coarse_space.decode(coarse, coordinates, beneath)

    # --------------------------------------------------------------------- the step

    @override
    def step(
        self, coarse: Fields, fine: Fields, *, time_left: float | None = None
    ) -> tuple[Fields, Fields, bool]:
        """
        Take one step of the coarse level and the steps of the patch that cover it.

        The coarse step is the smallest of three times. These are its own CFL step,
        ``ratio`` times the patch's CFL step, and *time_left*. The coarse level steps first.
        The patch then steps until it has covered the coarse step. Each patch step is the
        remainder divided by the fewest equal steps that its CFL condition allows. It starts
        from ghost cells filled from the coarse level, interpolated in time to the start of
        that step. If every trial is accepted, the step averages the fine solution down and
        refluxes the coarse cells beside the patch. A refusal gives back the fields as they
        were.

        Args:
            coarse: The coarse level's carrier.
            fine: The patch's carrier.
            time_left: The time to the end of a bounded run. ``None`` leaves the step
                unbounded.

        Returns:
            The new coarse carrier, the new patch carrier and whether the step was accepted.
        """
        for solver, fields in ((self.coarse, coarse), (self.fine, fine)):
            if "time" not in fields.observables:
                start_clock(
                    fields.observables,
                    index=0,
                    dtype=solver.numeric.dtype,
                    device=solver.numeric.device,
                    dt=0.0,
                )
        dt = min(
            float(self.coarse.step_policy.compute_dt(observables=coarse.observables)),
            self.patch.ratio
            * float(self.fine.step_policy.compute_dt(observables=fine.observables)),
            float("inf") if time_left is None else time_left,
        )
        roundoff = 8.0 * self.fine.numeric.eps
        before = (coarse.clone(), fine.clone())
        earlier = self.coarse_state(before[0])
        self.register.begin()
        self.coarse.transport.flux_tap = self.register.record_coarse
        self.fine.transport.flux_tap = self._record_fine
        try:
            self.coarse.step_policy.begin_step(time_left=dt)
            accepted, new_coarse = self.coarse.trial(coarse)
            later = self.coarse_state(new_coarse) if accepted else earlier
            elapsed = 0.0
            while accepted and dt - elapsed > roundoff * dt:
                self.fill_ghosts(
                    fine,
                    earlier.between(later, elapsed / dt),
                    coarse_dt=dt,
                    fine_dt=dt / self.patch.ratio,
                )
                allowed = float(
                    self.fine.step_policy.compute_dt(observables=fine.observables)
                )
                left = dt - elapsed
                self._patch_step = left / max(
                    1, math.ceil(left / allowed * (1.0 - roundoff))
                )
                self.fine.step_policy.begin_step(time_left=self._patch_step)
                accepted, fine = self.fine.trial(fine)
                elapsed += float(fine.observables["dt"])
        finally:
            self.coarse.transport.flux_tap = None
            self.fine.transport.flux_tap = None
        if not accepted:
            return before[0], before[1], False
        self.average_down(new_coarse, fine, coarse_dt=dt, fine_dt=self._patch_step)
        coordinates = self.coarse_space.encode(new_coarse)
        touched = self.register.reflux(
            coordinates,
            self.labels,
            dt=dt,
            dx=self.coarse.context.grid.dx,
            encode_coarse=self.coarse_space.encode_flux,
            encode_fine=self.fine_space.encode_flux,
        )
        self.coarse_space.decode(new_coarse, coordinates, touched)
        self.refresh(self.coarse, new_coarse)
        self.refresh(self.fine, fine)
        return new_coarse, fine, True

    @override
    def on_reject(self, *, consecutive_fails: int) -> tuple[bool, str | None]:
        """
        Give up when the policy of either level does.

        The level that refused has cut its own CFL number, so the retry's step is smaller
        with no other state.

        Args:
            consecutive_fails: The number of refused trials in a row.

        Returns:
            Whether to stop, and the reason when it does.
        """
        for solver in (self.coarse, self.fine):
            stop, reason = solver.step_policy.on_reject(
                consecutive_fails=consecutive_fails
            )
            if stop:
                return True, reason
        return False, None

    @override
    def log_reject(self, *, t: float, accepted_steps: int, fail_index: int) -> None:
        for solver in (self.coarse, self.fine):
            solver.step_policy.log_reject(
                t=t, accepted_steps=accepted_steps, fail_index=fail_index
            )

    def composite_integral(self, coarse: Tensor, fine: Tensor) -> Tensor:
        """
        Integrate over the composite grid a field given on each level.

        The integral is :meth:`~neurde.grid.patch.Patch.composite_integral`.

        Args:
            coarse: The field on the coarse level.
            fine: The field on the padded patch.

        Returns:
            The integral of the field over the composite grid.
        """
        return self.patch.composite_integral(
            coarse,
            fine,
            coarse_dx=self.coarse.context.grid.dx,
            fine_dx=self.fine.context.grid.dx,
        )
