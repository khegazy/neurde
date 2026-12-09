# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
A coarse lattice Boltzmann level and a refined slab of it, with time refinement.

A population moves one cell along its link in a step. A level's step is therefore tied to
its cell size (acoustic scaling). A patch refined by ``ratio`` takes ``ratio`` steps, each a
``ratio``-th of the coarse step, in a fluid of the same physical viscosity. The relaxation
time differs by level: ``tau_f - 1/2 = ratio (tau_c - 1/2)``. A Reynolds number measured on a
length (``physics.parameters.reference.length``, the same on every level) gives each level its
own time. The hierarchy checks that it did.

The two levels exchange *populations*, as in the volumetric method of [@Rohde2006]. The ghost cells are interpolated in space. The exchange does
not rescale the non-equilibrium part and does not know the collision, so any collision model
of the solver takes part. The relaxation time and its effect stay each level's own.

* *explosion*: The ghost cells of the patch hold the populations of the coarse level after
  its collision, at the time the coarse step starts. They are interpolated to the fine
  cells of a coarse cell. The interpolation is linear with the central slope. It keeps the
  mean of the ``ratio ** dim`` fine cells of a coarse cell equal to the coarse value. Unlike
  the limited slope of the finite-volume solver, it is second order at the smooth extremum
  of a wave. There the limiter would flatten the extremum into an error of the interface.
  The ghost cells do not collide. A population in them moves along its link a cell a step.
  The population that enters the patch at step ``k`` is therefore the one that started
    ``k + 1`` cells out. The link displaces it along the interface. Over the ``ratio``
    steps, the cells of a coarse cell's footprint send the patch exactly what the coarse
    cell sends across the interface.
* *coalescence*: The populations that stream from the patch into the ghost cells are
  carried on. They go to where the link has them at the end of the coarse step. They are
  summed over the patch's steps and averaged over the ``ratio ** dim`` fine cells of a
  coarse cell. The coarse cell next to the patch receives them from the patch. They
  replace the populations of the coarse level's own step, which streamed from cells that
  the patch covers.

Both are mass and momentum conserving by construction. The coarse level on one side of the
interface and the patch on the other count a population moved along a link once. After the step, the coarse cells under the patch take the mean of the fine ones.

This is the slab. A patch that spans the periodic coarse level in full along every axis but
one has two interfaces, each perpendicular to that axis. It has no edge or corner of the
box, where a diagonal link crosses between cells of different coarse cells. The carriers
are in the solver's units, as in the finite-volume hierarchy.

The file is separate from ``neurde.solver.base.refinement.hierarchy``, which holds what both
families share, and from the finite-volume family in ``neurde.solver.finite_volume.amr``. Only
``LBMSolver`` and the tests import it, so the LBM solver's own file does not hold the
exchange.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, override

import torch

from neurde.grid.transfer import prolong, restrict
from neurde.normalization import SOLVER_UNITS
from neurde.solver.base.refinement.hierarchy import Hierarchy
from neurde.utils.limiters import CENTRAL

if TYPE_CHECKING:
    from neurde.fields import Fields, PartitionView
    from neurde.grid.patch import Patch
    from neurde.solver.lbm.solver import LBMSolver

Tensor = torch.Tensor


class LbmHierarchy(Hierarchy["LBMSolver"]):
    """
    A coarse lattice Boltzmann level and a refined slab *patch* of it.

    Args:
        coarse: The solver of the run, the coarse level.
        fine: The solver of the patch, built on the cells of the padded patch.
        patch: The slab, with its ghost and halo cells.
    """

    def __init__(self, coarse: LBMSolver, fine: LBMSolver, patch: Patch) -> None:
        super().__init__(coarse, fine, patch)
        self.labels = tuple(coarse.dist_labels)
        self._validate()
        (self.axis,) = (a for a in range(patch.dim) if a not in patch.through)
        self.position = 2 + self.axis
        """The axis of the carriers' populations that the interfaces are perpendicular
        to."""
        self.links = self._links(coarse)
        """The integer links of the lattice, ``(Q, D)``."""
        normal = self.links[:, self.axis]
        self.to_low = (normal < 0).nonzero().flatten()
        """The links that leave the patch through its low interface."""
        self.to_high = (normal > 0).nonzero().flatten()
        self._sent: dict[str, tuple[Tensor, Tensor]] = {}
        """The ghost cells after the coarse collision, by population: the coarse cells
        beside the patch interpolated to fine cells (low side, high side)."""
        self._received: dict[str, tuple[Tensor, Tensor]] = {}
        """What streamed from the patch into its ghost cells, carried to the end of the
        coarse step and summed over the patch's steps."""
        self._substep = 0
        """The patch step in flight, within the coarse one."""

    @staticmethod
    def require_slab(patch: Patch) -> None:
        """
        Refuse a patch that is not a slab, before a solver is built for it.

        Args:
            patch: The patch to check.

        Raises:
            NotImplementedError: If the patch does not span every axis but one in full.
        """
        if len(patch.through) != patch.dim - 1:
            raise NotImplementedError(
                "a lattice Boltzmann patch is a slab that spans every axis but one in full: "
                "a box has edges where a diagonal link crosses between coarse cells"
            )

    @staticmethod
    def _links(solver: LBMSolver) -> Tensor:
        """The integer links of the solver's lattice, ``(Q, D)``."""
        return solver.transport.lattice.integer_links

    def _validate(self) -> None:
        coarse, fine, patch = self.coarse, self.fine, self.patch
        self.require_slab(patch)
        for solver in (coarse, fine):
            if solver.collision is None:
                raise RuntimeError("the solver is not initialized")
            if solver.physics.populations.vector_components(
                solver.context.grid.components
            ):
                raise NotImplementedError("a vector population is not exchanged yet")
            if (
                solver.forcing_term is not None
                or solver.obstacles.walls is not None
                or solver.obstacles.immersed is not None
            ):
                raise NotImplementedError(
                    "a patch of a case with a forcing term or obstacles is not built"
                )
        if tuple(fine.dist_labels) != self.labels:
            raise ValueError("the two levels hold different populations")
        links, fine_links = self._links(coarse), self._links(fine)
        if links.shape != fine_links.shape or not torch.equal(links, fine_links):
            raise ValueError("the two levels are on different lattices")
        if int(links.abs().max()) != 1:
            raise NotImplementedError(
                "a link longer than one cell crosses the interface beyond its first layer"
            )
        grid, fine_grid = coarse.context.grid, fine.context.grid
        if patch.dim != grid.D or fine_grid.D != grid.D:
            raise ValueError("the patch and both levels need the same dimension")
        if fine_grid.counts != patch.shape:
            raise ValueError(
                f"the patch solver has {fine_grid.counts} cells, the padded patch {patch.shape}"
            )
        # Under `units: lattice` every level's cell is 1, and the ratio is all that says how
        # much smaller the patch's is; in any other system the cells are physical lengths.
        if (
            coarse.context.units.system.name != "lattice"
            and abs(fine_grid.dx * patch.ratio - grid.dx) > 1e-12 * grid.dx
        ):
            raise ValueError(
                f"the patch cell {fine_grid.dx} is not the coarse cell {grid.dx} over {patch.ratio}"
            )
        for axis, (low, high, count) in enumerate(
            zip(patch.lo, patch.hi, grid.counts, strict=True)
        ):
            if axis in patch.through:
                if (low, high) != (0, count):
                    raise ValueError(
                        f"a patch through axis {axis} spans its {count} cells, not {low}..{high}"
                    )
            elif low < patch.halo or high > count - patch.halo:
                raise NotImplementedError(
                    f"the patch and its halo must lie inside the domain along axis {axis}"
                )
        nu_coarse = coarse.physics.kinematic_viscosity_lattice
        nu_fine = fine.physics.kinematic_viscosity_lattice
        if nu_coarse is not None and nu_fine is not None:
            if not torch.allclose(patch.ratio * nu_coarse, nu_fine, rtol=1e-9):
                raise ValueError(
                    "the levels describe different fluids or different time steps: the "
                    f"lattice viscosity of the patch is {float(nu_fine):.6g}, the coarse "
                    f"level's {float(nu_coarse):.6g} times the ratio {patch.ratio} is "
                    f"{float(patch.ratio * nu_coarse):.6g} (a Reynolds number is measured on "
                    "physics.parameters.reference.length, which the patch's case states as the "
                    "coarse level's, and the patch's step is a ratio-th of the coarse one)"
                )

    # ------------------------------------------------------------------ the exchange

    def _periodic(self, planes: Tensor) -> Tensor:
        """
        Pad *planes* with one cell of the wrapped coarse level on each side.

        The padding is on every axis the patch spans in full. The slopes of the
        interpolation read it.

        Returns:
            The padded planes.
        """
        for axis in self.patch.through:
            size = planes.shape[2 + axis]
            planes = torch.cat(
                (
                    planes.narrow(2 + axis, size - 1, 1),
                    planes,
                    planes.narrow(2 + axis, 0, 1),
                ),
                dim=2 + axis,
            )
        return planes

    def _ghost_cells(self, collided: Tensor, *, low: bool) -> Tensor:
        """
        Interpolate the ghost cells on one side of the patch, ``(B, Q, ghost, ...)``.

        The source is the coarse cells beside the box and their neighbours. The ghost
        cells are counted along the normal axis.

        Returns:
            The ghost cells of the side.
        """
        patch = self.patch
        start = patch.lo[self.axis] - patch.halo - 1 if low else patch.hi[self.axis] - 1
        planes = collided.narrow(self.position, start, patch.halo + 2)
        return prolong(self._periodic(planes), patch.ratio, patch.dim, slope=CENTRAL)

    def _read(self, dists: PartitionView) -> None:
        """Interpolate the coarse cells beside the patch after the collision."""
        for label in self.labels:
            collided = dists[f"{label}_collided"]
            self._sent[label] = (
                self._ghost_cells(collided, low=True),
                self._ghost_cells(collided, low=False),
            )

    def _carried(self, planes: Tensor, steps: int) -> Tensor:
        """
        Carry each link's population of *planes* *steps* cells along the link.

        The carry is across the axes the patch spans. The cells a population moves along
        the normal axis are the caller's.

        Returns:
            The carried populations, the shape of *planes*.
        """
        if steps == 0:
            return planes
        carried = planes.clone()
        for link, velocity in enumerate(self.links.tolist()):
            moved = [(axis, steps * velocity[axis]) for axis in self.patch.through]
            moved = [(axis, shift) for axis, shift in moved if shift]
            if moved:
                carried[:, link] = torch.roll(
                    planes[:, link],
                    shifts=tuple(shift for _, shift in moved),
                    dims=tuple(1 + axis for axis, _ in moved),
                )
        return carried

    def _explode(self, dists: PartitionView) -> None:
        """
        Fill the patch's ghost cells with the populations that reach the patch now.

        The populations move along their links without colliding. Those that arrive come
        from the cell ``substep + 1`` cells out in the interpolation of the coarse
        level's. They are carried along the interface.
        """
        patch = self.patch
        ghost = patch.ghost
        interior = patch.interior[self.axis]
        step = self._substep
        planes = torch.arange(ghost, device=self.links.device)
        for label in self.labels:
            collided = dists[f"{label}_collided"]
            low, high = self._sent[label]
            low = low.index_select(self.position, (planes - step).clamp(min=0))
            high = high.index_select(
                self.position, (planes + step).clamp(max=ghost - 1)
            )
            dists[f"{label}_collided"] = torch.cat(
                (
                    self._carried(low, step),
                    collided.narrow(self.position, ghost, interior),
                    self._carried(high, step),
                ),
                dim=self.position,
            )

    def _gather(self, fine: Fields) -> None:
        """
        Add what streamed from the patch into its ghost cells in the step just taken.

        That is the populations in the ghost cell next to the box on the links that
        leave it. The steps of the coarse step that remain carry them along the
        interface.
        """
        patch = self.patch
        low_cell = patch.ghost - 1
        high_cell = patch.ghost + patch.interior[self.axis]
        remaining = patch.ratio - 1 - self._substep
        for label in self.labels:
            populations = fine.dists[label]
            low = populations.narrow(self.position, low_cell, 1)
            high = populations.narrow(self.position, high_cell, 1)
            low = self._carried(low, remaining)[:, self.to_low]
            high = self._carried(high, remaining)[:, self.to_high]
            if label in self._received:
                previous = self._received[label]
                low, high = previous[0] + low, previous[1] + high
            self._received[label] = (low, high)

    def _coalesce(self, coarse: Fields) -> None:
        """Give the coarse cells beside the patch what the patch sent them."""
        patch = self.patch
        ratio = patch.ratio
        for label in self.labels:
            populations = coarse.dists[label]
            for side, links, cell in (
                (0, self.to_low, patch.lo[self.axis] - 1),
                (1, self.to_high, patch.hi[self.axis]),
            ):
                mean = self._received[label][side] / ratio
                for axis in patch.through:
                    mean = mean.unflatten(2 + axis, (-1, ratio)).mean(dim=3 + axis)
                populations.narrow(self.position, cell, 1)[:, links] = mean

    def average_down(self, coarse: Fields, fine: Fields) -> None:
        """
        Replace the coarse cells under the patch with the mean of the fine cells.

        Args:
            coarse: The coarse carrier. The method changes it in place.
            fine: The carrier of the patch.
        """
        patch = self.patch
        for label in self.labels:
            coarse.dists[label][(slice(None), slice(None), *patch.covered)] = restrict(
                fine.dists[label][(slice(None), slice(None), *patch.inside)],
                patch.ratio,
                patch.dim,
            )

    def refresh(self, solver: LBMSolver, fields: Fields) -> None:
        """
        Compute the observables and equilibria that the populations of *fields* imply.

        Args:
            solver: The solver that owns *fields*.
            fields: The carrier to refresh. The method changes it in place.
        """
        solver.compute_observables(fields)
        solver.compute_equilibrium_populations(fields)

    def _prolonged(self, field: Tensor) -> Tensor:
        """
        Interpolate a coarse field to the cells of the padded patch.

        The slopes are central and the interpolation preserves the mean. The source is
        the coarse cells that the padded box covers and their neighbours.

        Returns:
            The interpolated field on the cells of the padded patch.
        """
        patch = self.patch
        low = patch.lo[self.axis] - patch.halo - 1
        high = patch.hi[self.axis] + patch.halo + 1
        window = field.narrow(self.position, low, high - low)
        return prolong(self._periodic(window), patch.ratio, patch.dim, slope=CENTRAL)

    def initial_patch(self, coarse: Fields) -> Fields:
        """
        Build the patch's carrier at the start from the coarse level's populations.

        The populations are interpolated. The observables and the equilibria are what they
        imply.

        Args:
            coarse: The carrier of the coarse level.

        Returns:
            The carrier of the patch, on the cells of the padded patch, in the solver's
            units.
        """
        fine = self.fine.make_fields(
            dists={
                label: self._prolonged(coarse.dists[label]) for label in self.labels
            },
            units=SOLVER_UNITS,
        )
        self.refresh(self.fine, fine)
        return fine

    # ------------------------------------------------------------------------ the step

    @override
    def step(
        self, coarse: Fields, fine: Fields, *, time_left: float | None = None
    ) -> tuple[Fields, Fields, bool]:
        """
        Take one step of the coarse level and the ``ratio`` steps of the patch in it.

        The lattice step is fixed, so a bounded run's end time clips nothing
        (*time_left*). The coarse level collides and streams. The patch then takes
        ``ratio`` steps. The explosion of the populations that the coarse collision left
        fills the ghost cells of each. The coarse cells beside the patch receive the
        coalescence of what the patch sent them. The coarse cells under the patch
        receive the mean of the fine cells. A refusal gives back both levels as they
        were.

        Args:
            coarse: The carrier of the coarse level.
            fine: The carrier of the patch.
            time_left: Ignored. The lattice step is fixed.

        Returns:
            The new coarse carrier, the new carrier of the patch and whether the step
            was accepted. A refused step returns both carriers as they were.
        """
        del time_left
        before = (coarse.clone(), fine.clone())
        self._received.clear()
        self.coarse.collided_hook = self._read
        self.fine.collided_hook = self._explode
        try:
            accepted, new_coarse = self.coarse.trial(coarse)
            for self._substep in range(self.patch.ratio):
                if not accepted:
                    break
                accepted, fine = self.fine.trial(fine)
                if accepted:
                    self._gather(fine)
        finally:
            self.coarse.collided_hook = None
            self.fine.collided_hook = None
        if not accepted:
            return before[0], before[1], False
        self._coalesce(new_coarse)
        self.average_down(new_coarse, fine)
        self.refresh(self.coarse, new_coarse)
        return new_coarse, fine, True

    @property
    @override
    def clock_ratio(self) -> int:
        return self.patch.ratio

    @override
    def on_reject(self, *, consecutive_fails: int) -> tuple[bool, str | None]:
        """Give up on nothing: a lattice Boltzmann trial is always accepted."""
        del consecutive_fails
        return False, None

    @override
    def log_reject(self, *, t: float, accepted_steps: int, fail_index: int) -> None:
        del t, accepted_steps, fail_index

    def composite_integral(self, coarse: Tensor, fine: Tensor) -> Tensor:
        """
        Integrate a field given on each level over the composite grid.

        See :meth:`~neurde.grid.patch.Patch.composite_integral`.

        Args:
            coarse: The field on the coarse level.
            fine: The field on the patch.

        Returns:
            The integral of each channel, shape ``(B, C)``.
        """
        return self.patch.composite_integral(
            coarse,
            fine,
            coarse_dx=self.coarse.context.grid.dx,
            fine_dx=self.coarse.context.grid.dx / self.patch.ratio,
        )
