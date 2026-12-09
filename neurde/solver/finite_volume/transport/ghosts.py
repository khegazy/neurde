# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
What a semi-Lagrangian window reads past the domain faces.

The file is separate because three layers need the same ghost cells and none owns them. The
semi-Lagrangian transport and the flux read use them for their windows. The DUGKS transport
builds a ``DomainEdges`` for the realizability limiter. The walls import ``Neighbours``.

A node that departs from a cell next to a face reads cells that are not there. The window
reads them off the *extended* state. The window is the stencil of
:class:`~neurde.solver.finite_volume.transport.flux_read.FluxRead`. The extended state holds the
moments of every cell, with ``radius`` more cells on both sides of each axis. A boundary
condition acts on moments, so what it puts past a face is the **raw moments** of the cells
there. They come layer by layer from the face, ``j = 1 .. radius``
cells out:

* ``periodic``: the cells of the other side.
* ``outflow`` and ``zero_gradient``: the cell at the face, repeated. It has no gradient, and
  every moment of it repeats, not only the equilibrium's.
* ``reflective``: the cells at the face, mirrored. The layer ``j`` is the cell ``j - 1`` in.
  The moments odd in the face normal change sign. This is the specular wall. Its
  non-equilibrium stress and heat flux are mirrored too.
* ``fixed_state``: the Maxwellian of the stated primitive state.
* ``fixed_strip``, ``split`` and ``moving_mach_shock``: those states, chosen along the face by
  the masks of :mod:`neurde.solver.finite_volume.boundaries.ghost_states`.

The axes are extended one after the other. The corner of two non-periodic faces is then the
condition of the second face, applied to the ghost cells of the first.

A cell holds its populations in the one frame of the lattice. The window reads the
populations themselves, so there is no frame to move a ghost cell into. The cells at the
face are taken to their raw moments there. The condition acts on those moments. The
populations of the ghost cell are rebuilt from them (:meth:`DomainEdges.extend` with
*populations*). The ghost holds the moments that the Grad contract of its population
preserves, and nothing beyond them. The cells of the domain keep every population they have.
An open face and a reflective one need no rebuilding. The ghost is the own populations of the
cell, repeated or on the mirrored nodes, whole.

This is not in any paper. Other semi-Lagrangian schemes replace the populations of a node whose stencil
is cut by a non-equilibrium extrapolation [@Bhadauria2024]. A ghost cell here is what the condition of the face puts there, as the finite-volume
solver builds it
(:func:`~neurde.solver.finite_volume.transport.dugks.face_pass.stencil.normal_ghost_state`). It is
carried to the depth that a window needs, with the moments of the cell kept where it has
them. At a reflective face that is the exact mirror image of the cells at it, as it is in the
finite-volume step
(:func:`~neurde.solver.finite_volume.transport.dugks.face_pass.stencil.ghost_strip`). So a closed box
keeps its mass to rounding. The ghost is first order at a face that sheds a wave, and mass
leaves through an open face.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, override

import torch

from neurde.config.common.boundary_conditions import (
    GhostSpec,
    NestedSpec,
    PeriodicFace,
)
from neurde.solver.finite_volume.boundaries.ghost_states import (
    GhostContext,
    fixed_state,
    ghost_state,
)
from neurde.solver.finite_volume.boundaries.registry import finite_volume_face
from neurde.solver.finite_volume.populations.frames import (
    entries_populations,
    node_entries,
)
from neurde.utils.differences import neighbours

if TYPE_CHECKING:
    from neurde.grid import SpatialGrid
    from neurde.kinetic.contracts import NodeFrame
    from neurde.solver.finite_volume.boundaries.state import BoundaryState
    from neurde.solver.finite_volume.boundaries.walls import GhostWalls
    from neurde.solver.finite_volume.populations.frames import FrameMap, Moments
    from neurde.solver.finite_volume.populations.kinetics import Kinetics

Tensor = torch.Tensor
type Layers = dict[str, Moments]


@dataclass(frozen=True)
class Neighbours:
    """
    The observables of the cell beyond each cell's lower and upper face along one axis.

    The observables are the mass, ``velocity`` and ``temperature``. Each tensor is as large as the
    box. It holds the cell next to it, or what a boundary condition puts there.

    Args:
        lower: Observables of the cell beyond the lower face, by name.
        upper: Observables of the cell beyond the upper face, by name.
    """

    lower: Mapping[str, Tensor]
    upper: Mapping[str, Tensor]

    @classmethod
    def wrapped(cls, observables: Mapping[str, Tensor], axis: int) -> Neighbours:
        """
        Build the neighbours of a box that wraps around *axis*.

        Args:
            observables: Observables by name, shape ``(B, C, *spatial)``.
            axis: Spatial axis that wraps.

        Returns:
            The neighbours, rolled by one cell along *axis*.
        """
        around = {
            name: neighbours(observable, axis, wrap=True)
            for name, observable in observables.items()
        }
        return cls(
            lower={name: before for name, (before, _) in around.items()},
            upper={name: after for name, (_, after) in around.items()},
        )


@dataclass(frozen=True)
class Ghost:
    """
    The cell beyond one end of an axis, one deep along it.

    Args:
        populations: Populations by label, in the frame of the own ``velocity`` and
            ``temperature`` of the cell.
        velocity: Velocity of the frame of the cell.
        temperature: Temperature of the frame of the cell.
    """

    populations: dict[str, Tensor]
    velocity: Tensor
    temperature: Tensor


class DomainEdges(ABC):
    """
    The cells past the faces of the domain, as raw moments that a window reads.

    The object is built for one step. A face with no resolved spec in *boundary* is open, as
    it is for the finite-volume solver. :class:`FixedDomainEdges` makes a ghost cell of the
    populations of the lattice. Build one with :meth:`build`.

    Args:
        kinetics: Kinetics of the run.
        frames: Frame map.
        grid: Grid of the run.
        boundary: What the case asked for at the faces.
        radius: Number of cells that a window reads past a face.
        time: The time ``t^n`` of the step. The time-dependent conditions read it.
        dt: The step that the trial is taking. The time-dependent conditions read it.
        walls: Ghost cells of the solid obstacles. ``None`` when the run has none.
    """

    def __init__(
        self,
        *,
        kinetics: Kinetics,
        frames: FrameMap,
        grid: SpatialGrid,
        boundary: BoundaryState,
        radius: int,
        time: float | Tensor,
        dt: float | Tensor,
        walls: GhostWalls | None = None,
    ) -> None:
        self.kinetics = kinetics
        self.frames = frames
        self.grid = grid
        self.boundary = boundary
        self.radius = radius
        self.time = time
        self.dt = dt
        self.walls = walls

    @staticmethod
    def build(
        *,
        kinetics: Kinetics,
        frames: FrameMap,
        grid: SpatialGrid,
        boundary: BoundaryState,
        radius: int,
        time: float | Tensor,
        dt: float | Tensor,
        walls: GhostWalls | None = None,
    ) -> DomainEdges:
        """
        Build the edges of the run.

        Args:
            kinetics: Kinetics of the run.
            frames: Frame map.
            grid: Grid of the run.
            boundary: What the case asked for at the faces.
            radius: Number of cells that a window reads past a face.
            time: The time ``t^n`` of the step.
            dt: The step that the trial is taking.
            walls: Ghost cells of the solid obstacles, or ``None`` for a run with none.

        Returns:
            A :class:`FixedDomainEdges`.
        """
        return FixedDomainEdges(
            kinetics=kinetics,
            frames=frames,
            grid=grid,
            boundary=boundary,
            radius=radius,
            time=time,
            dt=dt,
            walls=walls,
        )

    @property
    def periodic(self) -> tuple[bool, ...]:
        """Whether each axis wraps around, one flag per axis."""
        return tuple(
            isinstance(self.boundary.face(axis, "low"), PeriodicFace)
            for axis in range(self.grid.D)
        )

    def extend(
        self,
        moments: Mapping[str, Moments],
        *,
        radius: int | None = None,
        axes: Sequence[int] | None = None,
        populations: Mapping[str, Tensor] | None = None,
    ) -> Layers:
        """
        Extend the *moments* on both sides of every axis, by the radius or by *radius*.

        The function extends along every axis, or along the *axes* in that order. The ghost
        layers lie outermost first on the low side.

        The *moments* are the own entries of the populations
        (:func:`~neurde.solver.finite_volume.populations.frames.node_entries`). *populations* are the
        populations that they are the entries of, in the layout of the cells. The ghost cells
        of a face that is not periodic are the own populations of the cells, repeated (an open
        face) or mirrored (a reflective one). Where the condition makes a state, they are
        rebuilt from their moments (:meth:`FixedDomainEdges.ghost_layers`).

        Args:
            moments: Moments per exponent of each population, by label. Each has shape
                ``(B, *spatial)``.
            radius: Number of ghost cells on each side. ``None`` uses the radius of the
                object.
            axes: Spatial axes to extend, in order. ``None`` extends every axis.
            populations: Populations that *moments* are the entries of.

        Returns:
            The extended moments, by label and exponent.

        Raises:
            ValueError: If an axis has only one periodic face.
        """
        radius = self.radius if radius is None else radius
        extended: Layers = {label: dict(m) for label, m in moments.items()}
        done: list[int] = []
        for axis in range(self.grid.D) if axes is None else axes:
            low, high = (self.boundary.face(axis, side) for side in ("low", "high"))
            if isinstance(low, PeriodicFace) != isinstance(high, PeriodicFace):
                raise ValueError(
                    f"axis {axis}: a periodic boundary needs both faces to be periodic, "
                    f"got {low!r} and {high!r}"
                )
            dim = 1 + axis
            done.append(axis)
            if isinstance(low, PeriodicFace):
                extended = self.wrapped(extended, dim, radius)
                continue
            ghosts = {
                side: self.ghost_layers(
                    bc,
                    extended,
                    axis,
                    side,
                    radius,
                    extended_axes=done,
                    populations=populations,
                )
                for side, bc in (("low", low), ("high", high))
            }
            extended = {
                label: {
                    exponent: torch.cat(
                        [
                            ghosts["low"][label][exponent].flip(dim),
                            value,
                            ghosts["high"][label][exponent],
                        ],
                        dim=dim,
                    )
                    for exponent, value in label_moments.items()
                }
                for label, label_moments in extended.items()
            }
        return extended

    @abstractmethod
    def ghost_layers(
        self,
        bc: GhostSpec,
        extended: Layers,
        axis: int,
        side: str,
        radius: int,
        *,
        extended_axes: Sequence[int],
        populations: Mapping[str, Tensor] | None,
    ) -> Layers:
        """
        Compute the ghost cells past the *side* face of *axis*, layer 1 first.

        Layer 1 is the layer nearest the face. The layers follow along the axis.

        Args:
            bc: Boundary condition of the face.
            extended: Moments of the cells by label and exponent, with the axes in
                *extended_axes* already extended.
            axis: Spatial axis.
            side: ``"low"`` or ``"high"``.
            radius: Number of ghost layers.
            extended_axes: Axes that are already extended.
            populations: Populations that *extended* holds the entries of, or ``None``.

        Returns:
            The ghost moments by label and exponent.
        """

    def beyond(
        self,
        populations: Mapping[str, Tensor],
        observables: Mapping[str, Tensor],
        axis: int,
    ) -> tuple[Ghost, Ghost]:
        """
        Return the cell beyond the low end of *axis* and the one beyond the high end.

        The function reads the *populations* of the cells. Each is in the frame of its
        ``velocity`` and ``temperature`` in *observables*. The ghost is the cell of the other
        end of a periodic axis. Otherwise it is what the condition of the face makes of the end
        cell (:meth:`layers`, in the frame of the ghost that :meth:`neighbours` gives).

        Args:
            populations: Populations of the cells by label.
            observables: Observables of the cells by name. They give the frames.
            axis: Spatial axis.

        Returns:
            The ghost beyond the low end and the ghost beyond the high end.
        """
        dim = self.grid.D
        velocity, temperature = observables["velocity"], observables["temperature"]
        cells = velocity.shape[2 + axis]

        def end(x: Tensor, high: bool, spatial: int) -> Tensor:
            return x.narrow(spatial, cells - 1 if high else 0, 1)

        ends = {
            high: Ghost(
                {
                    label: end(pops, high, pops.ndim - dim + axis)
                    for label, pops in populations.items()
                },
                end(velocity, high, 2 + axis),
                end(temperature, high, 2 + axis),
            )
            for high in (False, True)
        }
        low_bc, high_bc = (self.boundary.face(axis, side) for side in ("low", "high"))
        if isinstance(low_bc, PeriodicFace):
            return ends[True], ends[False]
        beyond = self.neighbours(
            {name: observables[name] for name in self.kinetics.frame_observables}, axis
        )
        ghosts = []
        for high, bc, side_observables in (
            (False, low_bc, beyond.lower),
            (True, high_bc, beyond.upper),
        ):
            near = ends[high]
            frame = self.kinetics.frame_of(near.velocity, near.temperature)
            moments: Layers = {}
            for population in self.kinetics.populations.populations:
                moments[population.label] = self.frames.raw_population_moments(
                    near.populations[population.label],
                    frame,
                    grad_contract=population.grad_contract,
                )
            layers = self.layers(
                bc, moments, axis, "high" if high else "low", 1, extended_axes=()
            )
            velocity_g = end(side_observables["velocity"], high, 2 + axis)
            temperature_g = end(side_observables["temperature"], high, 2 + axis)
            frame_g = self.kinetics.frame_of(velocity_g, temperature_g)
            ghosts.append(
                Ghost(
                    {
                        population.label: self.frames.populations_from_moments(
                            layers[population.label],
                            frame_g,
                            near.populations[population.label],
                            grad_contract=population.grad_contract,
                        )
                        for population in self.kinetics.populations.populations
                    },
                    velocity_g,
                    temperature_g,
                )
            )
        return ghosts[0], ghosts[1]

    def wrapped(self, moments: Layers, dim: int, radius: int) -> Layers:
        """
        Extend *moments* along the storage axis *dim* by wrapping around.

        Args:
            moments: Moments by label and exponent.
            dim: Storage axis to extend.
            radius: Number of cells to wrap on each side.

        Returns:
            The extended moments.
        """
        out: Layers = {}
        for label, label_moments in moments.items():
            out[label] = {}
            for exponent, value in label_moments.items():
                cells = value.shape[dim]
                index = torch.arange(-radius, cells + radius, device=value.device)
                out[label][exponent] = value.index_select(dim, index % cells)
        return out

    def layers(
        self,
        bc: GhostSpec,
        moments: Layers,
        axis: int,
        side: str,
        radius: int,
        *,
        extended_axes: Sequence[int] | None = None,
    ) -> Layers:
        """
        Compute the ghost cells past the *side* face of *axis*, layer 1 first.

        Layer 1 is the layer nearest the face. The layers follow along the axis.

        Args:
            bc: Boundary condition of the face.
            moments: Moments of the cells by label and exponent.
            axis: Spatial axis.
            side: ``"low"`` or ``"high"``.
            radius: Number of ghost layers.
            extended_axes: Axes that are already extended. ``None`` means the axes before
                *axis*.

        Returns:
            The ghost moments by label and exponent.

        Raises:
            ValueError: If *axis* has fewer cells than *radius*.
        """
        dim = 1 + axis
        depth = radius
        near: Layers = {}
        for label, label_moments in moments.items():
            near[label] = {}
            for exponent, value in label_moments.items():
                cells = value.shape[dim]
                if cells < depth:
                    raise ValueError(
                        f"axis {axis} has {cells} cells, fewer than the {depth} the "
                        "window reads past a face"
                    )
                column = (
                    value.narrow(dim, 0, depth)
                    if side == "low"
                    else value.narrow(dim, cells - depth, depth).flip(dim)
                )
                near[label][exponent] = column
        return self.resolve(bc, near, self.context(axis, radius, extended_axes))

    def neighbours(self, observables: Mapping[str, Tensor], axis: int) -> Neighbours:
        """
        Compute the observables of the cell beyond each face along *axis*.

        The observables are the mass, ``velocity`` and ``temperature``. The cell is the next cell.
        At a face that is not periodic it is the ghost cell that the condition puts there
        (:func:`~neurde.solver.finite_volume.boundaries.ghost_states.ghost_state`), the same as in the
        finite-volume solver.

        Args:
            observables: Observables by name, shape ``(B, C, *spatial)``.
            axis: Spatial axis.

        Returns:
            The neighbours along *axis*.

        Raises:
            ValueError: If the axis has only one periodic face.
        """
        low, high = (self.boundary.face(axis, side) for side in ("low", "high"))
        if isinstance(low, PeriodicFace) != isinstance(high, PeriodicFace):
            raise ValueError(
                f"axis {axis}: a periodic boundary needs both faces to be periodic, "
                f"got {low!r} and {high!r}"
            )
        beyond = Neighbours.wrapped(observables, axis)
        if isinstance(low, PeriodicFace):
            return self.walled(observables, axis, beyond, periodic=True)
        dim = 2 + axis
        plain = self.context(axis, 0)
        ctx = GhostContext(
            kinetics=self.kinetics,
            axis=axis,
            tangents=tuple(
                None if tangent is None else tangent.unsqueeze(1)
                for tangent in plain.tangents
            ),
            time=self.time,
            dt=self.dt,
            spacing=plain.spacing,
        )
        cells = observables[self.kinetics.populations.mass_observable].shape[dim]
        lower, upper = dict(beyond.lower), dict(beyond.upper)
        for side, bc in (("low", low), ("high", high)):
            row = {
                name: observable.narrow(dim, 0 if side == "low" else cells - 1, 1)
                for name, observable in observables.items()
            }
            ghosts = dict(
                zip(
                    self.kinetics.frame_observables,
                    ghost_state(observables=row, bc=bc, ctx=ctx),
                    strict=True,
                )
            )
            for name, ghost in ghosts.items():
                if side == "low":
                    lower[name] = torch.cat(
                        [ghost, lower[name].narrow(dim, 1, cells - 1)], dim
                    )
                else:
                    upper[name] = torch.cat(
                        [upper[name].narrow(dim, 0, cells - 1), ghost], dim
                    )
        return self.walled(
            observables, axis, Neighbours(lower=lower, upper=upper), periodic=False
        )

    def walled(
        self,
        observables: Mapping[str, Tensor],
        axis: int,
        beyond: Neighbours,
        *,
        periodic: bool,
    ) -> Neighbours:
        """
        Replace the solid cells of *beyond* by the ghost cells of the walls.

        The replacement is
        :meth:`~neurde.solver.finite_volume.boundaries.walls.GhostWalls.ghost_neighbours`. Without
        walls the function returns *beyond* unchanged.

        Args:
            observables: Observables by name.
            axis: Spatial axis.
            beyond: Neighbours along *axis*.
            periodic: Whether *axis* wraps around.

        Returns:
            The neighbours with the walls applied.
        """
        if self.walls is None:
            return beyond
        return self.walls.ghost_neighbours(observables, axis, beyond, periodic=periodic)

    def context(
        self, axis: int, radius: int, extended_axes: Sequence[int] | None = None
    ) -> GhostContext:
        """
        Build the tangential coordinates of the moment tensors ``(B, *spatial)``.

        The masks of the conditions that vary along a face use them. The tangential axes in
        *extended_axes* are already extended.

        Args:
            axis: Spatial axis of the face normal.
            radius: Number of ghost layers that an extended axis holds.
            extended_axes: Axes that are already extended. ``None`` means the axes before
                *axis*.

        Returns:
            The ghost context of the face.
        """
        grid = self.grid
        tangents = []
        for other in range(grid.D):
            if other == axis:
                continue
            centres = grid.cell_centers(
                other,
                device=self.kinetics.numeric.device,
                dtype=self.kinetics.numeric.dtype,
            )
            if other in (range(axis) if extended_axes is None else extended_axes):
                steps = torch.arange(
                    1, radius + 1, device=centres.device, dtype=centres.dtype
                )
                centres = torch.cat(
                    [
                        centres[0] - grid.dx * steps.flip(0),
                        centres,
                        centres[-1] + grid.dx * steps,
                    ]
                )
            shape = [1] * (1 + grid.D)
            shape[1 + other] = -1
            tangents.append(centres.reshape(shape))
        return GhostContext(
            kinetics=self.kinetics,
            axis=axis,
            tangents=tuple(tangents),
            time=self.time,
            dt=self.dt,
            spacing=grid.dx,
        )

    def resolve(
        self, bc: GhostSpec | NestedSpec, near: Layers, ctx: GhostContext
    ) -> Layers:
        """
        Compute the ghost layers of the condition *bc* from the cells *near* the face.

        The layers come nearest first. The behaviour registered under the ``type`` of *bc*
        gives them. A face with no moment ghost, such as ``fixed_velocity``, raises
        ``ValueError``.

        Args:
            bc: Boundary condition of the face, or a nested spec.
            near: Moments of the cells near the face, nearest first.
            ctx: Ghost context of the face.

        Returns:
            The ghost moments by label and exponent.
        """
        return finite_volume_face(bc.type).ghost_moments(bc, self, near, ctx)

    def maxwellian(self, state: tuple[float, ...], near: Layers) -> Layers:
        """
        Compute the moments of the cells of the primitive state ``(rho, *u, p)``.

        The result is shaped like the layers *near* and holds the moments that they hold.

        Args:
            state: Primitive state ``(rho, *u, p)``.
            near: Layers that give the shape and the moments to hold.

        Returns:
            The moments of the Maxwellian of the state.
        """
        like = next(iter(next(iter(near.values())).values()))
        components = len(next(iter(next(iter(near.values())))))
        mass = self.kinetics.populations.mass_observable
        rho, velocity, temperature = fixed_state(
            {
                mass: torch.zeros_like(like).unsqueeze(1),
                "velocity": like.new_zeros(like.shape[0], components, *like.shape[1:]),
                "temperature": torch.zeros_like(like).unsqueeze(1),
            },
            state,
            kinetics=self.kinetics,
        )
        equilibria = self.kinetics.equilibrium_populations(
            {mass: rho, "velocity": velocity, "temperature": temperature}
        )
        frame = self.kinetics.frame_of(velocity, temperature)
        out: Layers = {}
        for population in self.kinetics.populations.populations:
            moments = self.frames.raw_population_moments(
                equilibria[population.label],
                frame,
                grad_contract=population.grad_contract,
            )
            out[population.label] = {
                exponent: moments[exponent] for exponent in near[population.label]
            }
        return out


class FixedDomainEdges(DomainEdges):
    """
    The edges of a run: a ghost cell holds populations on the lattice nodes.

    The window reads the populations themselves, so a ghost cell holds the populations that
    the condition of its face puts there. An open or reflective face copies or mirrors the
    populations of the cell whole. A face that states a state rebuilds them from moments.
    """

    @override
    def ghost_layers(
        self,
        bc: GhostSpec,
        extended: Layers,
        axis: int,
        side: str,
        radius: int,
        *,
        extended_axes: Sequence[int],
        populations: Mapping[str, Tensor] | None,
    ) -> Layers:
        """
        Compute the ghost cells past the *side* face of *axis*.

        The result is the entries of their populations, layer 1 (nearest the face) first
        along the axis. The function takes the raw moments of the cells at the face in the
        frame of the lattice. The condition acts on those (:meth:`layers`). The populations
        that have them follow from the Grad map. Whatever the cells hold beyond the moments
        that the contract preserves is left out. *entries* are those of the cells
        (:func:`~neurde.solver.finite_volume.populations.frames.node_entries` of *populations*, with the
        cells of a wall already ghosts).

        An open face repeats the cell at it. A reflective face mirrors the cells at it,
        population by population, each on the node of the opposite normal velocity. Both keep
        everything that the cell holds, including what lies beyond the Grad contract.

        Args:
            bc: Boundary condition of the face.
            extended: Entries of the populations of the cells, by label.
            populations: Populations of the cells by label.
            axis: Spatial axis.
            side: ``"low"`` or ``"high"``.
            radius: Number of ghost layers.
            extended_axes: Axes that are already extended.

        Returns:
            The entries of the ghost populations, by label.

        Raises:
            ValueError: If *populations* is ``None``.
        """
        if populations is None:
            raise ValueError(
                "a face rebuilds ghost populations from the populations of the "
                "cells: pass them"
            )
        entries = extended
        dim = self.grid.D
        ghost_cells = finite_volume_face(bc.type).ghost_cells
        if ghost_cells != "state":
            exact: Layers = {}
            for population in self.kinetics.populations.populations:
                like = populations[population.label]
                cells = entries_populations(entries[population.label], like)
                where = like.ndim - dim + axis
                last = cells.shape[where] - 1
                if ghost_cells == "copy":
                    ghost = cells.narrow(
                        where, 0 if side == "low" else last, 1
                    ).repeat_interleave(radius, dim=where)
                else:
                    near = (
                        cells.narrow(where, 0, radius)
                        if side == "low"
                        else cells.narrow(where, last + 1 - radius, radius).flip(where)
                    )
                    nodes = self.kinetics.lattice_for(
                        population.grad_contract
                    ).reflected_nodes((axis,))
                    ghost = near.index_select(1, nodes)
                exact[population.label] = node_entries(ghost, dim)
            return exact
        moments: Layers = {}
        strips: dict[str, Tensor] = {}
        frames: dict[str, NodeFrame] = {}
        for population in self.kinetics.populations.populations:
            like = populations[population.label]
            cells = entries_populations(entries[population.label], like)
            where = like.ndim - dim + axis
            strips[population.label] = (
                cells.narrow(where, 0, radius)
                if side == "low"
                else cells.narrow(where, cells.shape[where] - radius, radius)
            )
            lattice_dim = self.kinetics.lattice_for(population.grad_contract).D
            frames[population.label] = self.kinetics.frame_of(
                strips[population.label].new_zeros(
                    cells.shape[0], lattice_dim, *strips[population.label].shape[-dim:]
                ),
                strips[population.label].new_zeros(
                    cells.shape[0], 1, *strips[population.label].shape[-dim:]
                ),
            )
            moments[population.label] = self.frames.raw_population_moments(
                strips[population.label],
                frames[population.label],
                grad_contract=population.grad_contract,
            )
        layers = self.layers(
            bc, moments, axis, side, radius, extended_axes=extended_axes
        )
        return {
            population.label: node_entries(
                self.frames.populations_from_moments(
                    layers[population.label],
                    frames[population.label],
                    strips[population.label],
                    grad_contract=population.grad_contract,
                ),
                dim,
            )
            for population in self.kinetics.populations.populations
        }


def choose(select: Tensor, where_true: Layers, where_false: Layers) -> Layers:
    """
    Pick the layers of *where_true* where *select* holds and of *where_false* elsewhere.

    A boolean mask picks. A weight in ``[0, 1]`` blends, because the moments are linear in the
    distribution.

    Args:
        select: Boolean mask or weight in ``[0, 1]``.
        where_true: Layers for the places where *select* holds.
        where_false: Layers for the other places.

    Returns:
        The chosen or blended layers.
    """
    out: Layers = {}
    for label, label_moments in where_true.items():
        out[label] = {}
        for exponent, value in label_moments.items():
            other = where_false[label][exponent]
            out[label][exponent] = (
                torch.where(select, value, other)
                if select.dtype == torch.bool
                else select * value + (1.0 - select) * other
            )
    return out
