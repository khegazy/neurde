# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The stencil of a face pass: the cells around the interface and their populations.

The populations are those seen from the frame of the face [@Kallikounis2022, Sec. III B 3].
The stencil is built once per pass from the bar-plus populations (:func:`build_face_stencil`).
The sample then reads its states in the frame of the face (:func:`stencil_pops`).

The file is separate because it is the first phase of the pass. It cuts the stencil from the
cell fields and the boundary. ``forcing`` imports :func:`ghost_strip`, and ``muscl`` imports
the stencil populations. ``face_stencil`` holds only the containers and the layout of the
stencil.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal

import torch

from neurde.config.common.boundary_conditions import GhostSpec, PeriodicFace
from neurde.fields import Fields
from neurde.kinetic.contracts import NodeFrame
from neurde.solver.finite_volume.boundaries.ghost_states import (
    GhostContext,
    ghost_state,
)
from neurde.solver.finite_volume.boundaries.registry import finite_volume_face
from neurde.solver.finite_volume.transport.dugks.face_axis import FaceAxis
from neurde.solver.finite_volume.transport.dugks.face_stencil import (
    FaceNeighbour,
    FacePassStencil,
    build_face_pass_stencil_from_splits,
    extend_fields_with_normal_ghosts,
    face_tangent_dims,
    split_fields_normal_stencil,
    split_fields_tangent_stencil_one_axis,
    to_face_canonical,
)
from neurde.utils.layout import normal_boundary_slice

if TYPE_CHECKING:
    from neurde.context.numeric import Numeric
    from neurde.grid import SpatialGrid
    from neurde.solver.finite_volume.boundaries.state import BoundaryState
    from neurde.solver.finite_volume.boundaries.walls import GhostWalls
    from neurde.solver.finite_volume.populations.frames import FrameMap, Moments
    from neurde.solver.finite_volume.populations.kinetics import Kinetics
    from neurde.solver.finite_volume.transport.dugks.face_pass.context import (
        FacePassContext,
    )

Tensor = torch.Tensor


@dataclass(frozen=True)
class SidePops:
    """
    The populations of one side of the interface and its tangent neighbours.

    The neighbours are by tangent axis, nearest first.

    Args:
        cell: Populations of the cell by label.
        tangent_minus: Populations of the neighbours on the low side, per tangent axis.
        tangent_plus: Populations of the neighbours on the high side, per tangent axis.
    """

    cell: Mapping[str, Tensor]
    tangent_minus: tuple[tuple[Mapping[str, Tensor], ...], ...] = ()
    tangent_plus: tuple[tuple[Mapping[str, Tensor], ...], ...] = ()


@dataclass(frozen=True)
class StencilPops:
    """
    The populations of every state of a stencil in the face frame.

    The layout is that of the stencil
    (:class:`~neurde.solver.finite_volume.transport.dugks.face_stencil.FacePassStencil`).

    Args:
        left: Populations of the cell below the face and its tangent neighbours.
        right: Populations of the cell above the face and its tangent neighbours.
        halos_left: Populations of the halo cells below the left cell.
        halos_right: Populations of the halo cells above the right cell.
    """

    left: SidePops
    right: SidePops
    halos_left: tuple[Mapping[str, Tensor], ...] = ()
    halos_right: tuple[Mapping[str, Tensor], ...] = ()

    @classmethod
    def of_stencil(
        cls, stencil: FacePassStencil, parts: Sequence[Mapping[str, Tensor]]
    ) -> StencilPops:
        """
        Lay out *parts* as the stencil is laid out.

        Args:
            stencil: Stencil that gives the layout.
            parts: Populations by label, one entry per state in ``stencil.nodes()``.

        Returns:
            The populations in the layout of *stencil*.
        """
        it = iter(parts)

        def line(
            of: Sequence[tuple[Fields, ...]],
        ) -> tuple[tuple[Mapping[str, Tensor], ...], ...]:
            return tuple(tuple(next(it) for _ in axis) for axis in of)

        def side(of: FaceNeighbour) -> SidePops:
            return SidePops(
                cell=next(it),
                tangent_minus=line(of.tangent_minus),
                tangent_plus=line(of.tangent_plus),
            )

        left, right = side(stencil.left), side(stencil.right)
        return cls(
            left,
            right,
            tuple(next(it) for _ in stencil.halos_left),
            tuple(next(it) for _ in stencil.halos_right),
        )


def build_face_stencil(
    face_axis: FaceAxis,
    bar_plus: Mapping[str, Tensor],
    fields: Fields,
    *,
    numeric: Numeric,
    kinetics: Kinetics,
    grid: SpatialGrid,
    boundary: BoundaryState,
    dt: float | Tensor,
    radius: int,
    walls: GhostWalls | None = None,
    flags: Mapping[int, Tensor] | None = None,
) -> FacePassStencil:
    """
    Build the face-canonical stencil: normal ghosts and ``Nt = dim - 1`` tangent splits.

    The stencil holds the cells that a reconstruction of *radius* reads. These are
    ``radius`` halos beyond each of the two cells along the normal, and ``radius`` tangential
    neighbours on each side of them.

    A reflective face of the domain is the mirror image of the cells at it, at every depth
    along the normal and along a tangent. An open face is the cell at it, repeated whole
    (:func:`ghost_strip`). Any other face is the one ghost cell of its condition, repeated.
    With *walls*, the solid side of each wall face becomes the reflection of its fluid side
    once the stencil is cut (:meth:`GhostWalls.mirror_stencil`).

    A reconstruction that steps in discontinuities reads *flags*. The stencil then carries
    the flags of its two donors along the normal and along each tangent
    (:class:`~neurde.solver.finite_volume.transport.dugks.face_stencil.DonorFlags`). The ghost cells
    of a reflective face carry the flags of the cell that they image. The ghost cells of any
    other face carry none.

    In 1D ``Nt = 0``, and the canonical layout is the identity when the normal is already
    last. Higher ``Nt`` packs one
    :class:`~neurde.solver.finite_volume.transport.dugks.face_stencil.Fields` per tangent axis. The
    face pass stacks the populations to ``(..., Q, Nt)``.

    Args:
        face_axis: Geometry of the face normal.
        bar_plus: Bar-plus populations by label, in the storage layout.
        fields: Cell fields. The observables give the observables of the cells.
        numeric: Numeric of the run.
        kinetics: Kinetics of the run.
        grid: Grid of the run.
        boundary: Domain boundary of the run.
        dt: Length of this trial step.
        radius: Radius of the reconstruction, in cells.
        walls: Ghost cells of the solid obstacles. ``None`` when the run has none.
        flags: Cells that hold a discontinuity along each spatial axis, shape
            ``(B, 1, *spatial)`` by axis. ``None`` when the reconstruction does not step.

    Returns:
        The stencil of the face pass.

    Raises:
        ValueError: If only one of the low and the high boundary on the normal is periodic.
        RuntimeError: If the tangent axis count of the tensors differs from that of the
            physical axes.
    """
    dim = grid.D
    spatial_axis = face_axis.normal_axis
    observables = fields.observables
    storage_normal_dim = face_axis.storage_normal_dim
    axis_label = face_axis.axis_label
    physical_tangents = face_axis.tangent_axes

    mass = kinetics.populations.mass_observable
    rho_c = to_face_canonical(observables[mass], storage_normal_dim)
    u_c = to_face_canonical(observables["velocity"], storage_normal_dim)
    T_c = to_face_canonical(observables["temperature"], storage_normal_dim)
    porosity_c = (
        to_face_canonical(observables["porosity"], storage_normal_dim)
        if "porosity" in observables
        else None
    )
    labels = kinetics.populations.labels
    normal_dim = -1  # counted from the end: a vector population has more leading axes
    field_map = {
        mass: rho_c,
        "velocity": u_c,
        "temperature": T_c,
        **{
            label: to_face_canonical(bar_plus[label], storage_normal_dim)
            for label in labels
        },
    }

    # Tangential cell centers for wall / inflow BC on the normal faces, each
    # shaped to broadcast along its own axis of the ``(B, C, *tangents)`` slab.
    n_tangent = dim - 1
    tangent_coords = tuple(
        grid.cell_centers(t_axis, device=numeric.device, dtype=numeric.dtype).view(
            -1, *([1] * (n_tangent - 1 - k))
        )
        for k, t_axis in enumerate(physical_tangents)
    )

    bc_normal_low = boundary.face(spatial_axis, "low")
    bc_normal_high = boundary.face(spatial_axis, "high")
    if isinstance(bc_normal_low, PeriodicFace) != isinstance(
        bc_normal_high, PeriodicFace
    ):
        raise ValueError(
            f"Periodic {axis_label} boundaries require "
            "both low and high to be periodic."
        )
    flag_axes = (
        {}
        if flags is None
        else {
            "flag_normal": spatial_axis,
            **{f"flag_tangent{k}": t for k, t in enumerate(physical_tangents)},
        }
    )
    for name, axis in flag_axes.items():
        assert flags is not None
        field_map[name] = to_face_canonical(
            flags[axis].to(rho_c.dtype), storage_normal_dim
        )
    if porosity_c is not None:
        # The cells of the stencil hold the populations per unit of fluid volume: the
        # carrier's are per bulk volume, ``eps`` times them.
        for name in (mass, *labels):
            field_map[name] = field_map[name] / porosity_c
    wall_names: tuple[str, ...] = ()
    if walls is not None:
        solid_c = walls.ids.movedim(spatial_axis, -1).to(rho_c.dtype)
        field_map["solid"] = solid_c.reshape(1, 1, *solid_c.shape)
        wall_names = ("solid",)
    if isinstance(bc_normal_low, PeriodicFace):
        extended = extend_fields_with_normal_ghosts(
            field_map, normal_dim=normal_dim, periodic=True, width=radius + 1
        )
    else:
        ghosts = {
            side: ghost_strip(
                field_map,
                side,
                bc=bc,
                kinetics=kinetics,
                axis=spatial_axis,
                dim=normal_dim,
                width=radius + 1,
            )
            if finite_volume_face(bc.type).ghost_cells != "state"
            else normal_ghost_state(
                side,
                bc=bc,
                spatial_axis=spatial_axis,
                normal_dim=normal_dim,
                cell_observables={
                    mass: rho_c,
                    "velocity": u_c,
                    "temperature": T_c,
                    **({"porosity": porosity_c} if porosity_c is not None else {}),
                },
                tangents=tangent_coords,
                time=observables["time"],
                kinetics=kinetics,
                grid=grid,
                dt=dt,
            )
            for side, bc in (("low", bc_normal_low), ("high", bc_normal_high))
        }
        for side, bc in (("low", bc_normal_low), ("high", bc_normal_high)):
            # a reflected cell holds the discontinuity flags of the cell it images
            for name in (
                wall_names
                if finite_volume_face(bc.type).ghost_cells == "mirror"
                else (*wall_names, *flag_axes)
            ):
                ghosts[side][name] = torch.zeros_like(
                    field_map[name].narrow(normal_dim, 0, 1)
                )
        extended = extend_fields_with_normal_ghosts(
            field_map,
            ghost_low=ghosts["low"],
            ghost_high=ghosts["high"],
            normal_dim=normal_dim,
            width=radius + 1,
        )

    normal = split_fields_normal_stencil(
        extended,
        normal_dim=normal_dim,
        field_names=(
            mass,
            "velocity",
            "temperature",
            *labels,
            *wall_names,
            *flag_axes,
        ),
        width=radius + 1,
    )

    tensor_tangents = tuple(
        axis - rho_c.ndim for axis in face_tangent_dims(rho_c, n_tangent=n_tangent)
    )
    if len(tensor_tangents) != len(physical_tangents):
        raise RuntimeError(
            f"tangent axis count mismatch: tensor={tensor_tangents}, "
            f"physical={physical_tangents}"
        )

    tangent_names = ("velocity", "temperature", *labels, *wall_names)
    tangents = []
    for t_tensor, t_phys in zip(tensor_tangents, physical_tangents, strict=True):
        bc_low, bc_high = (boundary.face(t_phys, side) for side in ("low", "high"))
        reflected = any(
            finite_volume_face(bc.type).ghost_cells == "mirror"
            for bc in (bc_low, bc_high)
        )
        ghost_low, ghost_high = (
            (
                ghost_strip(
                    {name: extended[name] for name in tangent_names},
                    side,
                    bc=bc,
                    kinetics=kinetics,
                    axis=t_phys,
                    dim=t_tensor,
                    width=radius + 1,
                )
                for side, bc in (("low", bc_low), ("high", bc_high))
            )
            if reflected
            else (None, None)
        )
        tangents.append(
            split_fields_tangent_stencil_one_axis(
                extended,
                field_names=tangent_names,
                tangent_axis=t_tensor,
                normal_dim=normal_dim,
                bc_tangent_low=bc_low,
                bc_tangent_high=bc_high,
                ghost_low=ghost_low,
                ghost_high=ghost_high,
                width=radius + 1,
                reach=radius,
            )
        )
    wall_faces = None
    if walls is not None:
        # a cell whose criterion reads a solid cell is not flagged: those the stencil mirrors
        # across a wall are never, and the flags go through as they are
        carried = {name: normal[name] for name in flag_axes}
        normal, tangents, wall_faces = walls.mirror_stencil(
            normal, tangents, labels=labels, normal_axis=face_axis.normal_axis
        )
        normal = {**normal, **carried}
    return replace(
        build_face_pass_stencil_from_splits(
            normal, labels=labels, mass_observable=mass, tangents=tangents
        ),
        walls=wall_faces,
    )


def ghost_strip(
    fields: Mapping[str, Tensor],
    side: Literal["low", "high"],
    *,
    bc: GhostSpec,
    kinetics: Kinetics,
    axis: int,
    dim: int,
    width: int,
    aliases: Mapping[str, str] | None = None,
) -> dict[str, Tensor]:
    """
    Cut the cells past the *side* end of *dim* from the cell states of *fields*.

    The fields are cell states in the face-canonical layout. The cells are for the face of
    the physical *axis* whose condition is *bc*. A reflective face gives *width* cells that
    are the mirror image of the cells at it. Any other face gives one cell that repeats the
    cell at the end.

    The cell ``j`` cells past a reflective face is the cell ``j - 1`` in. Its velocity along
    *axis* is reversed. Each population sits on the node whose abscissa is reversed along
    *axis* (:meth:`~neurde.lattice.lattice.Lattice.reflected_nodes`). This is the specular
    reflection of its Grad contract. It is exact in every frame because the frame of the
    ghost is the reflected one. So the face sees a state that is mirror symmetric about it,
    and the mass flux through it is zero to rounding. The *width* cells are laid as they are
    (:func:`~neurde.solver.finite_volume.transport.dugks.face_stencil.extend_face_stencil`): the
    outermost first on the low side, the nearest first on the high side.

    A field named ``velocity`` or ``acceleration`` is a vector. Its component along *axis*
    is reversed. A field named for a population is on its nodes. An alias of *aliases* is
    on its nodes too. Any other field is a scalar, mirrored as it is.

    Args:
        fields: Cell states by name, in the face-canonical layout.
        side: End of *dim* that the ghost cells lie past.
        bc: Boundary condition of the face.
        kinetics: Kinetics that gives the nodes of each population.
        axis: Physical axis of the face.
        dim: Tensor axis of the normal, counted from the end.
        width: Number of ghost cells that a reflective face needs.
        aliases: Fields named by the label of the population that they lie on, such as the
            staged sources of a population. Maps the field name to the label. ``None`` means
            none.

    Returns:
        The ghost cells by field name.
    """
    reflected = finite_volume_face(bc.type).ghost_cells == "mirror"
    nodes = {
        population.label: kinetics.lattice_for(
            population.grad_contract
        ).reflected_nodes((axis,))
        for population in kinetics.populations.populations
    }
    for alias, label in (aliases or {}).items():
        nodes[alias] = nodes[label]
    strips: dict[str, Tensor] = {}
    for name, value in fields.items():
        cells = value.shape[dim]
        if not reflected:
            strips[name] = value.narrow(dim, 0 if side == "low" else cells - 1, 1)
            continue
        strip = value.narrow(dim, 0 if side == "low" else cells - width, width).flip(
            dim
        )
        if name in ("velocity", "acceleration"):
            strip = torch.cat(
                (strip[:, :axis], -strip[:, axis : axis + 1], strip[:, axis + 1 :]),
                dim=1,
            )
        elif name in nodes:
            strip = strip.index_select(1, nodes[name])
        strips[name] = strip
    return strips


def normal_ghost_state(
    side: Literal["low", "high"],
    *,
    bc: GhostSpec,
    spatial_axis: int,
    normal_dim: int,
    cell_observables: Mapping[str, Tensor],
    tangents: tuple[Tensor, ...],
    time: Tensor,
    kinetics: Kinetics,
    grid: SpatialGrid,
    dt: float | Tensor,
) -> dict[str, Tensor]:
    """
    Build the ghost layer past the *side* normal boundary.

    The layer holds the observables of the boundary condition and the equilibrium populations that
    they give, by name. The observables are those of
    :func:`~neurde.solver.finite_volume.boundaries.ghost_states.ghost_state` on the boundary-adjacent
    slice of *cell_observables*. The function gives it the time ``t^n`` of the step (*time*), the
    *dt* of this trial and the mesh spacing along the face normal.

    Args:
        side: Boundary side.
        bc: Boundary condition of the face.
        spatial_axis: Physical axis of the face normal.
        normal_dim: Tensor axis of the normal, counted from the end.
        cell_observables: Cell observables by name, in the face-canonical layout.
        tangents: Tangential cell centres, each shaped to broadcast along its own axis.
        time: The time ``t^n`` of the step.
        kinetics: Kinetics of the run.
        grid: Grid of the run.
        dt: Length of this trial step.

    Returns:
        The ghost observables and equilibrium populations by name.
    """
    density, velocity, temperature = ghost_state(
        observables={
            name: normal_boundary_slice(observable, normal_dim, side)
            for name, observable in cell_observables.items()
        },
        bc=bc,
        ctx=GhostContext(
            kinetics=kinetics,
            axis=spatial_axis,
            tangents=tangents,
            time=time,
            dt=dt,
            spacing=grid.dx,
        ),
    )
    if "porosity" in cell_observables:
        # the ghost is the pore variables of the state it states, and the stencil holds
        # the intrinsic ones
        density = density / normal_boundary_slice(
            cell_observables["porosity"], normal_dim, side
        )
    # A layer of a one-dimensional run has no spatial axis. The equilibrium reads the
    # velocity along a spatial axis, so the layer gets a unit one for the call.
    layer = normal_boundary_slice(
        cell_observables[kinetics.populations.mass_observable], normal_dim, side
    ).shape
    spatial = len(layer) > 2

    def on_layer(state: Tensor) -> Tensor:
        """Give a state that a boundary condition states the shape of the layer."""
        state = state.reshape(*state.shape, *([1] * (len(layer) - state.ndim)))
        state = state.expand(layer[0], state.shape[1], *layer[2:])
        return state if spatial else state.unsqueeze(-1)

    equilibria = kinetics.equilibrium_populations(
        {
            kinetics.populations.mass_observable: on_layer(density),
            "velocity": on_layer(velocity),
            "temperature": on_layer(temperature),
        }
    )
    return {
        kinetics.populations.mass_observable: density,
        "velocity": velocity,
        "temperature": temperature,
        **{
            label: population if spatial else population.squeeze(-1)
            for label, population in equilibria.items()
        },
    }


def stencil_pops(
    ctx: FacePassContext,
    frame: NodeFrame,
    moments: Mapping[str, Moments],
    *,
    frames: FrameMap,
) -> StencilPops:
    """
    Compute the populations of every stencil state seen from the face frame *frame*.

    The frame map moves the states
    (:meth:`~neurde.solver.finite_volume.populations.frames.FrameMap.stencil_populations`). It starts from
    the moments of the states in their own frames
    (:meth:`~neurde.solver.finite_volume.populations.frames.FrameMap.stencil_moments`).

    Args:
        ctx: Inputs of the pass.
        frame: Frame of the face.
        moments: The stacked moments of each population of the stencil, by label.
        frames: Frame map.

    Returns:
        The populations of the stencil states in the frame of the face.
    """
    return StencilPops.of_stencil(
        ctx.stencil, frames.stencil_populations(ctx.stencil.nodes(), moments, frame)
    )
