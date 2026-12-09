# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Out-of-place face and plane helpers for the LBM domain conditions.

The helpers index a face, its interior neighbour or a slab of both. They replace or fill
a face without writing into the input tensor. A face condition such as
:class:`~neurde.solver.lbm.boundaries.domain.inlet.Inlet` must not assign into slices of
population or observable tensors in place. This holds when those tensors take part in a
training graph. Use :func:`replace_movedim_face` or :func:`fill_movedim_face` and not
``field[…] = …``.

The conditions under ``domain/``, the wall manager, the wrapper and ``domain_face``
import these helpers. One file gives them one convention for ``bnd``. It follows the
domain convention: ``0`` selects the lower face along the moved axis and ``1`` the upper
face (``-1 * bnd`` indexing).
"""

from __future__ import annotations

from collections.abc import Collection, Hashable, Mapping, Sequence
from functools import cache
from typing import TYPE_CHECKING, Any

import torch

from neurde.utils.cell_set import CellSet

if TYPE_CHECKING:
    from neurde.fields import Fields
    from neurde.lattice import Lattice
    from neurde.normalization.normalize import Normalize
    from neurde.solver.lbm.boundaries.domain_face import DomainFaceRef
    from neurde.solver.lbm.solver import LBMSolver


def reference_mass(solver: LBMSolver, stated: float | None) -> torch.Tensor:
    """
    Return the mass that a face holds by default, in the solver's frame.

    The mass is the *stated* one, else the mass of the initial condition, else the
    reference mass of the physics, else 1.

    Args:
        solver: The LBM solver.
        stated: Mass that the case states for the face. ``None`` when it states none.

    Returns:
        A 0-d tensor in the solver's units.
    """
    key = solver.physics.populations.mass_observable
    if stated is None:
        stated = solver.context.initial_conditions.get(key)
    if stated is None:
        reference = solver.context.physics_parameters.case.tensor_by_name(key)
        stated = 1.0 if reference is None else float(reference)
    return solver.scalar_to(key, stated)


def channel_weights(lattice: Lattice, temperature: torch.Tensor | None) -> torch.Tensor:
    """
    Return the lattice weights of each channel, at a temperature or the static ones.

    When the weights depend on the cell, the function reads them at the first cell.

    Args:
        lattice: The velocity set.
        temperature: Temperature at which to evaluate the weights. ``None`` selects the
            static weights, or the weights at the reference temperature when the lattice
            has none.

    Returns:
        The weights, shape ``(B, Q)`` or ``(1, Q)``.
    """
    if temperature is None:
        w = lattice.static_weights
        if w is None:
            # Fall back to weights at reference temperature.
            temperature = lattice.numeric.full((1, 1), lattice.reference_temperature)
            w = lattice.weights(temperature)
    else:
        w = lattice.weights(temperature)
    if w.ndim == 1:
        return w.view(1, -1)
    # (B, Q, *spatial) → (B, Q)
    return w.reshape(w.shape[0], w.shape[1], -1)[:, :, 0]


def face_index(bnd: int, axis_size: int) -> int:
    """
    Return the index of a face along an axis.

    Args:
        bnd: Side of the face. 0 is low and 1 is high.
        axis_size: Number of cells along the axis.

    Returns:
        ``0`` for the low face and ``axis_size - 1`` for the high face.
    """
    face = (-1) * bnd
    return face if face >= 0 else axis_size + face


def face_porosity(solver: LBMSolver, dim_idx: int, bnd: int) -> torch.Tensor | None:
    """
    Return the porosity of the cells of a face plane.

    A condition states its values in the superficial variables of a medium, and the face
    cells hold the pore variables. The porosity of the plane converts them.

    Args:
        solver: The LBM solver.
        dim_idx: Index of the normal axis of the face.
        bnd: Side of the face. 0 is low and 1 is high.

    Returns:
        The porosity of the plane, shape ``(1, 1, *tangents)``, or ``None`` where the case
        has no porous medium.
    """
    medium = solver.context.grid.porous_medium
    if medium is None:
        return None
    moved = torch.movedim(medium.porosity, dim_idx, 0)
    return moved[face_index(bnd, moved.shape[0])]


def interior_index(bnd: int, axis_size: int) -> int:
    """
    Return the first fluid node inward of the face along the moved axis.

    Args:
        bnd: Side of the face. 0 is low and 1 is high.
        axis_size: Number of cells along the axis.

    Returns:
        The index of the node. It stays inside the axis.
    """
    face_idx = face_index(bnd, axis_size)
    if bnd == 0:
        return min(face_idx + 1, axis_size - 1)
    return max(face_idx - 1, 0)


def second_interior_index(bnd: int, axis_size: int) -> int:
    """
    Return the node inward of :func:`interior_index`, for a one-sided ``∂_n``.

    Args:
        bnd: Side of the face. 0 is low and 1 is high.
        axis_size: Number of cells along the axis.

    Returns:
        The index of the node. It stays inside the axis.
    """
    int_idx = interior_index(bnd, axis_size)
    if bnd == 0:
        return min(int_idx + 1, axis_size - 1)
    return max(int_idx - 1, 0)


def outward_normal_sign(bnd: int) -> float:
    """
    Return the outward unit normal along a Cartesian face axis.

    Args:
        bnd: Side of the face. 0 is low and 1 is high.

    Returns:
        ``+1`` for the high face and ``-1`` for the low face.
    """
    return 1.0 if bnd == 1 else -1.0


def face_plane(field: torch.Tensor, dim_idx: int, bnd: int) -> torch.Tensor:
    """
    Return the face slab without its length-1 axis, shape ``(B, C, *face)``.

    Args:
        field: Tensor with the normal axis at ``dim_idx``.
        dim_idx: Index of the normal axis. A negative index counts from the last axis.
        bnd: Side of the face. 0 is low and 1 is high.

    Returns:
        The face of ``field``, with the normal axis removed.
    """
    moved = torch.movedim(field, dim_idx, 0)
    return moved[face_index(bnd, moved.shape[0])]


def discretization_scales(
    solver: Normalize,
) -> tuple[float, tuple[float, ...]]:
    """
    Return ``(dt, dx_per_axis)`` of the model's grid from the solver's context.

    The time step ``dt`` counts as 1 when the run has no fixed step (an adaptive step).
    Every axis has the cell size ``context.grid.dx``, so the second element has one
    entry.

    Args:
        solver: The model whose context states the grid.

    Returns:
        The time step, and a tuple that holds the cell size, both in the context's
        units.
    """
    context = solver.context
    dt = context.time.dt
    return (1.0 if dt is None else dt), (context.grid.dx,)


def replace_movedim_face(
    field: torch.Tensor,
    dim_idx: int,
    bnd: int,
    new_face: torch.Tensor,
) -> torch.Tensor:
    """
    Replace one face along an axis without mutating the field.

    Args:
        field: The tensor.
        dim_idx: Index of the normal axis. A negative index counts from the last axis.
        bnd: Side of the face. 0 is low and 1 is high.
        new_face: The new values. Its shape is that of ``field`` without the normal
            axis.

    Returns:
        A new tensor of the shape of ``field``.
    """
    moved = torch.movedim(field, dim_idx, 0)
    face_idx = face_index(bnd, moved.shape[0])
    loc = torch.arange(moved.shape[0], device=field.device).view(
        -1, *([1] * (moved.dim() - 1))
    )
    face_mask = loc == face_idx
    replacement = moved.clone()
    replacement[face_idx] = new_face
    return torch.movedim(torch.where(face_mask, replacement, moved), 0, dim_idx)


def replace_faces_from_equilibria(
    dist: torch.Tensor,
    planes: Sequence[torch.Tensor],
    faces: Sequence[DomainFaceRef],
    *,
    held_back: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    Overwrite each face plane of ``dist`` with an equilibrium plane, one plane per face.

    The populations of a step hold the state less half its source. A face that is reset
    to the equilibrium of the observables it was given is therefore reset to that equilibrium
    less ``held_back``. ``held_back`` is the half step of the source at those observables
    (:func:`~neurde.solver.lbm.forcing.population_source.held_back_populations`).

    Args:
        dist: Populations, shape ``(B, Q, *grid)``.
        planes: The equilibrium of each face, shape ``(B, Q, ...)`` with ``1`` along the
            normal axis of the face.
        faces: The faces, parallel to ``planes``.
        held_back: The half step of the source on the whole grid. ``None`` where the
            step has no source for the population.

    Returns:
        A new tensor of the shape of ``dist``.
    """
    out = dist
    for face, eq in zip(faces, planes):
        moved_eq = torch.movedim(eq, face.dim_idx, 0)[0]
        if held_back is not None:
            moved_eq = moved_eq - face_plane(
                held_back, face.dim_idx, face.face.boundary_index
            )
        out = replace_movedim_face(
            out, face.dim_idx, face.face.boundary_index, moved_eq
        )
    return out


def fill_movedim_face(
    field: torch.Tensor, dim_idx: int, bnd: int, value: float | torch.Tensor
) -> torch.Tensor:
    """
    Fill one face along an axis with a scalar or a 0-d tensor.

    Args:
        field: The tensor.
        dim_idx: Index of the normal axis. A negative index counts from the last axis.
        bnd: Side of the face. 0 is low and 1 is high.
        value: The fill value. A tensor takes the device and dtype of ``field``.

    Returns:
        A new tensor of the shape of ``field``.
    """
    moved = torch.movedim(field, dim_idx, 0)
    face_idx = face_index(bnd, moved.shape[0])
    face_template = moved[face_idx]
    if isinstance(value, torch.Tensor):
        fill = value.reshape(()).to(device=field.device, dtype=field.dtype)
        new_face = torch.ones_like(face_template) * fill
    else:
        new_face = torch.full_like(face_template, value)
    return replace_movedim_face(field, dim_idx, bnd, new_face)


def observables_face_interior_slab(
    observables: Mapping[str, Any],
    dim: int,
    bnd: int,
    n_spatial_dims: int,
) -> dict[str, Any]:
    """
    Build the face and first-interior observables as a two-plane slab for a closure.

    The slab lays the normal axis out as ``[face, interior]`` when ``bnd == 0`` and as
    ``[interior, face]`` when ``bnd == 1``. :func:`face_index` and
    :func:`interior_index` on size 2 still work then.

    Args:
        observables: The observables by name. A tensor with at least ``2 + n_spatial_dims``
            dimensions becomes a slab. Any other value passes through.
        dim: Index of the normal axis, counted from the first spatial axis.
        bnd: Side of the face. 0 is low and 1 is high.
        n_spatial_dims: Number of spatial axes.

    Returns:
        The observables by name, with the slabs in place of the tensors.
    """
    dim_idx = dim - n_spatial_dims
    out: dict[str, Any] = {}
    for key, val in observables.items():
        if isinstance(val, torch.Tensor) and val.ndim >= 2 + n_spatial_dims:
            moved = torch.movedim(val, dim_idx, 0)
            face_idx = face_index(bnd, moved.shape[0])
            int_idx = interior_index(bnd, moved.shape[0])
            if bnd == 0:
                slab = torch.stack([moved[face_idx], moved[int_idx]], dim=0)
            else:
                slab = torch.stack([moved[int_idx], moved[face_idx]], dim=0)
            out[key] = torch.movedim(slab, 0, dim_idx)
        else:
            out[key] = val
    return out


def plane_positions(bnd: int, size: int, *, slab: bool) -> tuple[int, ...]:
    """
    Return the positions along the normal axis of the face, or of its slab.

    The slab is ``[face, interior]``, and ``[interior, face]`` at the upper face, as
    :func:`observables_face_interior_slab` lays it out.

    Args:
        bnd: Side of the face. 0 is low and 1 is high.
        size: Number of cells along the normal axis.
        slab: Whether to return the positions of the slab and not of the face alone.

    Returns:
        One position for the face, or two for the slab.
    """
    face = face_index(bnd, size)
    if not slab:
        return (face,)
    interior = interior_index(bnd, size)
    return (face, interior) if bnd == 0 else (interior, face)


@cache
def plane_cells(
    spatial_shape: tuple[int, ...],
    axis: int,
    bnd: int,
    slab: bool,
    device: torch.device,
) -> CellSet:
    """
    Return the cells of one face, or of its slab, on a grid. The function caches them.

    Args:
        spatial_shape: Number of cells along each spatial axis.
        axis: The normal axis.
        bnd: Side of the face. 0 is low and 1 is high.
        slab: Whether to take the slab and not the face alone.
        device: Device of the index tensor.

    Returns:
        The cells, found once for each distinct argument tuple.
    """
    return CellSet.from_planes(
        spatial_shape,
        axis,
        plane_positions(bnd, spatial_shape[axis], slab=slab),
        device=device,
    )


@cache
def plane_union(
    spatial_shape: tuple[int, ...],
    faces: tuple[tuple[int, int], ...],
    slab: bool,
    device: torch.device,
) -> CellSet:
    """
    Return the cells of several faces taken together, face after face.

    Args:
        spatial_shape: Number of cells along each spatial axis.
        faces: The faces as ``(axis, bnd)`` pairs.
        slab: Whether to take the slab of each face and not the face alone.
        device: Device of the index tensor.

    Returns:
        The cells of every face, in the order of ``faces``.
    """
    parts = [plane_cells(spatial_shape, axis, bnd, slab, device) for axis, bnd in faces]
    return CellSet(torch.cat([part.index for part in parts]), spatial_shape)


def extrapolate_unknown_channels(
    dist: torch.Tensor,
    eq_slab: torch.Tensor,
    *,
    dim_idx: int,
    bnd: int,
    unknown: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Rebuild the unknown channels of a face plane by non-equilibrium extrapolation.

    The rebuild is the non-equilibrium extrapolation [@Guo2002c]. An
    unknown channel becomes the equilibrium of the face plus the departure of the
    interior plane from its own equilibrium.

    Args:
        dist: Populations, shape ``(B, Q, *grid)``.
        eq_slab: The equilibrium of the face and of the interior plane next to it. It is
            laid out as :func:`solve_planes` does: ``[face, interior]`` at the low face
            and ``[interior, face]`` at the high face.
        dim_idx: Index of the normal axis. A negative index counts from the last axis.
        bnd: Side of the face. 0 is low and 1 is high.
        unknown: The channels of the face plane to rebuild.

    Returns:
        The face plane with the unknown channels rebuilt, and the equilibrium plane of
        the face.
    """
    moved = torch.movedim(dist, dim_idx, 0)
    face = moved[face_index(bnd, moved.shape[0])]
    interior = moved[interior_index(bnd, moved.shape[0])]
    moved_eq = torch.movedim(eq_slab, dim_idx, 0)
    slot = 0 if bnd == 0 else 1
    eq_face, eq_interior = moved_eq[slot], moved_eq[1 - slot]
    new = face.clone()
    new[:, unknown] = eq_face[:, unknown] + (interior - eq_interior)[:, unknown]
    return new, eq_face


def solve_planes(
    solver: LBMSolver,
    label: str,
    observables: Mapping[str, Any],
    faces: Sequence[DomainFaceRef],
    *,
    spatial_shape: tuple[int, ...],
    slab: bool = False,
    windowed: bool,
    like: Fields | None,
    region: str | None,
    seed: str | None = None,
    given: Collection[str] = (),
    key: Hashable | None = None,
    context: str,
) -> list[torch.Tensor]:
    """
    Solve the equilibrium of one population on each face, or on each slab of a face.

    The solve runs on the cells of the faces and not on the grid. A closure that reads
    neighbours sees either the plane alone or the grid. A cell-local closure gives the
    same result either way. The arguments ``region``, ``seed`` and ``like`` are those of
    :meth:`~neurde.equilibrium_closures.base_equilibrium.BaseEquilibrium.at_cells`.

    Args:
        solver: The LBM solver.
        label: Name of the population.
        observables: The observables that the closure reads, by name.
        faces: The faces to solve on.
        spatial_shape: Number of cells along each spatial axis.
        slab: Whether to solve the slab of each face, two planes, and not the face
            alone.
        windowed: If true, a closure that reads neighbours sees the plane alone, as a
            face-local closure does. If false, it sees the grid, and the function solves
            the faces taken together once.
        like: The carrier that the observables were read from. ``None`` when they are
            numbers that the step just made, in the solver's frame.
        region: Warm-start region of the closure. ``None`` is a cold start that the
            closure does not keep.
        seed: Region whose warm start a ``region`` that holds nothing starts from.
        given: Names of the observables that the caller holds at the values ``key``
            describes.
        key: Description of the held values. The same key gets the earlier result while
            the physics parameters stay as they were.
        context: Name of the caller, passed on to the closure.

    Returns:
        The equilibrium on each face, shape ``(B, C, *plane)`` with ``1`` along the
        normal axis, or ``2`` for a slab.
    """
    device = solver.context.numeric.device
    axes = tuple(
        (face.dim_idx % len(spatial_shape), face.face.boundary_index) for face in faces
    )
    singles = [
        plane_cells(spatial_shape, axis, bnd, slab, device) for axis, bnd in axes
    ]
    if windowed or len(singles) == 1:
        solved = [
            solver.equilibrium_at_cells(
                label,
                observables,
                cells,
                like=like,
                region=region,
                seed=seed,
                windowed=windowed,
                given=given,
                key=key,
                context=context,
            )
            for cells in singles
        ]
    else:
        union = plane_union(spatial_shape, axes, slab, device)
        eq = solver.equilibrium_at_cells(
            label,
            observables,
            union,
            like=like,
            region=region,
            seed=seed,
            context=context,
        )
        solved = list(eq.split([cells.index.numel() for cells in singles], dim=-1))
    return [cells.compact(eq) for cells, eq in zip(singles, solved)]
