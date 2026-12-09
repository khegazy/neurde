# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Dimension-generic finite-volume face stencil helpers for the finite-volume solver.

The module holds the typed face-strip carriers (:class:`~neurde.fields.Fields` nodes through
:func:`face_node_fields`, :class:`FaceNeighbour`, :class:`FacePassStencil`). It also holds the
pad, split, assembly and face-canonical layout helpers.

The module owns **index geometry** only. It is separate from ``face_pass/stencil.py``, which
fills the stencil from the cell fields and the boundary, and which imports it. The ghost
macroscopic assignment is in :mod:`neurde.solver.finite_volume.boundaries.ghost_states`. The
equilibrium populations are
:meth:`~neurde.solver.finite_volume.populations.kinetics.Kinetics.equilibrium_populations`. The predictor
seeds are in :mod:`neurde.solver.finite_volume.transport.dugks.face_pass.predictor`.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from neurde.config.common.boundary_conditions import GhostSpec, PeriodicFace
from neurde.fields import Fields
from neurde.kinetic.moments import zeroth_moment
from neurde.utils.layout import validate_velocity_field_axes

if TYPE_CHECKING:
    from neurde.solver.finite_volume.boundaries.walls import WallFaces

Tensor = torch.Tensor


# ---------------------------------------------------------------------------
# Face-strip carriers (Fields nodes)
# ---------------------------------------------------------------------------


def face_node_fields(
    *,
    observables: Mapping[str, Tensor],
    dists: Mapping[str, Tensor],
) -> Fields:
    """
    Build the face-strip :class:`~neurde.fields.Fields` at one stencil location.

    The carrier is ephemeral (:meth:`~neurde.fields.Fields.ephemeral`). It has the same
    live-layout conventions as the cell carriers.

    Args:
        observables: Observables of the frame: the mass, ``velocity`` and ``temperature``.
        dists: Populations by label.

    Returns:
        The face-strip carrier.
    """
    validate_velocity_field_axes(observables["velocity"])
    return Fields.ephemeral(dists=dists, observables=dict(observables))


@dataclass(frozen=True)
class FaceNeighbour:
    """
    One cell-centre neighbour of the interface, left or right of the face.

    The tangential neighbours of a reconstruction of radius ``r`` are given for each tangent
    axis. There are ``Nt = 0`` axes in 1D (empty tuples), ``Nt = 1`` in 2D and ``Nt = 2`` in
    3D. Each axis has the ``r`` states before the cell and the ``r`` after it, nearest first.
    The face pass stacks the transformed populations over the tangent axes to
    ``(..., Q, Nt)`` for
    :func:`~neurde.solver.finite_volume.transport.dugks.face_pass.muscl.tangent_muscl_correction`.

    Args:
        cell: State of the cell.
        tangent_minus: Tangent states before the cell, per tangent axis, nearest first.
        tangent_plus: Tangent states after the cell, per tangent axis, nearest first.
    """

    cell: Fields
    tangent_minus: tuple[tuple[Fields, ...], ...] = ()
    tangent_plus: tuple[tuple[Fields, ...], ...] = ()

    def nodes(self) -> tuple[Fields, ...]:
        """
        Return the cell, then its tangent states, in a fixed order.

        The order lists the lower tangent states, then the upper ones, axis by axis, nearest
        first.

        Returns:
            The states of the neighbour.
        """
        return (
            self.cell,
            *(node for axis in self.tangent_minus for node in axis),
            *(node for axis in self.tangent_plus for node in axis),
        )


@dataclass(frozen=True)
class DonorFlags:
    """
    Which cells hold a discontinuity along the face normal and along each tangent axis.

    The flags are booleans of shape ``(B, 1, *tangents, faces)`` for the two donor cells of
    the face
    (:class:`~neurde.solver.finite_volume.reconstruction.schemes.ThincReconstruction`).

    Args:
        left_normal: Flag of the left donor along the normal.
        right_normal: Flag of the right donor along the normal.
        left_tangent: Flags of the left donor along each tangent axis.
        right_tangent: Flags of the right donor along each tangent axis.
    """

    left_normal: Tensor
    right_normal: Tensor
    left_tangent: tuple[Tensor, ...] = ()
    right_tangent: tuple[Tensor, ...] = ()

    @classmethod
    def of_slots(
        cls, normal: Mapping[str, NormalStencilSlots], n_tangent: int
    ) -> DonorFlags:
        """
        Read the flags that the *normal* windows carry.

        The flags are the fields ``flag_normal`` and ``flag_tangent<k>`` with
        ``k < n_tangent``.

        Args:
            normal: Normal-stencil windows by field name.
            n_tangent: Number of tangent axes.

        Returns:
            The flags of the two donors.
        """

        def held(name: str, side: str) -> Tensor:
            return getattr(normal[name], side) > 0.5

        return cls(
            held("flag_normal", "left"),
            held("flag_normal", "right"),
            tuple(held(f"flag_tangent{k}", "left") for k in range(n_tangent)),
            tuple(held(f"flag_tangent{k}", "right") for k in range(n_tangent)),
        )


@dataclass(frozen=True)
class FacePassStencil:
    """
    Cell and halo states for one face-normal strip, in the canonical layout.

    The halos are the cells past the two cells of the face. ``halos_left`` are the ones
    before the left cell and ``halos_right`` the ones after the right cell, nearest first. A
    reconstruction of radius ``r`` has ``r`` of each.

    Args:
        left: Neighbour on the left of the face.
        right: Neighbour on the right of the face.
        halos_left: Halo states before the left cell, nearest first.
        halos_right: Halo states after the right cell, nearest first.
        walls: Faces with an isothermal wall on one side. The pass removes their mass flux.
            ``None`` means none.
        flags: Donors that hold a discontinuity. Only a reconstruction that steps in
            discontinuities reads them. ``None`` means none.
    """

    left: FaceNeighbour
    right: FaceNeighbour
    halos_left: tuple[Fields, ...] = ()
    halos_right: tuple[Fields, ...] = ()
    walls: WallFaces | None = None
    flags: DonorFlags | None = None

    def nodes(self) -> tuple[Fields, ...]:
        """
        Return every state of the stencil, in a fixed order.

        Returns:
            The states of the left neighbour, of the right neighbour, then the left halos and
            the right halos.
        """
        return (
            *self.left.nodes(),
            *self.right.nodes(),
            *self.halos_left,
            *self.halos_right,
        )

    def has_normal_muscl(self) -> bool:
        """
        Test whether the stencil has halos on both sides along the normal.

        Returns:
            True if both halo tuples are non-empty.
        """
        return bool(self.halos_left) and bool(self.halos_right)

    @property
    def n_tangent(self) -> int:
        """The number of tangent axes of the stencil."""
        return len(self.left.tangent_minus)

    def has_tangent_muscl(self) -> bool:
        """
        Test whether both neighbours have tangent states on both sides of each axis.

        Returns:
            True if the stencil has at least one tangent axis and all four tangent tuples
            have that length.
        """
        n = self.n_tangent
        if n == 0:
            return False
        return (
            len(self.left.tangent_plus) == n
            and len(self.right.tangent_minus) == n
            and len(self.right.tangent_plus) == n
        )

    def require_normal_halos(self) -> tuple[tuple[Fields, ...], tuple[Fields, ...]]:
        """
        Return the normal halos of both sides.

        Returns:
            The left halos and the right halos.

        Raises:
            RuntimeError: If a side has no halos.
        """
        if not self.has_normal_muscl():
            raise RuntimeError("normal MUSCL halos missing on FacePassStencil")
        return self.halos_left, self.halos_right

    def require_tangent_nodes(
        self,
    ) -> tuple[
        tuple[tuple[Fields, ...], ...],
        tuple[tuple[Fields, ...], ...],
        tuple[tuple[Fields, ...], ...],
        tuple[tuple[Fields, ...], ...],
    ]:
        """
        Return the tangent states of both neighbours.

        Returns:
            The left minus, left plus, right minus and right plus tangent states, each per
            tangent axis.

        Raises:
            RuntimeError: If a tangent state is missing or the counts differ.
        """
        if not self.has_tangent_muscl():
            raise RuntimeError("tangent MUSCL nodes missing or Nt-mismatched")
        return (
            self.left.tangent_minus,
            self.left.tangent_plus,
            self.right.tangent_minus,
            self.right.tangent_plus,
        )


# ---------------------------------------------------------------------------
# Pad / split / assembly
# ---------------------------------------------------------------------------

# Per-field tangential MUSCL halos for one tangent axis: ``(left_minus, left_plus,
# right_minus, right_plus)``, each the ``reach`` windows at distance ``1 .. reach`` from the
# cell, nearest first.
TangentStencilOneAxis = tuple[
    tuple[Tensor, ...], tuple[Tensor, ...], tuple[Tensor, ...], tuple[Tensor, ...]
]
AxisSelection = slice | Tensor


def _canonical_axis(axis: int, ndim: int) -> int:
    if not -ndim <= axis < ndim:
        raise IndexError(f"axis {axis} is out of bounds for tensor rank {ndim}.")
    return axis % ndim


def _axis_select(
    values: Tensor,
    *,
    axis: int,
    selection: AxisSelection,
) -> Tensor:
    tensor_axis = _canonical_axis(axis, values.ndim)
    if isinstance(selection, Tensor):
        return values.index_select(tensor_axis, selection)

    slices = [slice(None)] * values.ndim
    slices[tensor_axis] = selection
    return values[tuple(slices)]


def _validate_axis_slab(values: Tensor, *, axis: int, width: int) -> None:
    tensor_axis = _canonical_axis(axis, values.ndim)
    if values.shape[tensor_axis] not in (1, width):
        raise ValueError(
            f"face-stencil boundary slabs must have length one or {width} along "
            f"axis {tensor_axis}."
        )


def _axis_cat(parts: tuple[Tensor, ...], *, axis: int) -> Tensor:
    return torch.cat(parts, dim=_canonical_axis(axis, parts[0].ndim))


def _extension_indices(
    size: int,
    *,
    width: int,
    periodic: bool,
    device: torch.device,
) -> Tensor:
    if size == 0:
        raise ValueError("cannot extend an empty tensor axis without boundary slabs.")

    interior_offsets = torch.arange(size + 2 * width, device=device) - width
    if periodic:
        return interior_offsets.remainder(size)
    return torch.clamp(interior_offsets, min=0, max=size - 1)


def _validate_face_offset(width: int, offset: int) -> None:
    neighbor_count = 2 * width
    if not 0 <= offset < neighbor_count:
        raise ValueError(
            f"face-stencil offset must be in [0, {neighbor_count}), got {offset}."
        )


def _axis_face_windows(
    values: Tensor,
    *,
    axis: int,
    width: int,
    offsets: tuple[int, ...] | None = None,
) -> tuple[Tensor, ...]:
    tensor_axis = _canonical_axis(axis, values.ndim)
    face_offsets = offsets if offsets is not None else tuple(range(2 * width))
    view_length = values.shape[tensor_axis] - 2 * width + 1
    if view_length < 0:
        raise ValueError("padded face-stencil axis is too short for split width.")

    views = []
    for offset in face_offsets:
        _validate_face_offset(width, offset)
        views.append(values.narrow(tensor_axis, offset, view_length))
    return tuple(views)


def _axis_face_windows_width2(values: Tensor, *, axis: int) -> tuple[Tensor, ...]:
    tensor_axis = _canonical_axis(axis, values.ndim)
    view_length = values.shape[tensor_axis] - 3
    if view_length < 0:
        raise ValueError("padded face-stencil axis is too short for split width.")
    return (
        values.narrow(tensor_axis, 0, view_length),
        values.narrow(tensor_axis, 1, view_length),
        values.narrow(tensor_axis, 2, view_length),
        values.narrow(tensor_axis, 3, view_length),
    )


def _axis_pair_windows(
    values: Tensor,
    *,
    normal_axis: int,
    tangent_axis: int,
    width: int,
    face_offsets: tuple[int, ...],
    tangent_offsets: tuple[int, ...],
) -> tuple[Tensor, ...]:
    normal = _canonical_axis(normal_axis, values.ndim)
    tangent = _canonical_axis(tangent_axis, values.ndim)
    if normal == tangent:
        raise ValueError("face-stencil slice axes must be unique.")

    normal_length = values.shape[normal] - 2 * width + 1
    tangent_length = values.shape[tangent] - 2 * width
    if normal_length < 0 or tangent_length < 0:
        raise ValueError("padded face-stencil axis is too short for split width.")

    views = []
    for face_offset in face_offsets:
        _validate_face_offset(width, face_offset)
        normal_view = values.narrow(normal, face_offset, normal_length)
        for tangent_offset in tangent_offsets:
            if abs(tangent_offset) > width:
                raise ValueError(
                    f"interior neighbor offset must be between {-width} and {width}, "
                    f"got {tangent_offset}."
                )
            tangent_start = width + tangent_offset
            views.append(normal_view.narrow(tangent, tangent_start, tangent_length))
    return tuple(views)


def _axis_pair_windows_width2(
    values: Tensor,
    *,
    normal_axis: int,
    tangent_axis: int,
) -> tuple[Tensor, ...]:
    normal = _canonical_axis(normal_axis, values.ndim)
    tangent = _canonical_axis(tangent_axis, values.ndim)
    if normal == tangent:
        raise ValueError("face-stencil slice axes must be unique.")

    normal_length = values.shape[normal] - 3
    tangent_length = values.shape[tangent] - 4
    if normal_length < 0 or tangent_length < 0:
        raise ValueError("padded face-stencil axis is too short for split width.")

    left = values.narrow(normal, 1, normal_length)
    right = values.narrow(normal, 2, normal_length)
    return (
        left.narrow(tangent, 1, tangent_length),
        left.narrow(tangent, 3, tangent_length),
        right.narrow(tangent, 1, tangent_length),
        right.narrow(tangent, 3, tangent_length),
    )


def extend_face_stencil(
    values: Tensor,
    *,
    axis: int,
    lower: Tensor | None = None,
    upper: Tensor | None = None,
    lower_periodic: bool = False,
    upper_periodic: bool = False,
    axis_name: str | None = None,
    lower_name: str = "lower",
    upper_name: str = "upper",
    width: int = 2,
) -> Tensor:
    """
    Pad ``values`` along ``axis`` for finite-volume face stencils.

    * ``lower`` and ``upper`` tensors give ``[lower, lower, values, upper, upper]``. A slab
      of one cell is repeated *width* times. A slab of *width* cells is used as it is,
      outermost first on the lower side and nearest first on the upper side.
    * ``lower_periodic`` and ``upper_periodic`` wrap the axis. Both must be periodic.
    * Otherwise the first and the last interior slabs repeat (transverse MUSCL pass).

    Args:
        values: Tensor to pad.
        axis: Axis to pad.
        lower: Boundary slab below the interior, with length one or *width* on ``axis``.
        upper: Boundary slab above the interior, with length one or *width* on ``axis``.
        lower_periodic: If true, the lower side is periodic.
        upper_periodic: If true, the upper side is periodic.
        axis_name: Name of the axis for the error message. ``None`` names it by its number.
        lower_name: Name of the lower side for the error message.
        upper_name: Name of the upper side for the error message.
        width: Number of cells to pad on each side.

    Returns:
        The padded tensor.

    Raises:
        ValueError: If ``width`` is negative, if only one of ``lower`` and ``upper`` is
            given, if boundary tensors and a periodic wrap are both given, if only one side is
            periodic, if a slab has a wrong length, or if the axis is empty.
    """
    if width < 0:
        raise ValueError(f"width must be non-negative, got {width}.")
    if width == 0:
        return values

    tensor_axis = _canonical_axis(axis, values.ndim)
    has_boundary_slabs = lower is not None or upper is not None

    if has_boundary_slabs:
        if lower is None or upper is None:
            raise ValueError(
                "face-stencil boundary extension requires lower and upper."
            )
        if lower_periodic or upper_periodic:
            raise ValueError(
                "face-stencil extension accepts either boundary tensors or a "
                "periodic wrap, not both."
            )
        _validate_axis_slab(lower, axis=tensor_axis, width=width)
        _validate_axis_slab(upper, axis=tensor_axis, width=width)
        return _axis_cat(
            (lower,) * (width if lower.shape[tensor_axis] == 1 else 1)
            + (values,)
            + (upper,) * (width if upper.shape[tensor_axis] == 1 else 1),
            axis=tensor_axis,
        )
    else:
        size = values.shape[tensor_axis]
        if size == 0:
            raise ValueError(
                "cannot extend an empty tensor axis without boundary slabs."
            )
        if lower_periodic or upper_periodic:
            if not (lower_periodic and upper_periodic):
                name = axis_name if axis_name is not None else f"axis {tensor_axis}"
                raise ValueError(
                    f"Periodic {name} boundaries require both {lower_name} "
                    f"and {upper_name} to be periodic."
                )
            if width <= size:
                return _axis_cat(
                    (
                        _axis_select(
                            values,
                            axis=tensor_axis,
                            selection=slice(size - width, None),
                        ),
                        values,
                        _axis_select(
                            values, axis=tensor_axis, selection=slice(0, width)
                        ),
                    ),
                    axis=tensor_axis,
                )
        else:
            return _axis_cat(
                (_axis_select(values, axis=tensor_axis, selection=slice(0, 1)),) * width
                + (values,)
                + (_axis_select(values, axis=tensor_axis, selection=slice(-1, None)),)
                * width,
                axis=tensor_axis,
            )
        indices = _extension_indices(
            values.shape[tensor_axis],
            width=width,
            periodic=True,
            device=values.device,
        )
        return _axis_select(values, axis=tensor_axis, selection=indices)


def split_face_stencil(
    values: tuple[Tensor, ...],
    *,
    axis: int = 0,
    tangent_axis: int | None = None,
    face_offsets: tuple[int, ...] | None = None,
    tangent_offsets: tuple[int, ...] = (-1, 1),
    width: int = 2,
) -> tuple[tuple[Tensor, ...], ...]:
    """
    Split padded tensors into face-aligned views along the normal and a tangent.

    Args:
        values: Padded tensors.
        axis: Normal axis.
        tangent_axis: Tangent axis. ``None`` splits along the normal only.
        face_offsets: Offsets of the normal windows. They require ``tangent_axis``. The
            default is ``(width - 1, width)``.
        tangent_offsets: Offsets of the tangent windows from the cell.
        width: Padding width of the tensors.

    Returns:
        One tuple of views per tensor in *values*.

    Raises:
        ValueError: If ``width`` is not positive, if ``face_offsets`` lacks
            ``tangent_axis``, if an offset is out of range, if the axes are equal or if a
            padded axis is too short.
    """
    if width <= 0:
        raise ValueError(f"split width must be positive, got {width}.")

    if tangent_axis is None:
        if face_offsets is not None:
            raise ValueError("face_offsets require tangent_axis.")
        if not values:
            return ()

        if width == 2:
            return tuple(
                _axis_face_windows_width2(value, axis=axis) for value in values
            )
        return tuple(
            _axis_face_windows(value, axis=axis, width=width) for value in values
        )

    normal_offsets = face_offsets if face_offsets is not None else (width - 1, width)

    if not values:
        return ()

    if width == 2 and face_offsets is None and tangent_offsets == (-1, 1):
        return tuple(
            _axis_pair_windows_width2(
                value,
                normal_axis=axis,
                tangent_axis=tangent_axis,
            )
            for value in values
        )
    return tuple(
        _axis_pair_windows(
            value,
            normal_axis=axis,
            tangent_axis=tangent_axis,
            width=width,
            face_offsets=normal_offsets,
            tangent_offsets=tangent_offsets,
        )
        for value in values
    )


def _broadcast_ghost_on_axis(ghost: Tensor, interior: Tensor, axis: int) -> Tensor:
    """Expand a tangential face ghost for concat along ``axis``."""
    if ghost.ndim < interior.ndim:
        return ghost.unsqueeze(axis)
    return ghost


def extend_face_normal(
    interior: Tensor,
    *,
    low: Tensor,
    high: Tensor,
    normal_dim: int,
    periodic: bool = False,
    width: int = 2,
) -> Tensor:
    """
    Ghost-extend along ``normal_dim`` by *width* cells and keep all other axes.

    The default width gives the pattern ``[low, low, interior, high, high]`` on
    ``normal_dim``. The BC ghosts from ``normal_ghost_state`` already have a length-1 normal
    slab, which the function repeats. A ghost of *width* cells, the cells that a reflection
    images, is laid as it is.

    Args:
        interior: Cell values.
        low: Ghost on the low side.
        high: Ghost on the high side.
        normal_dim: Axis of the face normal.
        periodic: If true, wrap the interior and ignore *low* and *high*.
        width: Number of ghost cells on each side.

    Returns:
        The extended tensor.
    """
    if periodic:
        return extend_face_stencil(
            interior,
            axis=normal_dim,
            lower_periodic=True,
            upper_periodic=True,
            width=width,
        )
    low_b = _broadcast_ghost_on_axis(low, interior, normal_dim)
    high_b = _broadcast_ghost_on_axis(high, interior, normal_dim)
    return extend_face_stencil(
        interior,
        axis=normal_dim,
        lower=low_b,
        upper=high_b,
        width=width,
    )


def face_pair_divergence(
    flux_left: Tensor,
    flux_right: Tensor,
    *,
    normal_dim: int,
    spacing: float,
) -> Tensor:
    """
    Compute the cell-centred divergence for one left and right face-flux pair.

    For a face flux ``Φ`` with shape ``(..., n_face, ...)`` along the normal, the result is
    ``(Φ_L[1:] − Φ_R[:-1]) / spacing`` on the cell centres.

    Args:
        flux_left: Left face flux ``Φ_L``, along the normal.
        flux_right: Right face flux ``Φ_R``, along the normal.
        normal_dim: Axis of the face normal.
        spacing: Cell size along the normal.

    Returns:
        The divergence on the cell centres.
    """
    slices_l = [slice(None)] * flux_left.ndim
    slices_r = [slice(None)] * flux_right.ndim
    slices_l[normal_dim] = slice(1, None)
    slices_r[normal_dim] = slice(None, -1)
    return (flux_left[tuple(slices_l)] - flux_right[tuple(slices_r)]) / spacing


def faces_around_cells(faces: Tensor, *, normal_dim: int) -> tuple[Tensor, Tensor]:
    """
    Give each cell the value of the face before it and of the face after it.

    A cell has two faces along the normal, so ``n`` cells have ``n + 1`` faces.

    Args:
        faces: A value for each face, with ``n + 1`` entries along the normal.
        normal_dim: Axis of the face normal.

    Returns:
        The values of the faces before the cells and of the faces after them, each with
        ``n`` entries along the normal.
    """
    n = faces.shape[normal_dim] - 1
    return faces.narrow(normal_dim, 0, n), faces.narrow(normal_dim, 1, n)


def to_face_canonical(values: Tensor, normal_dim: int) -> Tensor:
    """
    Permute the tensor so that the face-normal axis is last among all axes.

    Args:
        values: Tensor in the storage layout.
        normal_dim: Storage axis of the normal before the permutation. It is
            ``face_normal_dims(dim)[axis]`` of
            :func:`~neurde.solver.finite_volume.transport.dugks.face_axis.face_normal_dims`.

    Returns:
        The tensor with the normal last.

    Raises:
        ValueError: If ``normal_dim`` is out of range.
    """
    if normal_dim < 0:
        normal_dim = values.ndim + normal_dim
    if normal_dim < 0 or normal_dim >= values.ndim:
        raise ValueError(
            f"normal_dim={normal_dim} out of range for tensor ndim={values.ndim}"
        )
    if normal_dim == values.ndim - 1:
        return values
    return values.movedim(normal_dim, -1)


def from_face_canonical(values: Tensor, normal_dim: int) -> Tensor:
    """
    Invert :func:`to_face_canonical` for the same storage ``normal_dim``.

    Args:
        values: Tensor in the face-canonical layout, with the normal last.
        normal_dim: Storage axis of the normal.

    Returns:
        The tensor in the storage layout.

    Raises:
        ValueError: If ``normal_dim`` is out of range.
    """
    ndim = values.ndim
    if normal_dim < 0:
        normal_dim = ndim + normal_dim
    last = ndim - 1
    if normal_dim < 0 or normal_dim > last:
        raise ValueError(f"normal_dim={normal_dim} out of range for ndim={ndim}")
    if normal_dim == last:
        return values
    return values.movedim(-1, normal_dim)


def face_tangent_dims(tensor: Tensor, *, n_tangent: int) -> tuple[int, ...]:
    """
    Return the tangential tensor axes after the face-canonical layout.

    With the normal on the last axis, the ``n_tangent`` preceding axes are the face-tangential
    directions. There are none in 1D, one in 2D and two in 3D.

    Args:
        tensor: Tensor in the face-canonical layout.
        n_tangent: Number of tangent axes.

    Returns:
        The tensor axes of the tangent directions, in increasing order.

    Raises:
        ValueError: If ``n_tangent`` is negative or exceeds the leading axes.
    """
    if n_tangent < 0:
        raise ValueError(f"n_tangent must be >= 0; got {n_tangent}")
    last = tensor.ndim - 1
    if n_tangent > last:
        raise ValueError(
            f"n_tangent={n_tangent} exceeds available leading axes "
            f"for tensor ndim={tensor.ndim}"
        )
    return tuple(range(last - n_tangent, last))


@dataclass(frozen=True, slots=True)
class NormalStencilSlots:
    """
    The windows of a field along the face normal.

    ``cells`` are the ``2 width`` cells ``f - width + k`` of the face ``f``. The cell on the
    left of the face is ``cells[width - 1]`` and the one on its right is ``cells[width]``. A
    reconstruction of radius ``r`` reads ``2 r + 2`` of them and is given ``width = r + 1``.

    Args:
        cells: The ``2 width`` windows, in order along the normal.
    """

    cells: tuple[Tensor, ...]

    @property
    def width(self) -> int:
        """The half count of windows."""
        return len(self.cells) // 2

    @property
    def m1(self) -> Tensor:
        """The cell before the left one."""
        return self.cells[self.width - 2]

    @property
    def left(self) -> Tensor:
        """The cell on the left of the face."""
        return self.cells[self.width - 1]

    @property
    def right(self) -> Tensor:
        """The cell on the right of the face."""
        return self.cells[self.width]

    @property
    def p2(self) -> Tensor:
        """The cell after the right one."""
        return self.cells[self.width + 1]


def extend_fields_with_normal_ghosts(
    fields: Mapping[str, Tensor],
    *,
    ghost_low: Mapping[str, Tensor] | None = None,
    ghost_high: Mapping[str, Tensor] | None = None,
    normal_dim: int,
    periodic: bool = False,
    width: int = 2,
) -> dict[str, Tensor]:
    """
    Ghost-extend ``fields`` along ``normal_dim`` by *width* cells on either side.

    When ``periodic`` is true, the function wraps each interior field and ignores the ghosts.
    Otherwise ``ghost_low`` and ``ghost_high`` must supply one tensor per key in ``fields``.

    Args:
        fields: Fields by name.
        ghost_low: Ghosts on the low side by name.
        ghost_high: Ghosts on the high side by name.
        normal_dim: Axis of the face normal.
        periodic: If true, wrap each field.
        width: Number of ghost cells on each side.

    Returns:
        The extended fields by name.

    Raises:
        ValueError: If ``periodic`` is true and a ghost bundle is given, or if it is false and
            a ghost bundle is missing.
        KeyError: If a ghost bundle lacks a key of ``fields``.
    """
    if periodic:
        if ghost_low is not None or ghost_high is not None:
            raise ValueError("periodic normal extension does not take ghost bundles")
        extended: dict[str, Tensor] = {}
        for name, field in fields.items():
            low = field.select(normal_dim, 0)
            if low.ndim < field.ndim:
                low = low.unsqueeze(normal_dim)
            high = field.select(normal_dim, -1)
            if high.ndim < field.ndim:
                high = high.unsqueeze(normal_dim)
            extended[name] = extend_face_normal(
                field,
                low=low,
                high=high,
                normal_dim=normal_dim,
                periodic=True,
                width=width,
            )
        return extended

    if ghost_low is None or ghost_high is None:
        raise ValueError(
            "non-periodic normal extension requires ghost_low and ghost_high"
        )
    missing_low = set(fields) - set(ghost_low)
    missing_high = set(fields) - set(ghost_high)
    if missing_low or missing_high:
        raise KeyError(
            f"ghost bundles missing keys: low={sorted(missing_low)}, "
            f"high={sorted(missing_high)}"
        )
    return {
        name: extend_face_normal(
            field,
            low=ghost_low[name],
            high=ghost_high[name],
            normal_dim=normal_dim,
            width=width,
        )
        for name, field in fields.items()
    }


def split_fields_normal_stencil(
    extended: Mapping[str, Tensor],
    *,
    normal_dim: int,
    field_names: Sequence[str] | None = None,
    width: int = 2,
) -> dict[str, NormalStencilSlots]:
    """
    Split normal-extended fields into the ``2 width`` windows per name.

    Args:
        extended: Fields extended by *width* along the normal.
        normal_dim: Axis of the face normal.
        field_names: Names to split. ``None`` splits every field.
        width: Padding width of the fields.

    Returns:
        The windows of each name.
    """
    names = tuple(field_names) if field_names is not None else tuple(extended)
    return {
        name: NormalStencilSlots(
            split_face_stencil((extended[name],), axis=normal_dim, width=width)[0]
        )
        for name in names
    }


def split_fields_tangent_stencil_one_axis(
    extended: Mapping[str, Tensor],
    *,
    field_names: Sequence[str],
    tangent_axis: int,
    normal_dim: int,
    bc_tangent_low: GhostSpec,
    bc_tangent_high: GhostSpec,
    ghost_low: Mapping[str, Tensor] | None = None,
    ghost_high: Mapping[str, Tensor] | None = None,
    width: int = 2,
    reach: int = 1,
) -> dict[str, TangentStencilOneAxis]:
    """
    Split the tangential MUSCL halos along **one** axis transverse to the face normal.

    The input ``extended`` is the normal-ghost-padded field, the output of
    :func:`extend_fields_with_normal_ghosts` by *width*. The function pads along
    ``tangent_axis`` by *width*. It uses edge slabs or periodic BCs, or the slabs *ghost_low*
    and *ghost_high*. Those are by field, each of one cell or *width* cells, as
    :func:`extend_face_stencil` takes them. Then it splits the paired normal-face windows. These
    are the *reach* tangential neighbours on each side of each of the two cells. *reach* is
    at most *width*.

    * **1D**: the function is not called. ``Nt = 0`` and the normal stencil is sufficient.
    * **2D**: one call per face pass (``Nt = 1``).
    * **3D**: one call per tangent axis. The caller packs the results as ``Nt`` node tuples.
      The face pass stacks them into ``(..., Q, Nt)`` for
      :func:`~neurde.solver.finite_volume.transport.dugks.face_pass.muscl.tangent_muscl_correction`.

    Args:
        extended: Normal-ghost-padded fields by name.
        field_names: Names to split.
        tangent_axis: Tensor axis of the tangent direction.
        normal_dim: Axis of the face normal.
        bc_tangent_low: Boundary condition on the low side of the tangent axis.
        bc_tangent_high: Boundary condition on the high side of the tangent axis.
        ghost_low: Slabs on the low side of the tangent axis, by field. ``None`` means none.
        ghost_high: Slabs on the high side of the tangent axis, by field. ``None`` means none.
        width: Padding width.
        reach: Number of tangential neighbours on each side, at most *width*.

    Returns:
        Per field, the tuple ``(left_tminus, left_tplus, right_tminus, right_tplus)``. Each
        element holds the *reach* windows at distance ``1 .. reach``, nearest first.
    """
    names = tuple(field_names)
    tangential_extended = {
        name: extend_face_stencil(
            extended[name],
            axis=tangent_axis,
            lower=None if ghost_low is None else ghost_low[name],
            upper=None if ghost_high is None else ghost_high[name],
            lower_periodic=isinstance(bc_tangent_low, PeriodicFace),
            upper_periodic=isinstance(bc_tangent_high, PeriodicFace),
            width=width,
        )
        for name in names
    }
    split_result = split_face_stencil(
        tuple(tangential_extended[name] for name in names),
        axis=normal_dim,
        tangent_axis=tangent_axis,
        width=width,
        tangent_offsets=(*range(-1, -reach - 1, -1), *range(1, reach + 1)),
    )
    return {
        name: (
            windows[:reach],
            windows[reach : 2 * reach],
            windows[2 * reach : 3 * reach],
            windows[3 * reach :],
        )
        for name, windows in zip(names, split_result, strict=True)
    }


def build_face_pass_stencil_from_splits(
    normal: Mapping[str, NormalStencilSlots],
    *,
    labels: Sequence[str],
    mass_observable: str,
    tangents: Sequence[Mapping[str, TangentStencilOneAxis]] | None = None,
) -> FacePassStencil:
    """
    Compose the :class:`FacePassStencil` of one face pass from its split windows.

    The inputs are the normal split and the optional per-axis tangential stencil splits.
    ``tangents`` has length ``Nt``, and is empty or ``None`` in 1D. Each entry is one
    :func:`split_fields_tangent_stencil_one_axis` result. The face pass stacks the ``Nt``
    transformed populations for
    :func:`~neurde.solver.finite_volume.transport.dugks.face_pass.muscl.tangent_muscl_correction`.

    The radius of the stencil is the width of the normal windows less one.

    Args:
        normal: Normal windows by field name. They must include ``velocity``,
            ``temperature`` and the populations *labels*. The *mass_observable* is optional. When it is
            absent, the function infers it from the first population.
        labels: Population labels.
        mass_observable: Name of the mass observable.
        tangents: Tangential splits, one per tangent axis. ``None`` means none.

    Returns:
        The stencil of the face pass.
    """
    tangent_axes = tuple(tangents) if tangents else ()
    width = normal["velocity"].width
    radius = width - 1

    def node(window: Callable[[NormalStencilSlots], Tensor]) -> Fields:
        return face_node_fields(
            observables={
                mass_observable: window(normal[mass_observable])
                if mass_observable in normal
                else zeroth_moment(window(normal[labels[0]])),
                "velocity": window(normal["velocity"]),
                "temperature": window(normal["temperature"]),
            },
            dists={label: window(normal[label]) for label in labels},
        )

    def tangent_nodes(side: int) -> tuple[tuple[Fields, ...], ...]:
        """Return the tangent states of one side by axis, from the window *side*."""
        return tuple(
            tuple(
                face_node_fields(
                    observables={
                        mass_observable: zeroth_moment(tangent[labels[0]][side][d]),
                        "velocity": tangent["velocity"][side][d],
                        "temperature": tangent["temperature"][side][d],
                    },
                    dists={label: tangent[label][side][d] for label in labels},
                )
                for d in range(len(tangent["velocity"][side]))
            )
            for tangent in tangent_axes
        )

    return FacePassStencil(
        flags=(
            DonorFlags.of_slots(normal, len(tangent_axes))
            if "flag_normal" in normal
            else None
        ),
        left=FaceNeighbour(
            cell=node(lambda slots: slots.left),
            tangent_minus=tangent_nodes(0),
            tangent_plus=tangent_nodes(1),
        ),
        right=FaceNeighbour(
            cell=node(lambda slots: slots.right),
            tangent_minus=tangent_nodes(2),
            tangent_plus=tangent_nodes(3),
        ),
        halos_left=tuple(
            node(lambda slots, k=k: slots.cells[width - 2 - k]) for k in range(radius)
        ),
        halos_right=tuple(
            node(lambda slots, k=k: slots.cells[width + 1 + k]) for k in range(radius)
        ),
    )


__all__ = [
    "face_node_fields",
    "DonorFlags",
    "FaceNeighbour",
    "FacePassStencil",
    "NormalStencilSlots",
    "TangentStencilOneAxis",
    "build_face_pass_stencil_from_splits",
    "extend_face_normal",
    "extend_face_stencil",
    "extend_fields_with_normal_ghosts",
    "face_pair_divergence",
    "faces_around_cells",
    "face_tangent_dims",
    "from_face_canonical",
    "split_face_stencil",
    "split_fields_normal_stencil",
    "split_fields_tangent_stencil_one_axis",
    "to_face_canonical",
]
