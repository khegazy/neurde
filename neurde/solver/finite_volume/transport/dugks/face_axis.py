# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
One face-normal direction: mesh spacings, storage axis and lattice channel indices.

The module derives them from :class:`~neurde.grid.SpatialGrid` and the lattice ``D``.

The file is separate because two layers read the same object. The DUGKS kernels read the
channel indices. The face-pass orchestration reads the spacings, the predictor keys and the
live storage axis.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from neurde.utils.layout import SPATIAL_AXIS_NAMES

if TYPE_CHECKING:
    from neurde.grid import SpatialGrid


def face_normal_dims(dim: int) -> tuple[int, ...]:
    """
    Return the tensor axis of the face normal for each physical flux pass.

    The axes count from the end. The spatial axes trail every tensor of the step, so what
    leads them does not matter. That is the batch, the nodes and the components of a vector
    population. Physical axis ``a`` is tensor axis ``a - dim``.

    Args:
        dim: Number of spatial axes.

    Returns:
        The negative tensor axis of the normal of each physical axis, in axis order.
    """
    return tuple(axis - dim for axis in range(dim))


@dataclass(frozen=True)
class FaceAxis:
    """
    Geometry of one interface-normal pass, for any number of spatial axes.

    The object holds the index algebra (``normal_axis``, tangents, pins, momentum channels)
    and the mesh metadata (spacing, storage axis, predictor keys). Orchestration and numerics
    share it.

    Args:
        spatial_dim: Number of spatial axes of the grid.
        velocity_dim: Number of lattice velocity components, at least ``spatial_dim``.
        normal_axis: Physical axis of the face normal, in ``[0, spatial_dim)``.
        storage_normal_dim: Tensor axis of the normal counted from the end, as
            :func:`face_normal_dims` gives it.
        spacing: Cell size along the normal, in the length units of the grid.
        tangent_spacings: Cell sizes along the other axes, in axis order. One entry per
            tangent axis.
        axis_label: Name of the normal axis, from ``SPATIAL_AXIS_NAMES``.

    Raises:
        ValueError: If ``spatial_dim`` is below 1, ``velocity_dim`` is below ``spatial_dim``,
            ``normal_axis`` is outside ``[0, spatial_dim)``, ``spacing`` or an entry of
            ``tangent_spacings`` is not positive, or ``tangent_spacings`` does not have
            ``spatial_dim - 1`` entries.
    """

    spatial_dim: int
    velocity_dim: int
    normal_axis: int
    storage_normal_dim: int
    spacing: float
    tangent_spacings: tuple[float, ...]
    axis_label: str

    def __post_init__(self) -> None:
        dim = self.spatial_dim
        d = self.velocity_dim
        axis = self.normal_axis
        if dim < 1:
            raise ValueError(f"spatial_dim must be >= 1; got {dim}")
        if d < dim:
            raise ValueError(f"velocity_dim {d} must be >= spatial_dim {dim}")
        if axis < 0 or axis >= dim:
            raise ValueError(f"normal_axis must be in [0, {dim}); got {axis}")
        if self.spacing <= 0.0:
            raise ValueError(f"spacing must be > 0; got {self.spacing!r}")
        if len(self.tangent_spacings) != dim - 1:
            raise ValueError(
                f"tangent_spacings length {len(self.tangent_spacings)} != "
                f"spatial_dim-1={dim - 1}"
            )
        if any(s <= 0.0 for s in self.tangent_spacings):
            raise ValueError(
                f"tangent_spacings must be > 0; got {self.tangent_spacings!r}"
            )

    @classmethod
    def from_grid(
        cls,
        grid: SpatialGrid,
        *,
        normal_axis: int,
        velocity_dim: int,
    ) -> FaceAxis:
        """
        Build the face axis of one normal axis of *grid*.

        The spacings are those of ``grid.spacings``, in the units of the grid.

        Args:
            grid: Grid that supplies the spatial dimension and the cell spacings.
            normal_axis: Physical axis of the face normal.
            velocity_dim: Number of lattice velocity components.

        Returns:
            The face axis.
        """
        dim = grid.D
        axis = normal_axis
        spacings = grid.spacings
        tangent_axes = tuple(i for i in range(dim) if i != axis)
        label = SPATIAL_AXIS_NAMES[axis]
        return cls(
            spatial_dim=dim,
            velocity_dim=velocity_dim,
            normal_axis=axis,
            storage_normal_dim=face_normal_dims(dim)[axis],
            spacing=spacings[axis],
            tangent_spacings=tuple(spacings[t] for t in tangent_axes),
            axis_label=label,
        )

    @property
    def tangent_axes(self) -> tuple[int, ...]:
        """The physical axes other than the normal axis."""
        return tuple(i for i in range(self.spatial_dim) if i != self.normal_axis)

    @property
    def n_tangent(self) -> int:
        """The number of tangent axes."""
        return len(self.tangent_axes)

    @property
    def pinned_components(self) -> tuple[int, ...]:
        """The lattice channels with no spatial axis, ``range(spatial_dim, D)``."""
        return tuple(range(self.spatial_dim, self.velocity_dim))
