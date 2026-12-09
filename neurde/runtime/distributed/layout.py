# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The rank-local record of a domain decomposition, with its neighbours and halo widths.

Hydra compose uses
:class:`~neurde.config.components.domain_decomposition.DomainDecompositionConfig`. The
function ``build_domain_decomposition`` expands it into the object of this file for
solvers, streaming, IO and halo exchange.

Modules across solvers, IO, context and runtime import the record. The file imports no
process, config or ``torch.distributed`` code, so every layer can use it.
:class:`~neurde.runtime.distributed.geometry.SpatialGeometry` is the consumer projection
(grids and physical lengths). It comes from the discretization and a subset of this
record. Mesh ownership queries use :meth:`DomainDecomposition.owns_global_boundary`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from neurde.utils.layout import SPATIAL_AXIS_NAMES, component_axis_index

type LayoutKey = (
    tuple[str] | tuple[str, tuple[int, ...], tuple[int, ...], tuple[int, ...]]
)
"""``("off",)``, or ``("on", global_start, global_grid, local_grid)``."""


@dataclass(frozen=True, slots=True)
class AxisNeighbors:
    """
    The neighbour ranks along one mesh axis.

    Args:
        minus: The rank at the lower coordinate. ``None`` means a physical boundary.
        plus: The rank at the higher coordinate. ``None`` means a physical boundary.
    """

    minus: int | None
    plus: int | None


@dataclass(frozen=True, slots=True)
class DomainDecomposition:
    """
    The rank-local partition of a grid over the ranks of a run.

    A run without decomposition uses :meth:`disabled`, or the stub that
    ``build_domain_decomposition`` returns, with ``enabled=False`` and
    ``local_grid == global_grid``.

    Args:
        enabled: Whether the grid is decomposed.
        rank: The rank of this process.
        world_size: The number of ranks.
        periodic: Whether the faces wrap, so that the end ranks of an axis are
            neighbours.
        mesh_shape: The number of ranks along each axis.
        mesh_coords: The coordinate of this rank along each axis of the rank mesh.
        sharded_axes: The axes along which more than one rank holds cells.
        halo_widths: The halo width along each axis, in cells. An unsharded axis has 0.
        global_grid: The number of cells along each axis of the whole domain.
        local_grid: The number of cells along each axis on this rank, without halos.
        global_start: The global index of the first cell on this rank along each axis.
        global_end: The global index one past the last cell on this rank along each
            axis.
        spatial_slice: The slice that selects the cells of this rank in a global array.
        axis_neighbors: The neighbour ranks along each axis.
    """

    enabled: bool
    rank: int
    world_size: int
    periodic: bool
    mesh_shape: tuple[int, ...]
    mesh_coords: tuple[int, ...]
    sharded_axes: tuple[int, ...]
    halo_widths: tuple[int, ...]
    global_grid: tuple[int, ...]
    local_grid: tuple[int, ...]
    global_start: tuple[int, ...]
    global_end: tuple[int, ...]
    spatial_slice: tuple[slice, ...]
    axis_neighbors: tuple[AxisNeighbors, ...]

    @property
    def layout_key(self) -> LayoutKey:
        """
        The cache key of whatever depends on the layout.

        An absorbing layer's sigma and a mesh region's mask depend on it.
        """
        if not self.enabled:
            return ("off",)
        return ("on", self.global_start, self.global_grid, self.local_grid)

    def require_halo(self, min_halo: int, *, subject: str, reason: str) -> None:
        """
        Refuse a halo narrower than a minimum on a sharded axis.

        Args:
            min_halo: The smallest halo width that is allowed, in cells. It must be at
                least 1.
            subject: The name of what needs the halo. The error message uses it.
            reason: The reason for the need. The error message ends with it.

        Raises:
            ValueError: If ``min_halo`` is below 1, or a sharded axis has a halo width
                below ``min_halo``.
        """
        if min_halo < 1:
            raise ValueError(f"min_halo must be >= 1, got {min_halo}")
        for axis in self.sharded_axes:
            halo = self.halo_widths[axis] if axis < len(self.halo_widths) else 0
            if halo < min_halo:
                raise ValueError(
                    f"{subject} under domain decomposition requires halo_width >= "
                    f"{min_halo} on every sharded axis (axis {axis} has "
                    f"halo_width={halo}). {reason}"
                )

    @classmethod
    def disabled(
        cls,
        *,
        global_grid: Sequence[int] = (),
        rank: int = 0,
        world_size: int = 1,
        periodic: bool = False,
    ) -> DomainDecomposition:
        """
        Build an undecomposed layout.

        Args:
            global_grid: The number of cells along each axis. The empty default serves
                before the grid is known.
            rank: The rank of this process.
            world_size: The number of ranks.
            periodic: Whether the faces wrap.

        Returns:
            A layout with ``enabled=False``, where ``local_grid`` equals
            ``global_grid``.
        """
        grid = tuple(global_grid)
        n = len(grid)
        return cls(
            enabled=False,
            rank=rank,
            world_size=world_size,
            periodic=periodic,
            mesh_shape=(1,) * n,
            mesh_coords=(0,) * n,
            sharded_axes=(),
            halo_widths=(0,) * n,
            global_grid=grid,
            local_grid=grid,
            global_start=(0,) * n,
            global_end=grid,
            spatial_slice=tuple(slice(0, g) for g in grid),
            axis_neighbors=tuple(AxisNeighbors(None, None) for _ in range(n)),
        )

    def for_grid(self, grid: Sequence[int]) -> DomainDecomposition:
        """
        Return this layout as it applies to a grid.

        A single-rank layout is the grid seen whole, so the function rebuilds it for the
        grid. A decomposed layout was partitioned across ranks for one grid. Another
        grid needs a new partition.

        Args:
            grid: The number of cells along each axis.

        Returns:
            A new disabled layout for ``grid``, or this layout when it is decomposed for
            ``grid``.

        Raises:
            NotImplementedError: If the layout is decomposed and ``grid`` differs from
                its global grid.
        """
        shape = tuple(grid)
        if not self.enabled:
            return DomainDecomposition.disabled(
                global_grid=shape,
                rank=self.rank,
                world_size=self.world_size,
                periodic=self.periodic,
            )
        if shape != tuple(self.global_grid):
            raise NotImplementedError(
                f"the decomposition was partitioned for the grid "
                f"{tuple(self.global_grid)}, not {shape}; a decomposed run cannot "
                "change its grid"
            )
        return self

    def to_local_pose(self, comps: Mapping[str, float]) -> Mapping[str, float]:
        """
        Map the global pose centre components to rank-local coordinates.

        The caller leaves wall-velocity components unchanged, because they are rates. A
        key that names no spatial axis passes through.

        Args:
            comps: The pose centre components by axis name, in global coordinates. They
                have the units of ``global_start``.

        Returns:
            The components with ``global_start`` subtracted along each spatial axis. The
            input itself when the decomposition is disabled.
        """
        if not self.enabled:
            return comps
        out: dict[str, float] = {}
        for key, val in comps.items():
            if key not in SPATIAL_AXIS_NAMES:
                out[key] = val
                continue
            axis = component_axis_index(key)
            out[key] = (
                val - self.global_start[axis] if axis < len(self.global_start) else val
            )
        return out

    def to_checkpoint_dict(self) -> dict[str, Any]:
        """
        Return the plain metadata that a simulation-checkpoint resume compares.

        Returns:
            A dict with ``enabled``, ``rank``, ``world_size`` and the lists
            ``mesh_shape``, ``mesh_coords``, ``sharded_axes``, ``halo_widths``,
            ``global_grid``, ``local_grid``, ``global_start`` and ``global_end``.
        """
        return {
            "enabled": self.enabled,
            "rank": self.rank,
            "world_size": self.world_size,
            "mesh_shape": list(self.mesh_shape),
            "mesh_coords": list(self.mesh_coords),
            "sharded_axes": list(self.sharded_axes),
            "halo_widths": list(self.halo_widths),
            "global_grid": list(self.global_grid),
            "local_grid": list(self.local_grid),
            "global_start": list(self.global_start),
            "global_end": list(self.global_end),
        }

    def owns_global_boundary(
        self, dim: int, bnd: int, *, n_spatial_dims: int | None = None
    ) -> bool:
        """
        Tell whether this rank owns a physical domain face.

        Args:
            dim: The axis of the face. A negative value counts from the last axis.
            bnd: The side of the face. ``0`` is the low side and ``1`` the high side.
            n_spatial_dims: The number of spatial axes, used for a negative ``dim``.
                ``None`` takes the length of ``mesh_shape``.

        Returns:
            True when the decomposition is disabled, the axis is outside the mesh or
            unsharded, or this rank is the first (low side) or last (high side) rank
            along the axis.
        """
        if not self.enabled:
            return True
        n_dim = n_spatial_dims if n_spatial_dims is not None else len(self.mesh_shape)
        axis = dim
        if axis < 0:
            axis += n_dim
        if axis < 0 or axis >= len(self.mesh_shape):
            return True
        if self.mesh_shape[axis] <= 1:
            return True
        if axis >= len(self.mesh_coords):
            return True
        coord = self.mesh_coords[axis]
        return coord == 0 if bnd == 0 else coord == self.mesh_shape[axis] - 1

    def topology_line(self) -> str:
        """
        Describe the slice of this rank in one line.

        Returns:
            ``DD disabled`` for a layout that is off. Otherwise the rank, the mesh, the
            coordinates, the local grid, the global start and end, and the halo widths.
        """
        if not self.enabled:
            return "DD disabled"
        return (
            f"rank={self.rank}/{self.world_size} mesh={list(self.mesh_shape)} "
            f"coords={list(self.mesh_coords)} local={list(self.local_grid)} "
            f"start={list(self.global_start)} end={list(self.global_end)} "
            f"halo={list(self.halo_widths)}"
        )

    def to_attr_dict(self) -> dict[str, Any]:
        """
        Return the subset that a rollout records as ``domain_decomposition``.

        Returns:
            A dict of lists with ``halo_widths``, ``global_grid``, ``local_grid``,
            ``global_start``, ``global_end``, ``mesh_shape``, ``mesh_coords`` and
            ``sharded_axes``.
        """
        return {
            "halo_widths": list(self.halo_widths),
            "global_grid": list(self.global_grid),
            "local_grid": list(self.local_grid),
            "global_start": list(self.global_start),
            "global_end": list(self.global_end),
            "mesh_shape": list(self.mesh_shape),
            "mesh_coords": list(self.mesh_coords),
            "sharded_axes": list(self.sharded_axes),
        }


__all__ = ["AxisNeighbors", "DomainDecomposition"]
