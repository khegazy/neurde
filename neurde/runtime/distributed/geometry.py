# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Rank-local spatial layout of a run: global and local grid, start and domain lengths.

``SpatialGeometry`` is the narrow view that solver-facing consumers need, such as
mechanical forcing. Domain decomposition is the partitioned case. A single-rank run is
the undecomposed case, where local equals global and ``local_start`` is zeros. A run's
geometry is :attr:`neurde.context.context.NeurdeContext.geometry`.

The file is separate from ``layout.py`` because IO hyperslabs and halo exchange read the
richer ``DomainDecomposition`` record. The consumers of this file need only the grid
view, and they import it without the decomposition.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

import torch

from neurde.runtime.distributed.layout import DomainDecomposition


class SpatialGeometry(NamedTuple):
    """
    The rank-local spatial layout of a grid and its optional decomposition.

    Attributes:
        global_shape: The number of cells along each axis of the whole grid.
        local_shape: The number of cells along each axis on this rank.
        local_start: The global index of the first local cell along each axis.
        domain_lengths: The length of the whole domain along each axis, in the length
            units of the run's grid.
    """

    global_shape: tuple[int, ...]
    local_shape: tuple[int, ...]
    local_start: tuple[int, ...]
    domain_lengths: tuple[float, ...]

    @property
    def ndim(self) -> int:
        """The number of spatial axes."""
        return len(self.global_shape)

    def layout_cache_key(self) -> tuple[int, ...]:
        """
        Return a stable key for the rank-local layout.

        Caches of the sponge ``sigma`` and of the forcing buffers use it.

        Returns:
            The tuple ``global_shape + local_shape + local_start``.
        """
        return self.global_shape + self.local_shape + self.local_start

    def axis_global_coordinates(
        self,
        axis: int,
        n_local: int,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, int]:
        """
        Return the global lattice indices of the local nodes on an axis.

        The local nodes are ``0 ... n_local - 1``.

        Args:
            axis: The spatial axis.
            n_local: The number of local nodes on the axis.
            device: The device of the returned tensor.
            dtype: The dtype of the returned tensor.

        Returns:
            The pair ``(global_coord, n_global)``. ``global_coord`` has shape
            ``(n_local,)`` and holds the local index plus ``local_start``. ``n_global``
            is the number of global cells on the axis.
        """
        local = torch.arange(n_local, device=device, dtype=dtype)
        n_global = self.global_shape[axis]
        return local + float(self.local_start[axis]), n_global


def geometry_for_local_grid(
    local_shape: Sequence[int],
    decomposition: DomainDecomposition | None,
) -> SpatialGeometry:
    """
    Build the spatial geometry of a rank-local grid.

    The function serves callers that have only partition indices, such as the sponge
    ``create_mask``. The ``domain_lengths`` are placeholders of one unit for each cell.
    A solver's geometry is ``solver.context.geometry``.

    Args:
        local_shape: The number of cells along each axis on this rank.
        decomposition: The layout of this rank. ``None`` or a disabled layout makes the
            local grid the global grid.

    Returns:
        The geometry of the grid.
    """
    local = tuple(local_shape)
    ndim = len(local)
    if decomposition is None or not decomposition.enabled:
        lengths = tuple(float(n) for n in local)
        return SpatialGeometry(
            global_shape=local,
            local_shape=local,
            local_start=(0,) * ndim,
            domain_lengths=lengths,
        )
    return SpatialGeometry(
        global_shape=decomposition.global_grid,
        local_shape=local,
        local_start=decomposition.global_start,
        domain_lengths=tuple(float(v) for v in decomposition.global_grid),
    )


__all__ = [
    "SpatialGeometry",
    "geometry_for_local_grid",
]
