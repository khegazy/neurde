# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define DomainDecompositionConfig, the ``domain_decomposition:`` block.

The block holds the enable switch, the mesh shape, the axis and the halo width. This
file is separate because :mod:`neurde.runtime.distributed.domain` expands it into the
rank-local layout, and the runtime layer must not own the schema.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict


class DomainDecompositionConfig(BaseModel):
    """
    The ``domain_decomposition:`` block of a run.

    ``enabled`` is the compose-time switch. If it is false,
    ``build_domain_decomposition`` returns a disabled
    :class:`~neurde.runtime.distributed.layout.DomainDecomposition` stub. If it is true,
    ``build_domain_decomposition`` expands this config into the rank-local brick:
    ``local_grid``, halo metadata, neighbors and more. The model allows extra keys so
    that dumps round-trip cleanly. They are not the runtime source of truth.
    """

    model_config = ConfigDict(extra="allow")

    # Whether the grid splits across ranks. A run with more than one rank requires
    # `true`.
    enabled: bool = False
    # The number of ranks along each spatial axis. Its product is the world size. `None`
    # falls back to `axis`, then to a shape inferred from the grid.
    mesh_shape: list[int] | None = None
    # The one axis that all ranks split, counted from the last when negative.
    # `mesh_shape` takes precedence, and `None` infers the shape.
    axis: int | None = None
    # The halo width in cells, one number for every split axis or a list with one entry
    # per axis. `None` means 1. An unsplit axis gets 0.
    halo_width: list[int] | int | None = None
    # Whether the master rank prints its slice of the decomposition when the run builds
    # it.
    print_topology: bool = False
