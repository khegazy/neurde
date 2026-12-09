# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Zero-gradient face condition that copies the interior layer onto the face.

``Neuman`` rewrites the index tables of the stream so that the face layer reads the
first interior layer. It changes no population after the step. Under domain
decomposition it rewrites only a face on the outer boundary of the global domain.

The condition acts on the pulls of the stream and on nothing else. A derived field (a
curl, a divergence, a gradient) takes its derivative from the lattice stencil of the grid
(:class:`~neurde.calculators.stencil.LatticeStencil`). The stencil does not know the
condition: past any open face it reads the cell's own value again. On the face layer the
derivative is the one-sided difference, which is half of the central one for a field
with a gradient there. It is the same for every open face and in a decomposed run.

Each face type has its own file under ``domain/``. The YAML ``type: neuman`` selects
this class, which registers under that type.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, ClassVar

import torch

from neurde.fields import Fields
from neurde.io.rollout.geometry_metadata import BoundaryDisplayStyle
from neurde.solver.lbm.boundaries.base import BaseBoundary
from neurde.solver.lbm.boundaries.registry import register_lbm_boundary

if TYPE_CHECKING:
    from neurde.context.numeric import Numeric
    from neurde.solver.lbm.solver import LBMSolver
    from neurde.solver.lbm.stream.fixed.standard import StandardStream


@register_lbm_boundary("neuman")
class Neuman(BaseBoundary):
    """
    Zero-gradient face condition on the faces it names.

    The condition copies the first interior layer onto the face layer through the index
    tables of the stream. It reads no velocity. It does not change the derivative of a
    derived field on the face layer, which is the one-sided difference of the lattice
    stencil (:class:`~neurde.calculators.stencil.LatticeStencil`).

    Args:
        N_spatial_dims: Number of spatial axes.
        dimensions: Axis index of each face. A negative index counts from the last axis.
        boundaries: Side of each face, parallel to ``dimensions``. 0 is low and 1 is
            high.
        numeric: The run's precision and device.

    Raises:
        ValueError: If an entry of ``boundaries`` is not 0 or 1.
    """

    holds_in_a_medium: ClassVar[bool] = True

    DISPLAY: ClassVar[BoundaryDisplayStyle] = BoundaryDisplayStyle(
        key="neuman",
        label="Neumann",
        color="#54A24B",
    )
    reads_velocity: ClassVar[bool] = False

    def __init__(
        self,
        N_spatial_dims: int,
        dimensions: Sequence[int],
        boundaries: Sequence[int],
        numeric: Numeric,
    ) -> None:
        super().__init__(N_spatial_dims, dimensions, boundaries, numeric)
        for bnd in boundaries:
            if bnd not in (0, 1):
                raise ValueError(f"boundaries entries must be 0 or 1; got {bnd!r}")

    def spatial_update(
        self, spatial_grid: Sequence[int], streaming: StandardStream
    ) -> StandardStream:
        """
        Rewrite the pull tables of the stream so each face reads its interior layer.

        Under domain decomposition, the method skips a face that borders another rank.
        It skips every face when the decomposition is periodic. Halo streaming rebuilds
        its indices at step time and does not read the tables. The method does nothing
        when the stream has not built them.

        Args:
            spatial_grid: Number of cells along each spatial axis.
            streaming: The stream whose pull tables the method rewrites.

        Returns:
            ``streaming``, after the rewrite.
        """
        super().spatial_update(spatial_grid, streaming)
        streaming.map_tables(lambda table: self._update_single_dim(table, streaming))
        return streaming

    def _is_physical_boundary_face(
        self, streaming: StandardStream, spatial_dim: int, bnd: int
    ) -> bool:
        dd = streaming.domain_decomposition
        if not dd.enabled:
            return True
        if dd.periodic:
            return False

        if spatial_dim < 0 or spatial_dim >= len(dd.axis_neighbors):
            return True

        axis = dd.axis_neighbors[spatial_dim]
        if bnd == 0:
            return axis.minus is None
        return axis.plus is None

    def _update_single_dim(
        self, indices: torch.Tensor, streaming: StandardStream
    ) -> torch.Tensor:
        for ref in self.iter_configured_face_refs():
            spatial_dim = ref.face.axis
            bnd = ref.face.boundary_index
            if not self._is_physical_boundary_face(streaming, spatial_dim, bnd):
                continue
            dim_idx = ref.dim_idx
            _indices = torch.movedim(indices, dim_idx, 0)
            if bnd == 0:
                _indices[0] = _indices[1]
            elif bnd == 1:
                _indices[-1] = _indices[-2]
            else:
                raise ValueError(f"Cannot handle boundary value {bnd}, only 0 and 1")
            indices = torch.movedim(_indices, 0, dim_idx)
        return indices

    def __call__(self, solver: LBMSolver, fields: Fields) -> Fields:
        """Return ``fields`` unchanged, as the stream tables carry the condition."""
        del solver
        return fields
