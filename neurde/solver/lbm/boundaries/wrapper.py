# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The composite container of the outer-domain conditions of a run: ``BoundaryWrapper``.

The LBM solver holds one :class:`BoundaryWrapper` and calls it like a single condition.
The wrapper keeps the conditions, the sponge and the periodic axes together and applies
them in a fixed order. It is not a face condition, so it stays out of :mod:`base`, which
defines the interface of one condition. :mod:`face_compose` builds it.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from neurde.fields import Fields
from neurde.solver.lbm.boundaries.base import BaseBoundary
from neurde.solver.lbm.boundaries.boundary_ops import face_index
from neurde.utils.layout import SPATIAL_AXIS_NAMES

if TYPE_CHECKING:
    from neurde.context.numeric import Numeric
    from neurde.solver.lbm.boundaries.modifiers.face_absorbing_sponge import (
        FaceAbsorbingSponge,
    )
    from neurde.solver.lbm.solver import LBMSolver
    from neurde.solver.lbm.stream.fixed.standard import StandardStream


class BoundaryWrapper:
    """
    A run's domain face conditions and its sponge, applied in order as one condition.

    :func:`~neurde.solver.lbm.boundaries.face_compose.build_domain_boundaries` builds it,
    and the LBM solver calls that function with the case. Obstacles are a separate list
    on the solver, owned by
    :class:`~neurde.solver.lbm.boundaries.walls.manager.WallManager`.

    The **conditions** own domain faces. The **sponge** is an absorbing buffer that owns
    none, so the wrapper holds it apart. A face is addressed through the conditions
    alone, and the sponge always acts after them.

    - :meth:`create_mask` combines the face mask of each child into ``mask`` with OR.
    - :meth:`spatial_update` threads ``streaming`` through each child and returns the
      final streaming object. The children edit the tables of Neumann-style faces.
    - :meth:`refresh_from_solver` has each child re-derive what it reads from the
      solver.
    - ``__call__`` chains ``fields`` through each child in the same order.

    Args:
        conditions: The domain face conditions, in the order they act.
        numeric: The run's precision and device.
        sponge: The absorbing buffer, which acts after every condition. ``None`` for
            none.
        periodic_dimensions: Axes the stream wraps. ``None`` leaves the stream's axes as
            they are.

    Attributes:
        mask: Boolean mask of the cells that the children own. Set by
            :meth:`create_mask`.
        tau_floor: Lower bound of the collision's relaxation time at every face node
            that a condition stiffens, shape ``(1, 1, *grid)`` and zero elsewhere.
            ``None`` when no condition stiffens a node.
    """

    conditions: list[BaseBoundary]
    sponge: FaceAbsorbingSponge | None
    mask: torch.Tensor
    periodic_dimensions: list[int] | None
    numeric: Numeric
    tau_floor: torch.Tensor | None

    def __init__(
        self,
        conditions: Sequence[BaseBoundary],
        numeric: Numeric,
        *,
        sponge: FaceAbsorbingSponge | None = None,
        periodic_dimensions: list[int] | None = None,
    ) -> None:
        self.conditions = list(conditions)
        self.sponge = sponge
        self.numeric = numeric
        self.tau_floor = None
        self.periodic_dimensions = (
            None if periodic_dimensions is None else list(periodic_dimensions)
        )

    @property
    def children(self) -> list[BaseBoundary | FaceAbsorbingSponge]:
        """The conditions, then the sponge: everything that acts on the fields."""
        return [*self.conditions, *([] if self.sponge is None else [self.sponge])]

    def set_driven(self, axis: str, side: str, param: str, value: float) -> None:
        """
        Hand the drive to the condition that owns a face.

        A run configures one condition for each face, so exactly one condition answers.
        A face with no condition means the case bound a face that it never configured,
        and the wrapper raises instead of skipping it.

        Args:
            axis: Name of the face's axis (``x``, ``y`` or ``z``).
            side: Side of the face, ``"low"`` or ``"high"``.
            param: Flat name of the driven quantity, as in
                :meth:`BaseBoundary.set_driven`.
            value: The new value, in the solver's frame.

        Raises:
            KeyError: If no condition is configured on the face.
        """
        axis_index = SPATIAL_AXIS_NAMES.index(axis)
        for condition in self.conditions:
            for ref in condition.iter_configured_face_refs():
                if ref.face.axis == axis_index and ref.face.side == side:
                    condition.set_driven(axis, side, param, value)
                    return
        raise KeyError(
            f"no boundary condition is configured on face {axis}.{side}, "
            f"so {param!r} cannot be driven there"
        )

    def create_mask(self, spatial_grid: Sequence[int]) -> None:
        """
        Build the union of the face masks of every child.

        Args:
            spatial_grid: Number of cells along each spatial axis of the global grid.
        """
        self.mask = torch.zeros(spatial_grid, device=self.numeric.device).to(torch.bool)
        for cls in self.children:
            cls.create_mask(spatial_grid)
            if cls.mask is not None:
                self.mask = self.mask + cls.mask

    def spatial_update(
        self, spatial_grid: Sequence[int], streaming: StandardStream
    ) -> StandardStream:
        """
        Set periodicity, rebuild the gather tables, then apply each child's edits.

        Args:
            spatial_grid: Number of cells along each spatial axis.
            streaming: The stream of the solver.

        Returns:
            The streaming object after every child has edited it.
        """
        if self.periodic_dimensions is not None:
            streaming.periodic_axes = frozenset(self.periodic_dimensions)
            streaming.initialize_streaming(spatial_grid)
        for cls in self.children:
            streaming = cls.spatial_update(spatial_grid, streaming)
        return streaming

    def refresh_from_solver(self, solver: LBMSolver) -> None:
        """
        Have each child re-derive what it reads, then build the tau floor.

        The floor is the lower bound of the relaxation time at the face nodes that the
        conditions stiffen. The solver calls this method after :meth:`spatial_update`,
        when the grid and the equilibria exist.

        Args:
            solver: The live solver.
        """
        for child in self.children:
            child.refresh_from_solver(solver)
        grid = list(solver.context.layout.local_grid)
        floor: torch.Tensor | None = None
        for condition in self.conditions:
            if condition.collision_tau_floor <= 0.0:
                continue
            for ref in condition.iter_owned_face_refs(solver):
                if floor is None:
                    floor = self.numeric.zeros(grid)
                moved = torch.movedim(floor, ref.face.axis, 0)
                moved[face_index(ref.face.boundary_index, moved.shape[0])].clamp_(
                    min=condition.collision_tau_floor
                )
        self.tau_floor = None if floor is None else floor.reshape(1, 1, *grid)

    def __call__(self, solver: LBMSolver, fields: Fields) -> Fields:
        """Apply each child in order."""
        for cls in self.children:
            fields = cls(solver, fields)
        return fields
