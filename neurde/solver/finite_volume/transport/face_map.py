# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
A cell map of the finite-volume solver, built from a value of each face.

The realizability limiter works on faces. A cell map has a value for each cell. This
file is the one place where the two meet, so that every face-based map takes the same
rule. A cell takes the values of the face before it and of the face after it, along each
axis, and the sweeps of a step combine into one map. The file is separate from the
limiter because the map holds no limiter logic.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import torch

from neurde.fields.variables.spec import VariableSpec, mesoscopic
from neurde.simulation.cell_maps import CellMapProducer
from neurde.solver.finite_volume.transport.dugks.face_stencil import faces_around_cells

if TYPE_CHECKING:
    from neurde.fields import Fields
    from neurde.simulation.statistics import SimulationStatistics

Tensor = torch.Tensor


class FaceMap(CellMapProducer):
    """
    One cell map of a step, taken from the faces of its sweeps.

    A sweep gives a value for each face of one axis. The cell takes the *sum* of the values
    of its two faces, or the *largest* of them. The sweeps of the step then combine the same
    way, the sum of the axes or the largest. The map is an ``int32`` count with the shape of
    the cells, ``(B, 1, *grid)``.

    Attributes:
        cells: The map of the step so far, ``None`` before the first sweep.
        simulation_statistics: ``None``. The map keeps no statistics. It is a statistics
            owner so that the rollout finds it as a producer.
    """

    def __init__(self, key: str, *, owner: str, combine: Literal["sum", "max"]) -> None:
        """
        Name the map and the rule that combines faces and sweeps.

        Args:
            key: The mesoscopic name of the map.
            owner: The name of the class that declares the variable.
            combine: ``"sum"`` for a count of faces, ``"max"`` for the largest count of
                any face.
        """
        self.cell_map_key = key
        self.owner = owner
        self.combine = combine
        self.cells: Tensor | None = None
        self.simulation_statistics: SimulationStatistics | None = None

    def cell_map_variable(self, *, record: bool) -> VariableSpec:
        """
        Return the map as a variable of its owner.

        Args:
            record: Whether the run records the map to disk.

        Returns:
            The mesoscopic variable named ``cell_map_key``.
        """
        return mesoscopic(self.cell_map_key, owner=self.owner, record=record)

    def begin(self) -> None:
        """
        Start the map of a step.

        The sweeps of the step before are dropped.
        """
        self.cells = None

    def add(
        self, faces: Tensor, *, normal_dim: int, solid: Tensor | None = None
    ) -> None:
        """
        Add the sweep over one axis.

        Args:
            faces: The value of each face of the axis, ``(B, 1, ...)`` with ``n + 1``
                entries along the normal. A boolean mask counts one where it is true.
            normal_dim: The axis of the face normal, counted from the end.
            solid: The solid cells ``(1, 1, *grid)``, which have no map. ``None`` with
                none.
        """
        before, after = faces_around_cells(faces.to(torch.int32), normal_dim=normal_dim)
        cells = (
            before + after if self.combine == "sum" else torch.maximum(before, after)
        )
        if solid is not None:
            cells = cells * ~solid
        if self.cells is None:
            self.cells = cells
        elif self.combine == "sum":
            self.cells = self.cells + cells
        else:
            self.cells = torch.maximum(self.cells, cells)

    def publish(self, fields: Fields, *, like: Tensor) -> None:
        """
        Publish the map of the step when the run keeps it.

        A step that added no sweep publishes zeros, so a map of an earlier step is never
        read as this one's.

        Args:
            fields: The carrier that receives the map in ``fields.mesoscopic``.
            like: A cell field ``(B, 1, *grid)`` that gives the shape of the zeros.
        """
        if self.store_cell_maps:
            counts = self.cells
            if counts is None:
                counts = torch.zeros_like(like, dtype=torch.int32)
            self.publish_cell_map(fields, counts)


__all__ = ["FaceMap"]
