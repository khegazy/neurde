# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The grid a run steps on: its index space and its metric, in one unit system.

`SpatialGrid` is the structure every solver shares. It holds the cell counts, the
domain's lengths and the cell size of one level. It also holds the length of each cell's
links when those differ from the lattice's (`neurde.grid.link_frame`). It holds the
porosity of each cell when the medium is homogenized (`neurde.grid.porous_medium`). It
holds the dimension of the physics beside the number of axes, so one object says how
many dimensions the problem has and how many the mesh resolves. Every solver and the
context read it, so it sits in `neurde.grid` and imports only the config layer, the link
frame and the porous medium.

`SpatialGrid` is frozen. The grid measured in another system is another `SpatialGrid`
(`scaled`). It remembers the grid that it came from (`SpatialGrid.case`), so the way
back is exact.

`SpatialGrid` does not hold the time axis (`neurde.grid.time.TimeAxis`). It does not hold
which cells a rank owns (`neurde.runtime.distributed.layout.DomainDecomposition`,
`NeurdeContext.layout`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import torch

from neurde.config.common.units import LATTICE_SYMBOLS
from neurde.grid.link_frame import UNIT_LINKS, LinkFrame
from neurde.units.framed import Framed

if TYPE_CHECKING:
    from neurde.config.common.discretization import DiscretizationConfig
    from neurde.grid.porous_medium import PorousMedium


@dataclass(frozen=True, slots=True)
class SpatialGrid(Framed):
    """
    A resolved grid: cell counts, lengths and cell size, in one unit system.

    The grid is what `resolve_discretization` settled, as numbers. `from_config` is the
    only place that reads the spatial block of a `DiscretizationConfig`. Everything
    downstream reads these fields. The domain's corner is the origin. Cell ``i`` of axis
    ``a`` spans ``[i dx, (i + 1) dx]``.

    Args:
        counts: Cells per axis, over the whole domain and not only this rank's part.
        lengths: The domain's length per axis, in `length_unit`.
        dx: The cell size, in `length_unit`. Every axis has this cell size.
        length_unit: Symbol of the unit of `lengths` and `dx`. None when the config
            records no unit.
        spatial_type: ``"provided"`` when the case states the spatial axis. ``"data"``
            when the axis comes from the discretization of a dataset.
        physical_dimension: The dimension of the problem that the physics states, which
            sets what a volume is (density is mass over ``length ** physical_dimension``).
            It is the number of axes for a plain run. It is lower on a strip, such as a
            1-D shock tube on a mesh of 3001 by 5 cells. It is higher for a physics with
            out-of-plane components, such as 3 for a 2-D mesh of an MHD wave that has
            ``u_z`` and ``B_z``. It has no unit, and it is the same in every unit system.
        link_frame: How long each cell's links are, in lattice links. The default is the
            lattice's own links (`UNIT_LINKS`). Only a physics whose medium has a sound
            speed that varies from cell to cell sets another frame. The frame is the
            metric of the grid, in dimensionless lattice sound speeds, so it does not
            change with the unit system. It covers the cells this rank owns.
            `build_context` sets it once, after the physics declares its units, because
            the layers convert by them.
        porous_medium: The porosity of each cell of a medium whose grains the grid does
            not resolve. None for a medium that is all fluid. Like the link frame, it
            covers the cells this rank owns, it has no unit, and it is the same in every
            unit system. `build_context` sets it and declares its ``porosity``
            observable. The carrier is given it where the carrier is made.
    """

    counts: tuple[int, ...]
    lengths: tuple[float, ...]
    dx: float
    length_unit: str | None
    spatial_type: Literal["data", "provided"]
    physical_dimension: int
    link_frame: LinkFrame = UNIT_LINKS
    porous_medium: PorousMedium | None = None

    @classmethod
    def from_config(
        cls, config: DiscretizationConfig, *, physical_dimension: int | None = None
    ) -> SpatialGrid:
        """
        Build the grid that a discretization config resolves to.

        Args:
            config: A resolved discretization. Its spatial block has the grid, the
                length and the resolution.
            physical_dimension: The dimension of the physics. The default is the number
                of axes, which is what a grid with no physics behind it has.

        Returns:
            The grid, in the length unit of the spatial block.

        Raises:
            ValueError: If the spatial block misses the grid, the length or the
                resolution, because the config was never resolved.
        """
        spatial = config.spatial
        if not spatial.grid or spatial.length is None or spatial.resolution is None:
            raise ValueError(
                "a SpatialGrid is built from a resolved discretization (grid, length "
                f"and resolution all known); got spatial={spatial.model_dump()}"
            )
        return cls(
            counts=tuple(spatial.grid),
            lengths=tuple(spatial.length),
            dx=spatial.resolution,
            length_unit=spatial.unit,
            spatial_type=spatial.type,
            physical_dimension=(
                len(spatial.grid) if physical_dimension is None else physical_dimension
            ),
        )

    @property
    def D(self) -> int:  # noqa: N802
        """The number of spatial axes of the grid."""
        return len(self.counts)

    @property
    def components(self) -> int:
        """
        The number of components of a vector field of this run.

        The velocity and the magnetic field have this many. A vector has one component
        along each axis of the mesh, so a physics of a lower dimension adds none. A
        physics of a higher dimension adds out-of-plane components, which vary along the
        axes of the mesh alone.
        """
        return max(self.physical_dimension, self.D)

    @property
    def spacings(self) -> tuple[float, ...]:
        """
        The cell size per axis, which is `dx` on every axis.

        The config refuses any other grid. The length of an axis is its cell count times
        `dx`.
        """
        return (self.dx,) * self.D

    def cell_centers(
        self, axis: int, *, device: torch.device, dtype: torch.dtype
    ) -> torch.Tensor:
        """
        Return the coordinates of the cell centres along one axis.

        The domain's corner is at zero. The coordinates run from ``dx / 2`` to
        ``length - dx / 2``.

        Args:
            axis: Index of the axis, from 0 to ``D - 1``.
            device: Device of the result.
            dtype: Precision of the result.

        Returns:
            A tensor of shape ``(counts[axis],)``, in `length_unit`.
        """
        half = 0.5 * self.dx
        return torch.linspace(
            half,
            self.lengths[axis] - half,
            self.counts[axis],
            device=device,
            dtype=dtype,
        )

    def scaled(self, *, length: float) -> SpatialGrid:
        """
        Measure this grid in another length unit.

        Only what carries units changes: the lengths and the cell size. The counts, the
        axis type and the link frame are the same in every system. The result carries
        the lattice length symbol (`LATTICE_SYMBOLS`). Its `case` is the grid in the
        case's units.

        Args:
            length: The length of the new unit, in the length unit of this grid. Must be
                positive. The context passes the length of one cell.

        Returns:
            A new grid with `lengths` and `dx` divided by *length*.
        """
        return self.as_converted(
            lengths=tuple(value / length for value in self.lengths),
            dx=self.dx / length,
            length_unit=LATTICE_SYMBOLS["length"],
        )

    def to_attr_dict(self) -> dict[str, Any]:
        """
        Return the ``spatial`` block of the ``discretization`` file attribute.

        The block has the shape the config writes.

        Returns:
            A dict with the keys ``type``, ``grid`` (the counts, as a list),
            ``resolution`` (`dx`), ``length`` (the lengths, as a list) and ``unit``.
        """
        return {
            "type": self.spatial_type,
            "grid": list(self.counts),
            "resolution": self.dx,
            "length": list(self.lengths),
            "unit": self.length_unit,
        }
