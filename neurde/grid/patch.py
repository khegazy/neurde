# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Where a fine patch sits in its coarse level.

`Patch` is a record of geometry with no tensors and no solver state. The LBM and the finite-volume
solvers and their refinement hierarchies share it, so it sits in `neurde.grid` and
imports only the patch config.

A *patch* is a box of cells of the coarse level, refined by an integer *ratio*. A
coarse-to-fine transfer fills *ghost* fine cells on every side of the box before each
step. The scheme follows [@Berger1989] with the fixed-size blocks of
[@MacNeice2000]. A box can span a periodic axis of the coarse level in full
(*through* that axis). The box then has no sides along that axis and no ghost cells, so
the patch is periodic there too.
"""

from __future__ import annotations

from collections.abc import Collection, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Self

import torch

if TYPE_CHECKING:
    from neurde.config.components.refinement import PatchConfig

Tensor = torch.Tensor


@dataclass(frozen=True)
class Patch:
    """
    A box of the coarse level, refined by *ratio*, with *ghost* fine cells around it.

    Args:
        lo: The first coarse cell of the box, per axis.
        hi: One past the last coarse cell of the box, per axis. Each entry is above the
            same entry of `lo`.
        ratio: Fine cells per coarse cell along each axis. At least 2.
        ghost: Fine cells of padding on each side of the box. A positive multiple of
            `ratio`, so the padding fills whole coarse cells.
        through: The axes along which the box spans a periodic axis of the coarse level
            in full. Those axes have no ghost cells.

    Raises:
        ValueError: If `lo` and `hi` differ in length, the box is empty, or `ratio`,
            `ghost` or `through` breaks the rule above. A `through` axis must be an axis
            of the box, and none repeats.
    """

    lo: tuple[int, ...]
    hi: tuple[int, ...]
    ratio: int
    ghost: int
    through: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if len(self.lo) != len(self.hi):
            raise ValueError("a patch has one lower and one upper corner per axis")
        if any(high <= low for low, high in zip(self.lo, self.hi, strict=True)):
            raise ValueError(f"the box {self.lo}..{self.hi} is empty")
        if self.ratio < 2:
            raise ValueError(f"a refinement ratio is at least 2, got {self.ratio}")
        if self.ghost < 1 or self.ghost % self.ratio:
            raise ValueError(
                f"the ghost cells must fill whole coarse cells: {self.ghost} is not a "
                f"positive multiple of the ratio {self.ratio}"
            )
        if len(set(self.through)) != len(self.through) or any(
            not 0 <= axis < self.dim for axis in self.through
        ):
            raise ValueError(
                f"the axes a patch spans in full {self.through} are distinct axes of "
                f"its {self.dim} dimensions"
            )

    @classmethod
    def of(
        cls,
        config: PatchConfig,
        *,
        counts: Sequence[int],
        periodic_axes: Collection[int],
        ghost: int,
    ) -> Self:
        """
        Build the patch a case asks for on a coarse level.

        An axis that the box covers in full is spanned (``through``). The coarse level
        must wrap that axis. A box that reaches the end of an axis the coarse level does
        not wrap has no coarse cells to interpolate its padding from.

        Args:
            config: The case's patch block, with the corners ``lo`` and ``hi`` in coarse
                cells and the refinement ``ratio``.
            counts: Cells per axis of the coarse level.
            periodic_axes: The axes of the coarse level that wrap.
            ghost: Fine cells of padding on each side of the box.

        Returns:
            The patch, with ``through`` set to the axes the box covers in full.

        Raises:
            ValueError: If the config and the coarse level differ in dimension. If the
                box reaches beyond the coarse level. If the box covers an axis in full
                that the coarse level does not wrap. The `Patch` constructor can also
                raise.
        """
        if len(config.lo) != len(counts):
            raise ValueError(
                f"the patch has {len(config.lo)} dimensions, the coarse level "
                f"{len(counts)}"
            )
        for axis, (high, count) in enumerate(zip(config.hi, counts, strict=True)):
            if high > count:
                raise ValueError(
                    f"the patch reaches cell {high} of axis {axis}, beyond its {count}"
                )
        through = tuple(
            axis
            for axis, (low, high, count) in enumerate(
                zip(config.lo, config.hi, counts, strict=True)
            )
            if (low, high) == (0, count)
        )
        for axis in through:
            if axis not in periodic_axes:
                raise ValueError(
                    f"the patch covers axis {axis} in full, which the coarse level does "
                    "not wrap: it would have no coarse cells to fill its padding from"
                )
        return cls(
            lo=tuple(config.lo),
            hi=tuple(config.hi),
            ratio=config.ratio,
            ghost=ghost,
            through=through,
        )

    @property
    def dim(self) -> int:
        """The number of spatial axes of the box."""
        return len(self.lo)

    def ghost_cells(self, axis: int) -> int:
        """
        Return the fine cells of padding on each side of the box along one axis.

        Args:
            axis: Index of the axis, from 0 to `dim` - 1.

        Returns:
            0 for an axis in `through`, else `ghost`.
        """
        return 0 if axis in self.through else self.ghost

    @property
    def interior(self) -> tuple[int, ...]:
        """The fine cells of the box, per axis."""
        return tuple(
            (hi - lo) * self.ratio for lo, hi in zip(self.lo, self.hi, strict=True)
        )

    @property
    def shape(self) -> tuple[int, ...]:
        """The fine cells of the padded patch, per axis."""
        return tuple(
            n + 2 * self.ghost_cells(axis) for axis, n in enumerate(self.interior)
        )

    @property
    def halo(self) -> int:
        """The coarse cells the ghost cells span on each side."""
        return self.ghost // self.ratio

    @property
    def covered(self) -> tuple[slice, ...]:
        """The coarse cells under the box, over the trailing spatial axes."""
        return tuple(
            slice(low, high) for low, high in zip(self.lo, self.hi, strict=True)
        )

    @property
    def inside(self) -> tuple[slice, ...]:
        """The fine cells of the box in the padded patch, over the trailing axes."""
        return tuple(
            slice(self.ghost_cells(axis), self.ghost_cells(axis) + n)
            for axis, n in enumerate(self.interior)
        )

    def composite_integral(
        self, coarse: Tensor, fine: Tensor, *, coarse_dx: float, fine_dx: float
    ) -> Tensor:
        """
        Integrate a field over the composite grid of the two levels.

        The composite grid has the coarse cells that the patch does not cover and the
        fine cells of its box. Each cell is weighted by its volume. A conservative
        scheme keeps this integral constant in a closed box.

        Args:
            coarse: The field on the coarse level, shape ``(B, C, *cells)``. The two
                leading axes are the batch and the channel.
            fine: The field on the padded patch, shape ``(B, C, *shape)``.
            coarse_dx: The cell size of the coarse level, in a length unit that both
                levels share.
            fine_dx: The cell size of the fine level, in the same length unit.

        Returns:
            The integral of each channel, shape ``(B, C)``, in the unit of the field
            times ``dx ** dim``.
        """
        dim = self.dim
        outside = coarse.clone()
        outside[(slice(None), slice(None), *self.covered)] = 0.0
        cells = tuple(range(2, 2 + dim))
        return (
            outside.sum(dim=cells) * coarse_dx**dim
            + fine[(slice(None), slice(None), *self.inside)].sum(dim=cells)
            * fine_dx**dim
        )
