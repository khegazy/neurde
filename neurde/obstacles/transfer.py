# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
What an obstacle that moves does to the gas in the cells it passes.

The lattice wall manager and the finite-volume wall boundary import this module. Both
exchange conserved quantities between orthogonal neighbors, whatever the solver keeps
them in. A lattice keeps populations. A finite-volume cell keeps mass, momentum and
energy. So the functions are written once, on any array whose trailing axes are the
grid's.

A wall that advances covers fluid cells, and one that retreats uncovers solid ones. The
cells next to a covered cell take its gas. So the fluid keeps its mass, momentum and
energy, and a piston compresses what it pushes. The fluid cells next to an uncovered
cell share what they hold with it. A piston drawn out of a gas draws an expansion and
makes no mass. A finite-volume wall does not exchange: its face passes the gas it
sweeps, and the cell it uncovers only takes the state beside it
(:meth:`CellTransfer.extend`).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch

Tensor = torch.Tensor


def neighbor_offsets(ndim: int) -> list[tuple[int, ...]]:
    """
    Return the orthogonal neighbors of a cell as shifts.

    Args:
        ndim: The number of spatial axes.

    Returns:
        A list of ``2 * ndim`` tuples, one for each neighbor. Each tuple is ``-1`` or
        ``1`` on one axis and 0 on the others, and brings that neighbor to the cell.
    """
    return [
        tuple(sign if axis == which else 0 for axis in range(ndim))
        for which in range(ndim)
        for sign in (-1, 1)
    ]


def rolled(x: Tensor, offset: Sequence[int]) -> Tensor:
    """
    Read an array *offset* cells away, periodically.

    At each cell, the result is the value of *x* at ``cell - offset``. The shift acts on
    the trailing (spatial) axes.

    Args:
        x: The array, with the spatial axes last.
        offset: The shift along each spatial axis, one value for each trailing axis.

    Returns:
        The shifted array, with the shape of *x*.
    """
    return torch.roll(x, tuple(offset), tuple(range(-len(offset), 0)))


@dataclass(frozen=True)
class CellTransfer:
    """
    The cells a move of the solid changes hands in, and how the gas moves between them.

    The solid before and after the move builds it. Cells that are fluid in both
    (*donors*) are the ones that give and take. A cell that is solid after the move can
    hold no gas, and one that was solid before holds none worth keeping.

    Args:
        covered: The fluid that became solid, a boolean array ``(*spatial)``.
        uncovered: The solid that became fluid, a boolean array ``(*spatial)``.
        donors: The cells that are fluid before and after, a boolean array
            ``(*spatial)``.
    """

    covered: Tensor
    uncovered: Tensor
    donors: Tensor

    @classmethod
    def from_solids(cls, old_solid: Tensor, new_solid: Tensor) -> CellTransfer:
        """
        Build the transfer from the solid before and after a move.

        Args:
            old_solid: The solid mask before the move, a boolean array ``(*spatial)``.
            new_solid: The solid mask after the move, with the same shape.

        Returns:
            The transfer.
        """
        return cls(
            covered=~old_solid & new_solid,
            uncovered=old_solid & ~new_solid,
            donors=~old_solid & ~new_solid,
        )

    @property
    def moved(self) -> bool:
        """Whether any cell changed hands."""
        return bool((self.covered | self.uncovered).any())

    @property
    def affected(self) -> Tensor:
        """
        The cells whose content a move changes.

        They are the cells that change hands and the fluid beside them.
        """
        changed = self.covered | self.uncovered
        return changed | (self.donors & self.beside(changed))

    def beside(self, cells: Tensor) -> Tensor:
        """
        Mark the cells with an orthogonal neighbor in *cells*.

        Args:
            cells: A boolean array ``(*spatial)``.

        Returns:
            A boolean array with the shape of *cells*.
        """
        out = torch.zeros_like(cells)
        for offset in neighbor_offsets(cells.ndim):
            out = out | rolled(cells, offset)
        return out

    def hand_over(self, x: Tensor) -> Tensor:
        """
        Split the content of each covered cell between its neighbors nearer the fluid.

        *x* is a conserved quantity ``(..., *spatial)``, such as a population or a mass.
        A covered cell beside the fluid gives its content to the fluid cells that stay
        fluid. The wall can cover a cell further in, where a staircase edge jumped a
        corner. That cell gives its content to the covered cells between it and the
        fluid. These pass it on in turn, so the gas of a whole covered patch reaches the
        fluid. The receiving neighbors share the content equally. The method does not
        zero the covered cells.

        Args:
            x: The conserved quantity, spatial axes last.

        Returns:
            *x* with the content of the covered cells added to their receivers.

        Raises:
            ValueError: If a covered cell has no path to the fluid.
        """
        offsets = neighbor_offsets(self.covered.ndim)
        reached = self.donors
        layers: list[tuple[Tensor, Tensor]] = []
        remaining = self.covered
        while bool(remaining.any()):
            layer = remaining & self.beside(reached)
            if not bool(layer.any()):
                raise ValueError(
                    "a wall covered a cell with no path to the fluid: its gas has "
                    "nowhere to go (two obstacles meet)"
                )
            layers.append((layer, reached))
            reached = reached | layer
            remaining = remaining & ~layer
        for layer, receivers in reversed(layers):
            count = sum(
                (rolled(receivers.to(x.dtype), offset) for offset in offsets),
                torch.zeros_like(layer, dtype=x.dtype),
            )
            share = x / count.clamp(min=1.0)
            gained = torch.zeros_like(x)
            for offset in offsets:
                gives = rolled(layer, offset) & receivers
                gained = gained + torch.where(gives, rolled(share, offset), 0.0)
            x = x + gained
        return x

    def spread(self, x: Tensor) -> Tensor:
        """
        Fill each uncovered cell from the fluid next to it.

        Each fluid cell beside an uncovered cell shares what it holds equally between
        itself and the uncovered cells it touches. A wall can leave an uncovered cell
        behind a corner. The cells filled before it fill it in turn, so the whole
        uncovered patch holds gas. A cell with no path to the fluid keeps what it held
        as a solid.

        Args:
            x: The conserved quantity, spatial axes last.

        Returns:
            *x* with the uncovered cells filled.
        """
        offsets = neighbor_offsets(self.uncovered.ndim)
        sources = self.donors
        remaining = self.uncovered
        while bool(remaining.any()):
            touched = remaining & self.beside(sources)
            if not bool(touched.any()):
                break
            neighbors = sum(
                (rolled(touched.to(x.dtype), offset) for offset in offsets),
                torch.zeros_like(touched, dtype=x.dtype),
            )
            giving = sources & (neighbors > 0)
            share = x / (1.0 + neighbors)
            gained = torch.zeros_like(x)
            for offset in offsets:
                gives = rolled(giving, offset) & touched
                gained = gained + torch.where(gives, rolled(share, offset), 0.0)
            x = torch.where(touched, gained, torch.where(giving, share, x))
            sources = sources | touched
            remaining = remaining & ~touched
        return x

    def extend(self, x: Tensor) -> Tensor:
        """
        Fill each uncovered cell with the mean of the fluid cells next to it.

        This is the transfer of a wall whose face passes the gas it sweeps
        (``rho u_wall``) in the face pass. The method does not transfer the gas of a
        covered cell. A finite-volume cell holds the state of its gas. A face that moves
        with the wall draws the mass of the cells it uncovers out of the fluid the step
        before. It pushes in the mass of the cells it covers. So no cell has to give or
        take any here.

        *x* is the state of a cell ``(..., *spatial)``: the mass, momentum and total
        energy per cell. An uncovered cell that a wall left behind a corner takes the
        mean of the cells filled before it. A cell with no path to the fluid keeps what
        it held.

        Args:
            x: The state of each cell, spatial axes last.

        Returns:
            *x* with the uncovered cells filled.
        """
        offsets = neighbor_offsets(self.uncovered.ndim)
        sources = self.donors
        remaining = self.uncovered
        while bool(remaining.any()):
            touched = remaining & self.beside(sources)
            if not bool(touched.any()):
                break
            total = torch.zeros_like(x)
            count = torch.zeros_like(touched, dtype=x.dtype)
            for offset in offsets:
                gives = rolled(sources, offset)
                total = total + torch.where(gives, rolled(x, offset), 0.0)
                count = count + gives.to(x.dtype)
            x = torch.where(touched, total / count.clamp(min=1.0), x)
            sources = sources | touched
            remaining = remaining & ~touched
        return x
