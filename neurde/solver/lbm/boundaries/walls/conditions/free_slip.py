# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Free-slip wall for fluid-solid LBM links: specular reflection of the populations.

The wall manager builds a :class:`FreeSlip` for each obstacle with
``momentum: free_slip``. It has its own file because it does not use the link set of the
bounce-back conditions. It reflects over pairs of neighbouring nodes, which it builds
from the obstacle mask and the solid mask.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar

import torch

from neurde.io.rollout.geometry_metadata import BoundaryDisplayStyle

if TYPE_CHECKING:
    from neurde.lattice.lattice import Lattice


@dataclass(frozen=True, slots=True)
class _Take:
    """
    A rule that fills one unknown channel of a fluid node from a neighbour cell.

    At the fluid nodes of ``where``, the channel ``into`` takes the channel ``source``.
    It reads the cell at ``offset`` from the node, as that cell holds it after the
    stream.
    """

    into: int
    source: int
    offset: tuple[int, ...]
    where: torch.Tensor


def _cell_at(field: torch.Tensor, offset: tuple[int, ...]) -> torch.Tensor:
    """Read ``field`` at ``x + offset`` for every cell ``x``, with periodic wrap."""
    moved = [(shift, dim) for dim, shift in enumerate(offset) if shift]
    if not moved:
        return field
    shifts, dims = zip(*((-shift, dim) for shift, dim in moved), strict=True)
    return torch.roll(field, shifts=shifts, dims=dims)


@dataclass
class FreeSlip:
    """
    Stationary free-slip wall by mirror reflection (halfway links, D2Q9).

    A fluid node next to a solid cell lacks the populations that would have come out of
    it. These are the *unknown* channels ``i``, whose source ``x - c_i`` is solid.
    Bounce-back (no-slip) hands the unknown ``i`` the population that the node sent
    along ``-c_i``. Reflection off a wall with normal ``n`` (into the solid) hands it
    the population that the mirror image of the wall sent. That is the same channel with
    the normal component reversed and the tangential component kept. The reflection
    reads it where it landed, the solid cell ``x + n`` in front of the node.

    That population is the one that the neighbour along the wall, ``x - c_t e_t``, lost
    into ``x + n``. The reflection is therefore a swap between two neighbours of the two
    sources that bounce-back gives them. Each of the pair takes the other's lost
    population. This is a permutation of the unknowns, so mass is exactly conserved. The
    swap applies where the pair exists: both nodes are fluid and both cells in front of
    them are solid in this wall. At a corner, a step or a one-cell tip there is no pair,
    and the unknown takes its bounce-back partner. The node-local alternative is the
    reflected channel of the node itself. It is first order. It shifts the tangential
    structure of the populations by one cell and does not preserve a flow that varies
    along the wall.

    Args:
        takes: The rules that fill the unknown channels, applied in order.
    """

    DISPLAY: ClassVar[BoundaryDisplayStyle] = BoundaryDisplayStyle(
        key="free_slip",
        label="free-slip",
        color="#59A14F",
        hatch=None,
        fill_interior=False,
    )

    takes: tuple[_Take, ...]

    @classmethod
    def build(
        cls, obstacle: torch.Tensor, solid: torch.Tensor, lattice: Lattice
    ) -> FreeSlip:
        """
        Build the wall of the cells ``obstacle`` among the ``solid`` cells of a domain.

        ``solid`` holds every obstacle, so a node counts as fluid only if no obstacle
        covers it.

        Args:
            obstacle: Boolean mask of the cells of this wall, shape ``(*grid)``, on the
                run's device.
            solid: Boolean mask of every solid cell of the domain, shape ``(*grid)``, on
                the run's device.
            lattice: The velocity set. It must be D2Q9.

        Returns:
            The wall.

        Raises:
            NotImplementedError: If the lattice is not two-dimensional.
        """
        if lattice.D != 2:
            raise NotImplementedError(
                "free-slip walls reflect the diagonal links of a flat wall: D2Q9 only"
            )
        links = [tuple(int(v) for v in row) for row in lattice.integer_links]
        opposite = [int(j) for j in lattice.opposite_channels]
        fluid = ~solid
        channel_of = {offset: q for q, offset in enumerate(links)}
        takes: list[_Take] = []
        for i, c in enumerate(links):
            if not any(c):
                continue
            unknown = fluid & _cell_at(obstacle, tuple(-v for v in c))
            reflected = torch.zeros_like(unknown)
            if all(c):
                for normal in range(2):
                    along = 1 - normal
                    face = [0, 0]
                    face[normal] = -c[normal]
                    partner = [0, 0]
                    partner[along] = -c[along]
                    where = (
                        unknown
                        & _cell_at(obstacle, tuple(face))
                        & _cell_at(fluid, tuple(partner))
                    )
                    reflected = reflected | where
                    mirrored = tuple(-v if d == normal else v for d, v in enumerate(c))
                    takes.append(
                        _Take(i, channel_of[mirrored], tuple(face), where.clone())
                    )
            takes.append(
                _Take(i, opposite[i], links[opposite[i]], unknown & ~reflected)
            )
        return cls(takes=tuple(takes))

    def apply(self, dist: torch.Tensor, **_unused: object) -> torch.Tensor:
        """
        Reflect the unknown channels of the wall in the populations of a stream.

        The method accepts and ignores the arguments that the no-slip wall reads
        (density, weights, wall velocity). A stationary specular wall needs none of
        them.

        Args:
            dist: Populations after the stream, shape ``(B, Q, *grid)``.
            **_unused: Ignored.

        Returns:
            A new tensor of the shape of ``dist``, with the unknown channels reflected.
        """
        out = dist.clone()
        for take in self.takes:
            taken = _cell_at(dist[:, take.source], (0, *take.offset))
            out[:, take.into] = torch.where(take.where, taken, out[:, take.into])
        return out
