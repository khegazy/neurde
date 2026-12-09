# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
How far each link goes in a step, and where a link leaves its medium.

`MediumLinks` holds the scale and the regions of a medium, and `line_room` bounds a link
by the interfaces and the open faces. The physics builds them and gives them to the
stream (`StandardStream`). The acoustic physics imports them too. They sit beside
`neurde.grid.link_frame` and not in it. The frame is a fact of the grid that every
kernel reads. These links serve only the stream. They are in the grid package, below
the physics, so that the physics and the stream both import them.

A stream on the lattice's own links moves every population one lattice step. Where the
sound speed changes from cell to cell [@Xia2022], a cell's links are the lattice's
links scaled by ``n(x)`` (`neurde.grid.link_frame`). A link then covers a whole number of
cells and a fraction of one. Where the sound speed or the density jumps, there is an
interface. A link that crosses an interface leaves its cell's medium. The stream
interpolates a fraction of a cell only from cells that lie before the interface
(`MediumLinks.reach`). The physics scatters what crosses it.

The medium is a field over the grid in any dimension: ``n(x)`` and the region each cell
is in. Everything is measured along a link's own line of cells, ``x - s e_i``. Here
``x`` is the position of a cell, ``e_i`` is link ``i`` of the lattice and ``s`` counts
whole steps. That is the line the stream interpolates along, so no axis is special.

The physics builds the medium's links from its layers or its field. It gives them to the
stream (`StandardStream.link_geometry`). A stream with none moves every population one
lattice step.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import torch

from neurde.constants import LINK_SCALE_INTEGER_TOLERANCE
from neurde.utils.tensor import apply_axis_periodicity

if TYPE_CHECKING:
    from torch import Tensor

UNBOUNDED_REACH = 2**30
"""
The room of a link that nothing stops (no interface, no open face).

It is farther than any stencil.
"""


def line_room(
    links: Tensor,
    grid: tuple[int, ...],
    periodic_axes: frozenset[int] | None,
    interface_reach: Tensor | None,
) -> tuple[Tensor, Tensor] | None:
    """
    Count the whole steps each link can go before it meets a limit.

    The limit is an interface (*interface_reach*, `MediumLinks.reach`) or an open face,
    where the link leaves the domain. An open face is an axis that is not in
    *periodic_axes*. The steps are counted ``(behind, ahead)`` of each cell. The ahead
    count of a link is the behind count of the opposite link.

    Args:
        links: The lattice vectors, shape ``(Q, D)``, integers.
        grid: The cells per axis.
        periodic_axes: The axes that wrap. None means all of them wrap.
        interface_reach: The farthest step along each link that stays in the cell's
            region, shape ``(1, Q, *grid)``. None when the medium has no interface.

    Returns:
        The pair ``(behind, ahead)`` of integer tensors, each of shape
        ``(1, Q, *grid)``. None where nothing stops any link.
    """
    links = links.long()
    device = links.device
    behind = interface_reach
    shape = (1, links.shape[0], *grid)
    for axis, length in enumerate(grid):
        if periodic_axes is None or axis in periodic_axes:
            continue
        along = [1] * len(grid)
        along[axis] = length
        cell = torch.arange(length, device=device).reshape(1, 1, *along)
        direction = links[:, axis].reshape(1, -1, *[1] * len(grid))
        open_behind = torch.where(
            direction > 0,
            cell,
            torch.where(direction < 0, length - 1 - cell, UNBOUNDED_REACH),
        ).expand(shape)
        behind = open_behind if behind is None else torch.minimum(behind, open_behind)
    if behind is None:
        return None
    opposite = torch.argmax(
        (links[:, None, :] == -links[None, :, :]).all(dim=-1).long(), dim=1
    )
    return behind, behind[:, opposite]


@dataclass(frozen=True, slots=True, eq=False)
class MediumLinks:
    """
    The links of a medium: their length in each cell and the regions it is made of.

    Args:
        scale: ``n(x) = c(x) / c_s``, the sound speed in lattice sound speeds, shape
            ``(1, 1, *grid)``. A wave crosses ``n`` links per step [@Xia2022, Eq. 7].
            The frame of the context holds the same tensor for the kernels that convert
            a velocity by it.
        region: The region each cell is in, integers of shape ``(1, 1, *grid)``. The
            medium changes at an interface, where the density or the sound speed jumps.
            It does not change where it varies smoothly.
        midpoint_degree: The degree of the interpolation that samples ``n`` between
            nodes at a link's midpoint (`split`). The value 1 is linear. The value 3 is
            cubic Lagrange on four nodes of the cell's own region.
    """

    scale: Tensor
    region: Tensor
    midpoint_degree: Literal[1, 3]

    @property
    def has_interfaces(self) -> bool:
        """Whether the sound speed or the density jumps somewhere on the grid."""
        return bool(self.region.max() != self.region.min())

    def cells_back(
        self, links: Tensor, steps: Tensor | int, periodic_axes: frozenset[int] | None
    ) -> Tensor:
        """
        Index the cell that lies some whole steps back along each link, from each cell.

        A wrapped axis continues around. An open axis holds its end cell.

        Args:
            links: The lattice vectors, shape ``(Q, D)``, integers.
            steps: The number of whole steps back. One number, or a tensor with one
                entry per link and cell that broadcasts against ``(1, Q, *grid)``.
            periodic_axes: The axes that wrap. None means all of them wrap.

        Returns:
            The index of the cell into the flattened grid, integers of shape
            ``(1, Q, *grid)``.
        """
        grid = tuple(self.scale.shape[2:])
        rank = len(grid)
        position = torch.zeros(
            (1, links.shape[0], *grid), dtype=torch.long, device=links.device
        )
        for axis, extent in enumerate(grid):
            shape = [1] * (2 + rank)
            shape[2 + axis] = extent
            coordinate = torch.arange(extent, device=links.device).reshape(shape)
            shift = links[:, axis].reshape(1, -1, *[1] * rank)
            index = apply_axis_periodicity(
                coordinate - shift * steps,
                extent,
                periodic=periodic_axes is None or axis in periodic_axes,
            )
            position = position * extent + index
        return position

    def reach(
        self, links: Tensor, periodic_axes: frozenset[int] | None
    ) -> Tensor | None:
        """
        Return the farthest whole step along each link inside the cell's own region.

        The count is from each cell. It is the number of cells before the interface that
        a link crosses, and `UNBOUNDED_REACH` where the link crosses none. The interface
        lies half a cell past the last cell.

        The run of cells that stay in a cell's region is found by doubling. ``same[m]``
        says that the ``2^m`` cells back along the link are all in the cell's region. It
        is built from ``same[m - 1]`` at the cell and ``2^(m - 1)`` cells back. So the
        run is read off in ``log2`` of the longest axis passes over the grid, not one
        pass per cell of it.

        Args:
            links: The lattice vectors, shape ``(Q, D)``.
            periodic_axes: The axes that wrap. None means all of them wrap.

        Returns:
            Integers of shape ``(1, Q, *grid)``. None where the medium has no interface.
        """
        if not self.has_interfaces:
            return None
        links = links.long().to(self.region.device)
        grid = tuple(self.region.shape[2:])
        longest = max(grid)
        planes = torch.arange(links.shape[0], device=links.device).reshape(
            1, -1, *[1] * len(grid)
        ) * math.prod(grid)
        region = self.region.reshape(-1)
        same = [region[self.cells_back(links, 1, periodic_axes)] == self.region]
        span = 1
        while span < longest:
            previous = same[-1]
            later = previous.reshape(-1)[
                planes + self.cells_back(links, span, periodic_axes)
            ]
            same.append(previous & later)
            span *= 2
        run = torch.zeros_like(same[0], dtype=torch.long)
        for level in reversed(range(len(same))):
            extends = same[level].reshape(-1)[
                planes + self.cells_back(links, run, periodic_axes)
            ]
            run = torch.where(extends, run + 2**level, run)
        return torch.where(run < longest, run, torch.full_like(run, UNBOUNDED_REACH))

    def split(self, links: Tensor) -> tuple[Tensor, Tensor]:
        """
        Split the distance each link covers in a step into whole cells and a fraction.

        A population that arrives at ``x`` along ``e_i`` was carried at ``n`` cells per
        step along its path. So it departed ``n`` at the path's midpoint back,
        ``n(x - n(x) e_i / 2)``. This is the midpoint rule of ``dx/dt = n(x) e_i``,
        second order in the gradient. In a uniform region it gives the cell's own ``n``.
        Across a ramp from ``n_1`` to ``n_2``, the cell's own ``n`` is only first order.
        It puts a wave half the contrast, ``(n_2 - n_1) / 2`` cells, ahead of its rays,
        whatever the ramp's width.

        The method samples ``n`` between the nodes ``x - s e_i`` of the link's own line,
        whatever the dimension and the direction of the gradient. The sample is linear,
        exact on a linear field. With `midpoint_degree` 3 the sample is cubic Lagrange,
        exact on a field that is a cubic along the line. The sample and its stencil stay
        in the cell's own region, the cells before the interface that the link meets
        (`line_room`). The midpoint is held to the last cell. The cubic takes the four
        nodes around the midpoint, shifted to lie in those cells. It is one-sided near
        the interface, which a cubic still reproduces. A region of fewer than four cells
        along the line takes the linear sample.

        The grid's ends hold their end cell, on a wrapped axis too. A medium whose ``n``
        differs across the seam of a periodic axis has an interface there, which the
        regions state. A sample that wrapped would average the two media. A cubic that
        reaches an end reads the held cell, so it is exact only a cell or two away from
        it.

        A distance within `LINK_SCALE_INTEGER_TOLERANCE` of a whole number is that
        number. An authored ``2`` arrives as 2.0000000000000004. A distance further away
        has a fraction, which the stream's kernel interpolates.

        Args:
            links: The lattice vectors, shape ``(Q, D)``.

        Returns:
            The pair ``(steps, fraction)`` for each link of each cell, each of shape
            ``(1, Q, *grid)``. The steps are the whole cells the link crosses, as
            integers. The fraction is the part of a cell more, from 0 up to but
            excluding 1.
        """
        scale = self.scale
        links = links.long().to(scale.device)
        grid = tuple(scale.shape[2:])
        distance = (0.5 * scale).expand(1, links.shape[0], *grid)
        room = line_room(links, grid, None, self.reach(links, frozenset()))
        behind, ahead = (
            (torch.full_like(distance, UNBOUNDED_REACH, dtype=torch.long),) * 2
            if room is None
            else room
        )
        midpoint = torch.minimum(distance, behind.to(distance.dtype))
        below = midpoint.floor().long()
        nodes = scale.reshape(-1)

        def node(steps: Tensor) -> Tensor:
            return nodes[self.cells_back(links, steps, frozenset())]

        start = node(below)
        travelled = start + (midpoint - below) * (node(below + 1) - start)
        if self.midpoint_degree == 3:
            base = torch.minimum(torch.maximum(below - 1, -ahead), behind - 3)
            t = midpoint - base
            values = [node(base + offset) for offset in range(4)]
            cubic = (
                -(t - 1) * (t - 2) * (t - 3) / 6 * values[0]
                + t * (t - 2) * (t - 3) / 2 * values[1]
                - t * (t - 1) * (t - 3) / 2 * values[2]
                + t * (t - 1) * (t - 2) / 6 * values[3]
            )
            travelled = torch.where(behind + ahead >= 3, cubic, travelled)
        rounded = travelled.round()
        whole = (travelled - rounded).abs() <= LINK_SCALE_INTEGER_TOLERANCE * travelled
        steps = torch.where(whole, rounded, travelled.floor())
        return steps.long(), torch.where(
            whole, torch.zeros_like(travelled), travelled - steps
        )
