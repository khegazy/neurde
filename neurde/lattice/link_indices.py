# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The table of the cell that each link of each cell reaches on a grid.

The function wraps periodic axes and clamps open ones. The LBM stream and the surrogate
solver both import it, and neither family may import the other. It sits in the lattice
layer beside `dd_indices.py`, which builds the halo-padded variant.
"""

from __future__ import annotations

from collections.abc import Sequence
from collections.abc import Set as AbstractSet

import torch

from neurde.utils.tensor import apply_axis_periodicity


def shifted_cell_indices(
    grid: Sequence[int],
    links: torch.Tensor,
    *,
    sign: int,
    periodic_axes: AbstractSet[int] | None,
    steps: torch.Tensor | None = None,
) -> tuple[torch.Tensor, ...]:
    """
    Return, per axis, the cell that each link of each cell reaches.

    The result is ``D`` tables of shape ``(1, Q, *grid)``. Each holds the cell
    ``x + sign * s * e_q``. Here ``e_q`` is the integer link in *links* and ``s`` is
    the number of steps that the links of a cell take. The steps have shape
    ``(1, 1, *grid)`` for whole cells or ``(1, Q, *grid)`` for a number of cells that
    each link has. `None` means one step, the links of the lattice.

    Axes in *periodic_axes* wrap. The other axes clamp to their face, so that opposite
    open boundaries are never mixed. `None` makes every axis periodic.

    Args:
        grid: The number of cells along each axis.
        links: The integer links, shape ``(Q, D)``.
        sign: ``-1`` gives the cell ``x - s e_q``. ``+1`` gives the cell ``x + s e_q``.
        periodic_axes: The axes that wrap. `None` wraps every axis.
        steps: The steps that a cell's links take. `None` is one step.

    Returns:
        A tuple of ``D`` tensors, one per axis, each of shape ``(1, Q, *grid)``.

    Raises:
        ValueError: If the dimension of the links differs from the number of axes of
            the grid.
    """
    D = len(grid)
    if links.shape[1] != D:
        raise ValueError(
            f"the velocity set is {links.shape[1]}-D but the grid {tuple(grid)} is "
            f"{D}-D; they must agree"
        )
    coords = torch.stack(
        torch.meshgrid(
            *[torch.arange(n, device=links.device) for n in grid], indexing="ij"
        ),
        dim=0,
    ).unsqueeze(-1)
    # (D, *grid, 1) + (D, *[1]*D, Q): a cell whose links are n cells long reaches n
    # lattice vectors away.
    displacement = links.transpose(0, 1).long().view(D, *[1] * D, -1)
    if steps is not None:
        displacement = steps.to(links.device).movedim(1, -1) * displacement
    reached = coords + sign * displacement
    axes = [
        apply_axis_periodicity(
            reached[d], grid[d], periodic=periodic_axes is None or d in periodic_axes
        )
        for d in range(D)
    ]
    return tuple(torch.stack(axes, dim=0).movedim(-1, 1).unsqueeze(1))
