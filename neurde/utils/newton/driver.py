# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The host loop of a per-cell iteration that runs in chunks.

The loop is the same whatever the iteration solves. The solve for the maximum-entropy
multipliers and the solve for the ELBM path length both call this loop, and neither owns
it. It does what a Newton solve over a grid does around its compiled body.

A chunk is a few iterations of every cell still iterating, with no device read. The loop
reads once after each chunk, which is a sync. It stops when every cell is done. Once
most cells are done, it sets the finished ones aside and goes on with the others alone.
The iterations of a cell depend on no other cell, so the answer is the same. The caller
supplies what the iteration is, what finished means and what the host keeps count of
between chunks. They come in as the *chunk* and *settle* functions.
"""

from __future__ import annotations

from collections.abc import Callable

import torch

type Cells = tuple[torch.Tensor, ...]
"""Tensors whose first axis is the cell: the state a chunk advances, or what it reads."""

CHUNK = 2
"""
The Newton iterations that a solve runs between reads of whether it is done.

The device is read once per chunk, which is a sync, where each iteration alone would be
one. A warm-started cell needs one or two iterations.
"""

COMPACT_FRACTION = 0.5
"""
The fraction of unfinished cells below which a solve drops finished cells.

The solve goes on with the rest.

A chunk costs per cell it iterates, finished or not, because a frozen cell is still
computed. On a cylinder or a scramjet, three cells in five are done after one iteration
and 98 in 100 after three. So a solve that never drops them iterates 2.5 to 3.7 times
the cells it needs. This is measured on the maximum-entropy solve, and the entropy root
takes the same value.
"""

COMPACT_MIN_CELLS = 16384
"""
The cell count below which a solve drops no more cells.

Below it a chunk costs what its launches and its device read cost, not what its cells
do. On the maximum-entropy solve of the cylinder a chunk takes 0.59 ms at 2.5k cells,
0.62 ms at 15k and 1.56 ms at 150k.
"""


def run_chunks[Read](
    chunk: Callable[[Cells, Cells, bool], tuple[Cells, Read]],
    settle: Callable[[Cells, Cells, Read, bool, int], tuple[Cells, int, bool]],
    state: Cells,
    inputs: Cells,
    *,
    n_cells: int,
    passes: int,
    active_of: Callable[[Cells], torch.Tensor],
    unfinished: int | None = None,
    compact_min_cells: int = COMPACT_MIN_CELLS,
    compact_fraction: float = COMPACT_FRACTION,
) -> Cells:
    """
    Advance a state by at most *passes* chunks and return it, for every cell.

    ``chunk(state, inputs, single)`` runs one chunk with no device read. It returns the
    new state and what the host reads of it. *single* marks a pass that runs one
    iteration where the others run a chunk. It is true on every pass before the first
    drop of cells, in a solve of at least ``compact_min_cells`` cells. A warm start
    leaves most cells done after one iteration, and a second iteration would be computed
    for all of them.

    ``settle(state, inputs, read, single, n_active)`` is the host's side of the pass. It
    makes the one device read and keeps the counts. It also does whatever else follows
    from the read, such as a retry of the cells that a step did not help. It returns
    ``(state, unfinished, finished)``, the number of cells still to iterate and whether
    the solve is over.

    Args:
        chunk: Function that runs one chunk and returns the new state and the read for
            the host.
        settle: Function for the host's side of a pass. It returns the state, the number
            of unfinished cells and whether the solve is over.
        state: The tensors that the chunks advance. Their first axis is the cell.
        inputs: What a chunk reads of each cell. They follow the cells that stay.
        n_cells: The number of cells in *state*.
        passes: The most chunks to run.
        active_of: Function that returns the boolean mask, one entry for each cell, of
            the cells to go on with.
        unfinished: The number of cells that have yet to iterate, when the caller
            already knows it. The loop then sets the cells that are done at the start
            aside before the first chunk. It returns *state* at once when the value is
            0.
        compact_min_cells: The cell count below which the loop drops no more cells.
            Default ``COMPACT_MIN_CELLS``.
        compact_fraction: The loop drops cells once fewer than this fraction of the
            cells it iterates is unfinished. Default ``COMPACT_FRACTION``.

    Returns:
        The state of every cell, with the cells that were set aside put back.
    """
    n_active = n_cells
    places: torch.Tensor | None = None
    whole: Cells | None = None

    def set_aside(state: Cells, inputs: Cells) -> tuple[Cells, Cells]:
        nonlocal n_active, places, whole
        if places is None:
            whole = state
        else:
            assert whole is not None
            whole = tuple(
                kept.index_copy(0, places, now)
                for kept, now in zip(whole, state, strict=True)
            )
        local = active_of(state).nonzero().squeeze(1)
        places = local if places is None else places[local]
        n_active = places.numel()
        return (
            tuple(kept[places] for kept in whole),
            tuple(read[local] for read in inputs),
        )

    def worth(unfinished: int) -> bool:
        return (
            n_active >= compact_min_cells and unfinished < compact_fraction * n_active
        )

    if unfinished is not None:
        if unfinished == 0:
            return state
        if worth(unfinished):
            state, inputs = set_aside(state, inputs)

    for _ in range(passes):
        single = places is None and n_active >= compact_min_cells
        state, read = chunk(state, inputs, single)
        state, unfinished, finished = settle(state, inputs, read, single, n_active)
        if finished:
            break
        if worth(unfinished):
            state, inputs = set_aside(state, inputs)

    if places is not None:
        assert whole is not None
        state = tuple(
            kept.index_copy(0, places, now)
            for kept, now in zip(whole, state, strict=True)
        )
    return state
