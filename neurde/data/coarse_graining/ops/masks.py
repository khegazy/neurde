# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Coarsen the boolean masks of the fine grid, and their history, to the coarse grid.

The geometry of a rollout (``geometry/masks``, the overlay masks, the mask of a mesh
obstacle) is a set of ``uint8`` masks of the fine grid. A block mean would give a
fraction, and a mask holds 0 or 1, so a mask takes the block maximum: a coarse cell is
flagged when any of its fine cells is. That keeps a wall that is one fine cell thick, and
keeps the invariants of ``RecordingGeometry`` (``blanked`` inside ``solid``, ``fluid`` the
complement of ``solid``). The ``fluid`` mask takes the block minimum, which is the
complement of the block maximum of ``solid``: a coarse cell is fluid only when all its
fine cells are.

An obstacle that moves leaves ``geometry/history``: the fine time slot of each change
and the masks from it on. A coarse frame shows the fine frame that its window picks
(``window_frame``), so a change is seen by the first coarse frame whose picked frame is
at or after it.

It is separate from ``box.py`` because ``box.py`` holds block means and this holds block
extrema. Both store backends call it.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from neurde.config.task_models import TimeMethod
from neurde.data.coarse_graining.ops.box import window_frame
from neurde.io.rollout.contract import GEOMETRY_DISK_GROUP
from neurde.utils.blocks import block_mean

FLUID_MASK_PATH = f"{GEOMETRY_DISK_GROUP}/masks/fluid"
"""The mask that a coarse cell keeps only when all its fine cells are fluid."""


def coarsen_mask(
    name: str,
    mask: np.ndarray,
    spatial_factors: Sequence[int],
    targets_spatial: Sequence[int],
) -> np.ndarray:
    """
    Coarsen a spatial mask of the fine grid by its block extremum.

    Args:
        name: Path of the mask in the rollout file. ``geometry/masks/fluid`` takes the
            block minimum, and any other mask the block maximum.
        mask: The mask, with one axis for each spatial axis and no other.
        spatial_factors: Block size along each spatial axis.
        targets_spatial: Number of coarse cells along each spatial axis.

    Returns:
        The coarse mask, with the dtype of *mask*.
    """
    reduction = np.min if name == FLUID_MASK_PATH else np.max
    blocks = dict(enumerate(spatial_factors))
    coarse = np.asarray(block_mean(mask, blocks, reduction).compute())
    trimmed = coarse[tuple(slice(0, target) for target in targets_spatial)]
    return trimmed.astype(mask.dtype)


def coarse_history_entries(
    slots: np.ndarray,
    *,
    temporal_factor: int,
    time_method: TimeMethod,
    n_frames: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Map the changes of the geometry from fine time slots to coarse ones.

    A change at fine slot ``s`` first shows in the coarse frame ``k`` whose picked fine
    frame ``k * temporal_factor + window_frame(...)`` is at or after ``s``. Changes
    that land on one coarse frame collapse into the last of them, which is the
    geometry that frame shows. A change after the last coarse frame is dropped.

    Args:
        slots: The fine time slot of each change, ascending.
        temporal_factor: Fine steps in each coarse frame.
        time_method: Which frame of its window a coarse frame shows.
        n_frames: Number of coarse frames.

    Returns:
        The positions in *slots* that the coarse history keeps, and their coarse
        slots.
    """
    factor = max(1, temporal_factor)
    first = window_frame(factor, time_method)
    coarse = np.maximum(-(-(np.asarray(slots, dtype=np.int64) - first) // factor), 0)
    keep = np.flatnonzero(coarse < n_frames)
    if keep.size == 0:
        return keep, coarse[keep]
    last_of_each = np.append(coarse[keep][1:] != coarse[keep][:-1], True)
    keep = keep[last_of_each]
    return keep, coarse[keep]
