# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The coarsening operators of the coarse-graining app.

The package offers the box and spectral-cutoff filters, the dispatcher that picks one
for a time window, the block-size helpers, the mask coarsening, and the vorticity
recompute.
"""

from neurde.data.coarse_graining.ops.apply import coarsen_window
from neurde.data.coarse_graining.ops.box import (
    box_coarsen,
    coarse_time_windows,
    reduce_time_array,
    spatial_block_factors,
)
from neurde.data.coarse_graining.ops.masks import coarsen_mask
from neurde.data.coarse_graining.ops.spectral import spectral_cutoff_coarsen
from neurde.data.coarse_graining.ops.vorticity import (
    compute_vorticity_slab,
    select_vorticity_method,
)

__all__ = [
    "box_coarsen",
    "coarse_time_windows",
    "coarsen_mask",
    "coarsen_window",
    "compute_vorticity_slab",
    "reduce_time_array",
    "select_vorticity_method",
    "spatial_block_factors",
    "spectral_cutoff_coarsen",
]
