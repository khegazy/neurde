# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Coarse-grain a simulation dataset with a box filter or a spectral cutoff.

The package offers ``coarse_grain_data``. It reads a rollout file of any spatial rank
and coarsens it in space and in time. It writes the coarse rollout in HDF5 or ADIOS2
format. It never box-averages the vorticity. It recomputes the vorticity from the coarse
velocity.
"""

from neurde.data.coarse_graining.pipeline import coarse_grain_data

__all__ = ["coarse_grain_data"]
