# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The store backends of the coarse-graining app.

The package offers ``run_hdf5_backend`` and ``run_adios2_backend``. Each writes the
coarsened rollout in its own file format.
"""

from neurde.data.coarse_graining.store.adios2 import run_adios2_backend
from neurde.data.coarse_graining.store.hdf5 import run_hdf5_backend

__all__ = ["run_adios2_backend", "run_hdf5_backend"]
