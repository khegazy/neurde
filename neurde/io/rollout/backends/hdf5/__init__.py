# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The HDF5 writers of the rollout files and the helpers for their compression.

The package exports the bulk writers of grouped rollouts and paired forecasts, the
``hdf5plugin`` filter registration and the compression keyword arguments of ``h5py``.
The recording backend and the background slice writer need the solver. Import them from
``writer`` and ``async_writer``.
"""

from neurde.io.rollout.backends.hdf5.compression import (
    h5py_dataset_compression_kwargs,
)
from neurde.io.rollout.backends.hdf5.grouped import (
    Hdf5GroupedRolloutWriter,
    write_grouped_rollout,
)
from neurde.io.rollout.backends.hdf5.paired import (
    Hdf5PairedForecastWriter,
)
from neurde.io.rollout.backends.hdf5.plugin_compat import (
    register_hdf5plugin_filters,
    require_hdf5plugin,
)

__all__ = [
    "Hdf5GroupedRolloutWriter",
    "Hdf5PairedForecastWriter",
    "h5py_dataset_compression_kwargs",
    "register_hdf5plugin_filters",
    "require_hdf5plugin",
    "write_grouped_rollout",
]
