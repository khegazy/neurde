# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The rollout I/O of a run: the file formats, the readers and the writers.

The package re-exports the ADIOS2 step writer, the rollout file readers and writers,
the filter registration of ``hdf5plugin`` and the async queue sizing function. The
recorder and the recording backends need the solver, so they sit above it in the layer
table and have to be imported from their modules. The dataset layout in
``neurde.io.dataset`` and the SEG-Y reader in ``neurde.io.segy`` have their own import
paths.
"""

from neurde.config.common.rollout_backends import (
    PersistentRolloutBackend,
    RolloutBackendOrAuto,
)
from neurde.io.common import queue_depth_from_item_bytes
from neurde.io.rollout.backends.adios2 import Adios2StepWriter
from neurde.io.rollout.backends.hdf5.plugin_compat import (
    register_hdf5plugin_filters,
    require_hdf5plugin,
)
from neurde.io.rollout.read.file import infer_rollout_read_backend, open_rollout_file
from neurde.io.rollout.write import write_grouped_rollout_file

__all__ = [
    "Adios2StepWriter",
    "PersistentRolloutBackend",
    "RolloutBackendOrAuto",
    "infer_rollout_read_backend",
    "open_rollout_file",
    "queue_depth_from_item_bytes",
    "register_hdf5plugin_filters",
    "require_hdf5plugin",
    "write_grouped_rollout_file",
]
