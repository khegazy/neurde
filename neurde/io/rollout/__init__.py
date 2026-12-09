# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The read and write API of rollout files, in HDF5 or ADIOS2 BP.

The package exports the writer protocols and the writer factories, the layout helpers
and disk paths, the readers and the marginal statistics. The backends live in
`backends/` and the readers live in `read/`.
"""

from __future__ import annotations

from neurde.config.common.rollout_backends import (
    PersistentRolloutBackend,
    RolloutBackendOrAuto,
)
from neurde.io.rollout.attrs import LAYOUT_PROFILE_ATTR
from neurde.io.rollout.backends.protocol import (
    GroupedRolloutWriter,
    PairedForecastWriter,
)
from neurde.io.rollout.layout import (
    LAYOUT_PROFILES,
    PAIRED_SIDES,
    TIME_DISK_GROUP,
    TIME_DISK_PATHS,
    TIME_KEYS,
    discretization_for_rollout_export,
    grouped_disk_path,
    paired_disk_path,
    stack_field_time_series,
    time_disk_path,
)
from neurde.io.rollout.marginals import compute_rollout_marginal_stats
from neurde.io.rollout.read import (
    FieldInventory,
    GroupedRolloutMeta,
    GroupedRolloutReader,
    InMemoryRolloutFile,
    PairedRolloutMeta,
    PairedRolloutReader,
    grouped_dataset_path,
    infer_layout_profile,
    infer_rollout_read_backend,
    load_observable_series,
    observable_dataset_path,
    open_rollout_file,
)
from neurde.io.rollout.write import (
    forecast_output_filename,
    get_grouped_rollout_writer,
    get_paired_forecast_writer,
    infer_rollout_write_backend,
    resolve_rollout_write_backend,
    write_forecast_diagnostics,
    write_grouped_rollout_file,
    write_paired_forecast_file,
)

__all__ = [
    "FieldInventory",
    "GroupedRolloutMeta",
    "GroupedRolloutReader",
    "GroupedRolloutWriter",
    "InMemoryRolloutFile",
    "LAYOUT_PROFILE_ATTR",
    "LAYOUT_PROFILES",
    "PAIRED_SIDES",
    "TIME_DISK_GROUP",
    "TIME_DISK_PATHS",
    "TIME_KEYS",
    "PairedForecastWriter",
    "PairedRolloutMeta",
    "PairedRolloutReader",
    "RolloutBackendOrAuto",
    "PersistentRolloutBackend",
    "infer_layout_profile",
    "infer_rollout_read_backend",
    "compute_rollout_marginal_stats",
    "discretization_for_rollout_export",
    "forecast_output_filename",
    "get_grouped_rollout_writer",
    "get_paired_forecast_writer",
    "grouped_disk_path",
    "grouped_dataset_path",
    "infer_rollout_write_backend",
    "paired_disk_path",
    "stack_field_time_series",
    "time_disk_path",
    "load_observable_series",
    "observable_dataset_path",
    "open_rollout_file",
    "resolve_rollout_write_backend",
    "write_forecast_diagnostics",
    "write_grouped_rollout_file",
    "write_paired_forecast_file",
]
