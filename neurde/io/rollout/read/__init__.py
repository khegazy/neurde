# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The read API of the grouped and paired rollout files.

The package exports the grouped and paired readers and the file opener. It exports the
handle of a BP rollout in memory, the path and inventory helpers and the BP stream
helpers. It also exports the reference attributes and the loaders of observable series.
"""

from neurde.config.common.rollout_backends import RolloutBackendOrAuto
from neurde.io.rollout.read.bp import (
    extract_slab_from_bp_payload,
    extract_vector_slab_from_bp_payload,
    open_bp_stream,
    read_bp_attributes,
    read_bp_step,
    stack_bp_steps,
)
from neurde.io.rollout.read.file import (
    ArrayDataset,
    InMemoryRolloutFile,
    infer_rollout_read_backend,
    open_rollout_file,
)
from neurde.io.rollout.read.grouped import GroupedRolloutMeta, GroupedRolloutReader
from neurde.io.rollout.read.inventory import FieldInventory
from neurde.io.rollout.read.paired import PairedRolloutMeta, PairedRolloutReader
from neurde.io.rollout.read.paths import (
    RolloutHandle,
    discover_field_inventory,
    discover_field_inventory_from_paths,
    grouped_dataset_path,
    infer_layout_profile,
    list_mesoscopic_scalar_keys,
    list_observable_keys,
    list_observable_keys_from_paths,
    observable_dataset_path,
)
from neurde.io.rollout.read.reference import (
    REFERENCE_ATTR_KEYS,
    ReferenceAttrs,
    parse_reference_attrs,
)
from neurde.io.rollout.read.series import (
    load_observable_at_time_index,
    load_observable_series,
    observable_time_axis,
)

__all__ = [
    "ArrayDataset",
    "FieldInventory",
    "GroupedRolloutMeta",
    "GroupedRolloutReader",
    "InMemoryRolloutFile",
    "PairedRolloutMeta",
    "PairedRolloutReader",
    "RolloutHandle",
    "discover_field_inventory",
    "discover_field_inventory_from_paths",
    "extract_slab_from_bp_payload",
    "extract_vector_slab_from_bp_payload",
    "RolloutBackendOrAuto",
    "grouped_dataset_path",
    "infer_layout_profile",
    "infer_rollout_read_backend",
    "list_mesoscopic_scalar_keys",
    "list_observable_keys",
    "list_observable_keys_from_paths",
    "load_observable_at_time_index",
    "load_observable_series",
    "observable_dataset_path",
    "observable_time_axis",
    "open_bp_stream",
    "open_rollout_file",
    "read_bp_attributes",
    "read_bp_step",
    "REFERENCE_ATTR_KEYS",
    "ReferenceAttrs",
    "parse_reference_attrs",
    "stack_bp_steps",
]
