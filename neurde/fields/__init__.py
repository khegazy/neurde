# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The live carrier of a run's physics and the layouts of its tensors.

``Fields`` is the carrier that every solver hook takes and changes in place. It has
three lifetimes, and ``Fields`` and ``docs/kinetic-theory/fields.qmd`` give the rules of
each. ``recording`` holds the snapshot that a run hands to its writers. ``axes`` holds
the ``(B, C, T, *spatial)`` layout of a stacked rollout. ``variables`` holds the schema
that every assign is validated against: what each name can hold, its unit and who
declares it.
"""

from neurde.fields.axes import RolloutAxes
from neurde.fields.carrier import Fields, FieldValue, PartitionView, Signature
from neurde.fields.constants import FIELD_PARTITIONS, FieldPartition

__all__ = [
    "FIELD_PARTITIONS",
    "FieldPartition",
    "FieldValue",
    "Fields",
    "PartitionView",
    "RolloutAxes",
    "Signature",
]
