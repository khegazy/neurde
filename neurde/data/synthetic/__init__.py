# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
On-the-fly synthetic equilibrium datasets for learned closure pretraining.

The package offers ``SyntheticEquilibriumDataset`` and
``SyntheticEquilibriumStreamDataset``. They draw states and pair them with numeric
equilibrium targets. The package also offers ``export_synthetic_equilibrium`` and
``export_synthetic_panel``, which write the samples to a rollout file.
"""

from .dataset import SyntheticEquilibriumDataset
from .export import export_synthetic_equilibrium, export_synthetic_panel
from .streaming import SyntheticEquilibriumStreamDataset

__all__ = [
    "SyntheticEquilibriumDataset",
    "SyntheticEquilibriumStreamDataset",
    "export_synthetic_equilibrium",
    "export_synthetic_panel",
]
