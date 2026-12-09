# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The forcing laws of a run, the config models of its terms and how to add a law.

A forcing law adds momentum or energy to the flow. A plugin registers one with
``register_forcing`` and its config model with ``FORCING_CONFIGS``.

``neurde.public`` lists the names. Each one imports from this module, and the module that
defines it is free to move.
"""

from __future__ import annotations

from neurde.config.common.sources import MultipoleSourceConfig
from neurde.config.components.forcing import (
    FORCING_CONFIGS,
    LEAF_FORCING_CONFIGS,
    CenteredForcingTermConfig,
    ConstantForcingTermConfig,
    DarcyForchheimerForcingTermConfig,
    ForcingTermConfig,
    ForcingTermConfigBase,
    LeafForcingTerm,
    LeafForcingTermConfig,
    LinearForcingTermConfig,
    MultipoleSourcesForcingTermConfig,
    RandomModesForcingTermConfig,
    SumForcingTermConfig,
    UniformEnergyForcingTermConfig,
)
from neurde.forcing import forcing_law_class
from neurde.forcing.law import ForcingLaw
from neurde.forcing.registry import (
    FORCING_REGISTRY,
    list_forcing_types,
    register_forcing,
)

__all__ = [
    "CenteredForcingTermConfig",
    "ConstantForcingTermConfig",
    "DarcyForchheimerForcingTermConfig",
    "FORCING_CONFIGS",
    "FORCING_REGISTRY",
    "ForcingLaw",
    "ForcingTermConfig",
    "ForcingTermConfigBase",
    "LEAF_FORCING_CONFIGS",
    "LeafForcingTerm",
    "LeafForcingTermConfig",
    "LinearForcingTermConfig",
    "MultipoleSourceConfig",
    "MultipoleSourcesForcingTermConfig",
    "RandomModesForcingTermConfig",
    "SumForcingTermConfig",
    "UniformEnergyForcingTermConfig",
    "forcing_law_class",
    "list_forcing_types",
    "register_forcing",
]
