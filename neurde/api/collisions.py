# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The collision of the lattice solver, its stabilizers and how to add one.

A collision relaxes the populations toward the equilibrium. A plugin registers one with
``register_collision`` and a stabilizer with ``register_stabilizer``.

``neurde.public`` lists the names. Each one imports from this module, and the module that
defines it is free to move.
"""

from __future__ import annotations

from neurde.config.common.collision import (
    COLLISION_CONFIGS,
    BGKCollision,
    CollisionConfig,
    CollisionConfigBase,
    EntropicBGKCollision,
    KBCCollision,
    MRTBasis,
    MRTCollision,
)
from neurde.config.components.learned_collision import LearnedCollisionConfig
from neurde.config.components.stabilizer import (
    NUMERIC_STABILIZER_CONFIGS,
    STABILIZER_CONFIGS,
    BGKStabilizerConfig,
    CNNStabilizerConfig,
    DEQSolverConfig,
    DEQStabilizerConfig,
    EntropicStabilizerConfig,
    EntropyLimiterStabilizerConfig,
    EntropyRootDEQStabilizerConfig,
    FilterConfig,
    KBCStabilizerConfig,
    MLPStabilizerConfig,
    NativeDEQStabilizerConfig,
    NumericStabilizer,
    NumericStabilizerConfig,
    PaperEntropyRootDEQStabilizerConfig,
    PiecewiseStabilizerConfig,
    StabilizerConfig,
    StabilizerConfigBase,
    SwinStabilizerConfig,
    UNetStabilizerConfig,
    ViTStabilizerConfig,
)
from neurde.solver.lbm.collide_step import CollideStep
from neurde.solver.lbm.collisions.common.base_collision import BaseCollision
from neurde.solver.lbm.collisions.common.base_stabilizer import (
    BaseStabilizer,
    LearnedStabilizer,
)
from neurde.solver.lbm.collisions.common.collision_registry import (
    COLLISION_REGISTRY,
    list_collision_types,
    register_collision,
)
from neurde.solver.lbm.collisions.common.stabilizer_registry import (
    STABILIZER_REGISTRY,
    list_stabilizer_types,
    register_stabilizer,
)

__all__ = [
    "BGKCollision",
    "BGKStabilizerConfig",
    "BaseCollision",
    "BaseStabilizer",
    "CNNStabilizerConfig",
    "COLLISION_CONFIGS",
    "COLLISION_REGISTRY",
    "CollideStep",
    "CollisionConfig",
    "CollisionConfigBase",
    "DEQSolverConfig",
    "DEQStabilizerConfig",
    "EntropicBGKCollision",
    "EntropicStabilizerConfig",
    "EntropyLimiterStabilizerConfig",
    "EntropyRootDEQStabilizerConfig",
    "FilterConfig",
    "KBCCollision",
    "KBCStabilizerConfig",
    "LearnedCollisionConfig",
    "LearnedStabilizer",
    "MLPStabilizerConfig",
    "MRTBasis",
    "MRTCollision",
    "NUMERIC_STABILIZER_CONFIGS",
    "NativeDEQStabilizerConfig",
    "NumericStabilizer",
    "NumericStabilizerConfig",
    "PaperEntropyRootDEQStabilizerConfig",
    "PiecewiseStabilizerConfig",
    "STABILIZER_CONFIGS",
    "STABILIZER_REGISTRY",
    "StabilizerConfig",
    "StabilizerConfigBase",
    "SwinStabilizerConfig",
    "UNetStabilizerConfig",
    "ViTStabilizerConfig",
    "list_collision_types",
    "list_stabilizer_types",
    "register_collision",
    "register_stabilizer",
]
