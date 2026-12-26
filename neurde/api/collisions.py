# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The collision of the lattice solver, its realizations and how to add one.

A collision relaxes the populations toward the equilibrium. A plugin registers one with
``register_collision(type, method=...)``, under the pair of its config's ``type`` and
``method``.

``neurde.public`` lists the names. Each one imports from this module, and the module that
defines it is free to move.
"""

from __future__ import annotations

from neurde.config.collisions.bgk.bgk import (
    BGKCollision,
)
from neurde.config.collisions.common.base_collision import (
    COLLISION_CONFIGS,
    CollisionConfig,
    CollisionConfigBase,
    NumericCollision,
)
from neurde.config.collisions.common.moment_bases import (
    MRTBasis,
)
from neurde.config.collisions.entropic.entropic import (
    EntropicBGKCollision,
    LearnedEntropicBGKCollision,
)
from neurde.config.collisions.entropic.learned.cnn import (
    EntropicCNNCollision,
)
from neurde.config.collisions.entropic.learned.deq import (
    EntropicDEQCollision,
)
from neurde.config.collisions.entropic.learned.entropy_root_deq import (
    EntropicEntropyRootDEQCollision,
)
from neurde.config.collisions.entropic.learned.mlp import (
    EntropicMLPCollision,
)
from neurde.config.collisions.entropic.learned.native_deq import (
    DEQSolverConfig,
    EntropicNativeDEQCollision,
)
from neurde.config.collisions.entropic.learned.paper_entropy_root_deq import (
    EntropicPaperEntropyRootDEQCollision,
)
from neurde.config.collisions.entropic.learned.swin import (
    EntropicSwinCollision,
)
from neurde.config.collisions.entropic.learned.unet import (
    EntropicUNetCollision,
)
from neurde.config.collisions.entropic.learned.vit import (
    EntropicViTCollision,
)
from neurde.config.collisions.entropic.numeric.entropy_limiter import (
    EntropicEntropyLimiterCollision,
)
from neurde.config.collisions.entropic.numeric.newton import (
    EntropicNewtonCollision,
)
from neurde.config.collisions.entropic.numeric.piecewise import (
    EntropicPiecewiseCollision,
)
from neurde.config.collisions.filters.base_filter import (
    FILTER_CONFIGS,
    FilterConfigBase,
)
from neurde.config.collisions.filters.threshold import (
    ThresholdFilterConfig,
)
from neurde.config.collisions.kbc.kbc import (
    KBCCollision,
    LearnedKBCCollision,
)
from neurde.config.collisions.kbc.learned.mlp import (
    KBCMLPCollision,
)
from neurde.config.collisions.kbc.numeric.closed_form import (
    KBCClosedFormCollision,
)
from neurde.config.collisions.learned.corbetta import (
    CorbettaCollision,
)
from neurde.config.collisions.learned.learned_collisions import (
    FullyLearnedCollision,
)
from neurde.config.collisions.learned_relaxation_rate.learned_relaxation_rate import (
    LearnedRelaxationRateCollision,
)
from neurde.config.collisions.learned_relaxation_rate.tau_net import (
    TauNetCollision,
)
from neurde.config.collisions.mrt.mrt import (
    MRTCollision,
)
from neurde.solver.lbm.collide_step import (
    CollideStep,
)
from neurde.solver.lbm.collisions.common.base_collision import (
    BaseCollision,
)
from neurde.solver.lbm.collisions.common.collision_registry import (
    COLLISION_REGISTRY,
    list_collision_types,
    register_collision,
)
from neurde.solver.lbm.collisions.common.learned_collision import (
    LearnedCollision,
    run_per_cell,
)
from neurde.solver.lbm.collisions.entropic.entropic import (
    EntropicBGK,
    LearnedEntropicBGK,
)
from neurde.solver.lbm.collisions.filters.base_filter import (
    BaseFilter,
)
from neurde.solver.lbm.collisions.filters.filter_registry import (
    FILTER_REGISTRY,
    list_filter_types,
    register_filter,
)
from neurde.solver.lbm.collisions.kbc.kbc import (
    KBC,
    LearnedKBC,
)
from neurde.solver.lbm.collisions.learned.learned_collisions import (
    FullyLearned,
)
from neurde.solver.lbm.collisions.learned_relaxation_rate.learned_relaxation_rate import (
    LearnedRelaxationRate,
)
from neurde.utils.ml.layers import bound_to_interval

__all__ = [
    "BGKCollision",
    "BaseCollision",
    "BaseFilter",
    "COLLISION_CONFIGS",
    "COLLISION_REGISTRY",
    "CollideStep",
    "CollisionConfig",
    "CollisionConfigBase",
    "CorbettaCollision",
    "DEQSolverConfig",
    "EntropicBGK",
    "EntropicBGKCollision",
    "EntropicCNNCollision",
    "EntropicDEQCollision",
    "EntropicEntropyLimiterCollision",
    "EntropicEntropyRootDEQCollision",
    "EntropicMLPCollision",
    "EntropicNativeDEQCollision",
    "EntropicNewtonCollision",
    "EntropicPaperEntropyRootDEQCollision",
    "EntropicPiecewiseCollision",
    "EntropicSwinCollision",
    "EntropicUNetCollision",
    "EntropicViTCollision",
    "FILTER_CONFIGS",
    "FILTER_REGISTRY",
    "FilterConfigBase",
    "FullyLearned",
    "FullyLearnedCollision",
    "KBC",
    "KBCClosedFormCollision",
    "KBCCollision",
    "KBCMLPCollision",
    "LearnedCollision",
    "LearnedEntropicBGK",
    "LearnedEntropicBGKCollision",
    "LearnedKBC",
    "LearnedKBCCollision",
    "LearnedRelaxationRate",
    "LearnedRelaxationRateCollision",
    "MRTBasis",
    "MRTCollision",
    "NumericCollision",
    "TauNetCollision",
    "ThresholdFilterConfig",
    "bound_to_interval",
    "list_collision_types",
    "list_filter_types",
    "register_collision",
    "register_filter",
    "run_per_cell",
]
