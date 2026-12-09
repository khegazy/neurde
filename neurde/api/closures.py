# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The equilibrium closures, numeric and learned, and the learned methods.

A closure gives the equilibrium population from the moments. A plugin registers one with
``register_equilibrium`` and a learned method with ``register_equilibrium_method``.

``neurde.public`` lists the names. Each one imports from this module, and the module that
defines it is free to move.
"""

from __future__ import annotations

from neurde.config.components.closure import (
    EntropicClosure,
    ExtendedClosure,
    GradClosure,
    LevermoreClosure,
    LevermoreIsothermalClosure,
    LinearFluxClosure,
    MhdFClosure,
    MhdGClosure,
    PolynomialClosure,
)
from neurde.config.components.closure_base import (
    CLOSURE_CONFIGS,
    ClosureConfig,
    ClosureConfigBase,
)
from neurde.config.components.learned_closure import (
    METHOD_CONFIGS,
    CNNLambdaMethodConfig,
    LearnedClosure,
    MethodConfig,
    MethodConfigBase,
    MhdGPercompCoeffMethodConfig,
    MhdGSharedCoeffVecHeadMethodConfig,
    MhdGTraceless2x2MethodConfig,
    MLPMethodConfig,
    ViTLambdaMethodConfig,
)
from neurde.equilibrium_closures.base_equilibrium import BaseEquilibrium
from neurde.equilibrium_closures.learned.method import EquilibriumMethod
from neurde.equilibrium_closures.learned.registry import (
    METHOD_REGISTRY,
    register_equilibrium_method,
)
from neurde.equilibrium_closures.learned.renormalization import (
    RENORMALIZATION_REGISTRY,
    EquilibriumRenormalization,
    register_equilibrium_renormalization,
)
from neurde.equilibrium_closures.learned.vector_renormalization import (
    VECTOR_RENORMALIZATION_REGISTRY,
    VectorEquilibriumRenormalization,
    register_vector_equilibrium_renormalization,
)
from neurde.equilibrium_closures.registry import (
    EQUILIBRIUM_REGISTRY,
    register_equilibrium,
)
from neurde.utils.newton.warm_start import LambdaWarmStart

__all__ = [
    "BaseEquilibrium",
    "CLOSURE_CONFIGS",
    "CNNLambdaMethodConfig",
    "ClosureConfig",
    "ClosureConfigBase",
    "EQUILIBRIUM_REGISTRY",
    "EntropicClosure",
    "EquilibriumMethod",
    "EquilibriumRenormalization",
    "ExtendedClosure",
    "GradClosure",
    "LambdaWarmStart",
    "LearnedClosure",
    "LevermoreClosure",
    "LevermoreIsothermalClosure",
    "LinearFluxClosure",
    "METHOD_CONFIGS",
    "METHOD_REGISTRY",
    "MLPMethodConfig",
    "MethodConfig",
    "MethodConfigBase",
    "MhdFClosure",
    "MhdGClosure",
    "MhdGPercompCoeffMethodConfig",
    "MhdGSharedCoeffVecHeadMethodConfig",
    "MhdGTraceless2x2MethodConfig",
    "PolynomialClosure",
    "RENORMALIZATION_REGISTRY",
    "VECTOR_RENORMALIZATION_REGISTRY",
    "VectorEquilibriumRenormalization",
    "ViTLambdaMethodConfig",
    "register_equilibrium",
    "register_equilibrium_method",
    "register_equilibrium_renormalization",
    "register_vector_equilibrium_renormalization",
]
