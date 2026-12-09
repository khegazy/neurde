# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The subgrid closures: eddy viscosity, effective viscosity and shock viscosity.

A case names a closure by its ``type``. A plugin registers a closure and its config
model with the registry of its kind.

``neurde.public`` lists the names. Each one imports from this module, and the module that
defines it is free to move.
"""

from __future__ import annotations

from neurde.config.components.subgrid import (
    EFFECTIVE_VISCOSITY_CONFIGS,
    SHOCK_VISCOSITY_CONFIGS,
    BruggemanEffectiveViscosity,
    DucrosSensor,
    EddyConfig,
    EffectiveViscosityConfig,
    EffectiveViscosityConfigBase,
    PressureSensor,
    ShockConfig,
    ShockViscosityConfigBase,
    SubgridConfig,
    TauNetEffectiveViscosity,
)
from neurde.solver.lbm.subgrid.eddy.base_eddy_closure import BaseEddyClosure
from neurde.solver.lbm.subgrid.eddy.registry import (
    EDDY_CLOSURE_REGISTRY,
    register_eddy_closure,
)
from neurde.solver.lbm.subgrid.effective_viscosity.base_effective_viscosity import (
    ClosureContext,
    EffectiveViscosity,
)
from neurde.solver.lbm.subgrid.effective_viscosity.registry import (
    EFFECTIVE_VISCOSITY_REGISTRY,
    register_effective_viscosity,
)
from neurde.subgrid.base_shock_viscosity import ShockViscositySensor
from neurde.subgrid.eddy import (
    GRADIENT_OPERATORS,
    GradientOperator,
    register_gradient_operator,
)
from neurde.subgrid.shock_registry import (
    SHOCK_VISCOSITY_REGISTRY,
    register_shock_viscosity,
)

__all__ = [
    "BaseEddyClosure",
    "BruggemanEffectiveViscosity",
    "ClosureContext",
    "DucrosSensor",
    "EDDY_CLOSURE_REGISTRY",
    "EFFECTIVE_VISCOSITY_CONFIGS",
    "EFFECTIVE_VISCOSITY_REGISTRY",
    "EddyConfig",
    "EffectiveViscosity",
    "EffectiveViscosityConfig",
    "EffectiveViscosityConfigBase",
    "GRADIENT_OPERATORS",
    "GradientOperator",
    "PressureSensor",
    "SHOCK_VISCOSITY_CONFIGS",
    "SHOCK_VISCOSITY_REGISTRY",
    "ShockConfig",
    "ShockViscosityConfigBase",
    "ShockViscositySensor",
    "SubgridConfig",
    "TauNetEffectiveViscosity",
    "register_eddy_closure",
    "register_effective_viscosity",
    "register_gradient_operator",
    "register_shock_viscosity",
]
