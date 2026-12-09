# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The derived fields that a run computes from its state, and how to add one.

A calculator reads ``Fields`` and returns fields of its own. A plugin registers one with
``register_calculator`` and its config model with ``CALCULATOR_CONFIGS``.

``neurde.public`` lists the names. Each one imports from this module, and the module that
defines it is free to move.
"""

from __future__ import annotations

from neurde.calculators.base import (
    BaseCalculator,
    CalculatorContext,
    ChannelDims,
    Input,
    Kind,
    Output,
    SingleFieldCalculator,
)
from neurde.calculators.composite import Calculator
from neurde.calculators.registry import (
    CALCULATOR_REGISTRY,
    build_calculator,
    register_calculator,
)
from neurde.calculators.stencil import (
    LatticeStencil,
    SpatialDerivativeHost,
    host_partials,
)
from neurde.config.components.calculators import (
    CALCULATOR_CONFIGS,
    AnyCalculatorConfig,
    CalculatorConfig,
    CurrentDensityConfig,
    DepartureMomentsConfig,
    DilatationConfig,
    HellingerConfig,
    HfunctionConfig,
    MachConfig,
    MagneticFieldGradientsConfig,
    MhdRegimeConfig,
    MomentumFluxTensorConfig,
    NeqConfig,
    PermeabilityConfig,
    PorosityGradientConfig,
    VorticityConfig,
)
from neurde.utils.differences import gradient

__all__ = [
    "AnyCalculatorConfig",
    "BaseCalculator",
    "CALCULATOR_CONFIGS",
    "CALCULATOR_REGISTRY",
    "Calculator",
    "CalculatorConfig",
    "CalculatorContext",
    "ChannelDims",
    "CurrentDensityConfig",
    "DepartureMomentsConfig",
    "DilatationConfig",
    "HellingerConfig",
    "HfunctionConfig",
    "Input",
    "Kind",
    "LatticeStencil",
    "MachConfig",
    "MagneticFieldGradientsConfig",
    "MhdRegimeConfig",
    "MomentumFluxTensorConfig",
    "NeqConfig",
    "Output",
    "PermeabilityConfig",
    "PorosityGradientConfig",
    "SingleFieldCalculator",
    "SpatialDerivativeHost",
    "VorticityConfig",
    "build_calculator",
    "gradient",
    "host_partials",
    "register_calculator",
]
