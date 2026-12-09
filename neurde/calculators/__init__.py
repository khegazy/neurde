# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The calculators of the derived fields of a run, computed from the live ``Fields``.

The derived fields are the non-equilibrium, the vorticity, the entropy and others. A
calculator is built from a typed config (``neurde.config.components.calculators``). It
declares the fields it reads (:class:`~neurde.calculators.base.Input`) and emits
(:class:`~neurde.calculators.base.Output`, a label and a
:class:`~neurde.calculators.base.Kind`). It computes exactly those in one pass. A new
calculator subclasses :class:`BaseCalculator`, or
:class:`~neurde.calculators.base.SingleFieldCalculator` for a field and its reductions.
It carries its config, which registers with ``CALCULATOR_CONFIGS`` and has a ``type``
tag. It takes the decorator ``@register_calculator("tag")`` and has its module
imported in this file. :class:`Calculator` runs the set that a case configures.
"""

from neurde.calculators import macroscopic, populations, porous
from neurde.calculators.base import BaseCalculator, CalculatorContext, ChannelDims
from neurde.calculators.composite import Calculator
from neurde.calculators.registry import build_calculator

__all__ = [
    "BaseCalculator",
    "Calculator",
    "CalculatorContext",
    "ChannelDims",
    "build_calculator",
    "macroscopic",
    "populations",
    "porous",
]
