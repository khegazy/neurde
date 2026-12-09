# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The initial state of a case: the hooks that paint it and the states neurde ships.

A case writes its initial state as a function of the cell centres. ``initializer``
registers it, and ``paint_observables`` writes it into a solver.

``neurde.public`` lists the names. Each one imports from this module, and the module that
defines it is free to move.
"""

from __future__ import annotations

from neurde.config.components.initial_conditions import (
    CaseInitialConditions,
    InitialConditions,
)
from neurde.config.components.riemann import RiemannIC, RiemannState
from neurde.config.components.vortex import IsentropicVortexIC
from neurde.initialization.ambient import ambient_observables
from neurde.initialization.context import InitializeContext, InitializeResult
from neurde.initialization.hooks import (
    Initializer,
    Verifier,
    initializer,
    initializer_for,
    initializers_of,
    verifier,
)
from neurde.initialization.loader import load_initialize, run_initialize, stage_boundary
from neurde.initialization.non_equilibrium import non_equilibrium_from_strain
from neurde.initialization.primitives import (
    box_fractions,
    cells_from_middle,
    paint_observables,
)
from neurde.initialization.reference import reference_state
from neurde.initialization.riemann import paint_riemann
from neurde.initialization.shear_layer import (
    DoubleShearLayerIC,
    paint_double_shear_layer,
)
from neurde.initialization.state import initial_state
from neurde.initialization.vortex import paint_vortex

__all__ = [
    "CaseInitialConditions",
    "DoubleShearLayerIC",
    "InitialConditions",
    "InitializeContext",
    "InitializeResult",
    "Initializer",
    "IsentropicVortexIC",
    "RiemannIC",
    "RiemannState",
    "Verifier",
    "ambient_observables",
    "box_fractions",
    "cells_from_middle",
    "initial_state",
    "initializer",
    "initializer_for",
    "initializers_of",
    "load_initialize",
    "non_equilibrium_from_strain",
    "paint_double_shear_layer",
    "paint_observables",
    "paint_riemann",
    "paint_vortex",
    "reference_state",
    "run_initialize",
    "stage_boundary",
    "verifier",
]
