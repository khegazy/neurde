# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Import every learned and numeric equilibrium module so that its decorators run.

Importing a module runs its ``register_equilibrium`` and ``register_equilibrium_method``
decorators, which fill the registries.

The package ``__init__`` imports this file, so the registries are full once any module
of the package is imported. It is a separate file because the implementations import the
registry.
"""

from .learned import (  # noqa: F401
    cnn_lambda,
    equilibrium,
    mhd_g_methods,
    mlp,
    vit_lambda,
)
from .numeric import (  # noqa: F401
    entropic,
    extended,
    grad,
    levermore,
    levermore_isothermal,
    linear_flux,
    mhd,
    polynomial,
)
