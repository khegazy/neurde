# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Import the porous variant of every physics so that its decorator runs.

The registry cannot import the variants, because they import the registry.
``neurde.porous`` loads this file as the package is imported.
"""

from .schemes import (  # noqa: F401
    compressible_fluids,
    shallow_water,
    weakly_compressible_isothermal_fluids,
)
