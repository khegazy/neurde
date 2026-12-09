# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Import the physics classes of the lattice Boltzmann solver so that their decorators run.

The imports execute ``@register_physics_family``. ``neurde.physics_schemes.load_plugins``
loads this file on demand to fill ``PHYSICS_FAMILIES``. The physics registry cannot
import the classes, because they import the registry.
"""

from . import (
    acoustic,  # noqa: F401
    compressible_fluids,  # noqa: F401
    compressible_mhd,  # noqa: F401
    mhd,  # noqa: F401
    shallow_water,  # noqa: F401
    weakly_compressible_isothermal_fluids,  # noqa: F401
)
