# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Import every physics module and its grid optimizer so that their decorators run.

The imports execute ``@register_physics`` and ``@register_grid_optimizer``. The
acoustic, compressible fluids, MHD, shallow-water and weakly compressible physics each
have a grid optimizer. The compressible MHD physics has none.

The registry cannot import the implementations, because they import the registry.
``neurde.physics_schemes.load_plugins`` loads this file on demand to fill the registry.
"""

from .acoustic import optimize_grid as _acoustic_grid  # noqa: F401
from .acoustic.physics import Acoustic  # noqa: F401
from .compressible_fluids import optimize_grid as _compressible_grid  # noqa: F401
from .compressible_fluids.physics import CompressibleFluids  # noqa: F401
from .compressible_mhd.physics import CompressibleMhd  # noqa: F401
from .mhd import optimize_grid as _mhd_grid  # noqa: F401
from .mhd.physics import MHD  # noqa: F401
from .shallow_water import optimize_grid as _shallow_water_grid  # noqa: F401
from .shallow_water.physics import ShallowWater  # noqa: F401
from .weakly_compressible_isothermal_fluids import (  # noqa: F401
    optimize_grid as _weakly_compressible_grid,
)
from .weakly_compressible_isothermal_fluids.physics import (  # noqa: F401
    WeaklyCompressibleIsothermalFluids,
)
