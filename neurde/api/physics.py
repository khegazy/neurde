# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The supported physics, their parameters and the base classes of a physics you add.

A case names a physics by its ``type``. A plugin registers one with ``register_physics``
and its parameters with ``PHYSICS_CONFIGS``.

``neurde.public`` lists the names. Each one imports from this module, and the module that
defines it is free to move.
"""

from __future__ import annotations

from neurde.config.components.porous_medium import PorousMediumConfig
from neurde.config.physics.acoustic import (
    AcousticFieldMedium,
    AcousticFieldSource,
    AcousticLayer,
    AcousticMedium,
    AcousticParameters,
    AcousticPhysicsConfig,
    AcousticReferenceSpec,
)
from neurde.config.physics.base import (
    PHYSICS_CONFIGS,
    BaseParameters,
    PhysicsBlockConfig,
    PhysicsRunPolicies,
)
from neurde.config.physics.compressible_fluids import (
    CompressibleFluidsParameters,
    CompressibleFluidsPhysicsConfig,
    CompressibleReferenceSpec,
)
from neurde.config.physics.compressible_mhd import (
    CompressibleMhdParameters,
    CompressibleMhdPhysicsConfig,
    CompressibleMhdReferenceSpec,
)
from neurde.config.physics.mhd import MhdParameters, MhdPhysicsConfig, MhdReferenceSpec
from neurde.config.physics.shallow_water import (
    ShallowWaterParameters,
    ShallowWaterPhysicsConfig,
    ShallowWaterReferenceSpec,
)
from neurde.config.physics.weakly_compressible_isothermal_fluids import (
    WeaklyCompressibleParameters,
    WeaklyCompressiblePhysicsConfig,
    WeaklyCompressibleReferenceSpec,
)
from neurde.context.porous_medium import build_porous_medium
from neurde.grid.porous_medium import PorousMedium
from neurde.kinetic.populations import SolverFamily
from neurde.physics_schemes.acoustic.parameters import (
    AcousticPhysicsParameters,
    AcousticReferenceState,
)
from neurde.physics_schemes.acoustic.physics import Acoustic
from neurde.physics_schemes.base.freestream import (
    FreestreamContext,
    apply_freestream_closure,
    freestream_speed,
    with_reference_length,
)
from neurde.physics_schemes.base.moment_source import MomentSource
from neurde.physics_schemes.base.optimize_grid import BaseGridOptimizer
from neurde.physics_schemes.base.parameters import (
    ParametersHookContext,
    obstacle_characteristic_radius,
)
from neurde.physics_schemes.base.physics import BasePhysics
from neurde.physics_schemes.base.physics_parameters import (
    BasePhysicsParameters,
    IsothermalPhysicsParameters,
    ReferenceState,
    ViscousPhysicsParameters,
)
from neurde.physics_schemes.base.pressure import PressureConvention
from neurde.physics_schemes.base.realizability import Realizability
from neurde.physics_schemes.common.capabilities import StatedByPressure
from neurde.physics_schemes.common.isothermal import (
    IsothermalPhysics,
    constant_temperature,
    lattice_variance,
)
from neurde.physics_schemes.common.viscous import ViscousPhysics
from neurde.physics_schemes.compressible_fluids.parameters import (
    CompressibleFluidsPhysicsParameters,
    CompressibleReferenceState,
)
from neurde.physics_schemes.compressible_fluids.physics import CompressibleFluids
from neurde.physics_schemes.compressible_mhd.parameters import (
    CompressibleMhdPhysicsParameters,
    CompressibleMhdReferenceState,
)
from neurde.physics_schemes.compressible_mhd.physics import CompressibleMhd
from neurde.physics_schemes.mhd.parameters import (
    MhdPhysicsParameters,
    MhdReferenceState,
)
from neurde.physics_schemes.mhd.physics import MHD
from neurde.physics_schemes.registry import (
    GRID_OPTIMIZER_REGISTRY,
    PHYSICS_FAMILIES,
    PHYSICS_REGISTRY,
    get_grid_optimizer,
    get_physics_class,
    get_physics_family,
    register_grid_optimizer,
    register_physics,
    register_physics_family,
)
from neurde.physics_schemes.shallow_water.parameters import (
    ShallowWaterPhysicsParameters,
    ShallowWaterReferenceState,
)
from neurde.physics_schemes.shallow_water.physics import ShallowWater
from neurde.physics_schemes.weakly_compressible_isothermal_fluids.parameters import (
    WeaklyCompressibleFluidsPhysicsParameters,
    WeaklyCompressibleReferenceState,
)
from neurde.physics_schemes.weakly_compressible_isothermal_fluids.physics import (
    WeaklyCompressibleIsothermalFluids,
)
from neurde.porous.physics import (
    POROUS_PHYSICS,
    LBMPorousPhysics,
    PorousPhysics,
    register_porous_physics,
)
from neurde.solver.finite_volume.physics.base import FiniteVolumePhysics, HeatFlux
from neurde.solver.finite_volume.physics.compressible_fluids import (
    FiniteVolumeCompressibleFluids,
)
from neurde.solver.finite_volume.physics.compressible_mhd import (
    FiniteVolumeCompressibleMhd,
)
from neurde.solver.finite_volume.physics.shallow_water import FiniteVolumeShallowWater
from neurde.solver.finite_volume.physics.weakly_compressible_isothermal_fluids import (
    FiniteVolumeWeaklyCompressibleIsothermalFluids,
)
from neurde.solver.lbm.physics.acoustic import LBMAcoustic
from neurde.solver.lbm.physics.base import LBMPhysics
from neurde.solver.lbm.physics.compressible_fluids import LBMCompressibleFluids
from neurde.solver.lbm.physics.compressible_mhd import LBMCompressibleMhd
from neurde.solver.lbm.physics.mhd import LBMMHD
from neurde.solver.lbm.physics.shallow_water import LBMShallowWater
from neurde.solver.lbm.physics.weakly_compressible_isothermal_fluids import (
    LBMWeaklyCompressibleIsothermalFluids,
)
from neurde.units.optimal import build_optimal_plan, resolve_N

__all__ = [
    "Acoustic",
    "AcousticFieldMedium",
    "AcousticFieldSource",
    "AcousticLayer",
    "AcousticMedium",
    "AcousticParameters",
    "AcousticPhysicsConfig",
    "AcousticPhysicsParameters",
    "AcousticReferenceSpec",
    "AcousticReferenceState",
    "BaseGridOptimizer",
    "BaseParameters",
    "BasePhysics",
    "BasePhysicsParameters",
    "CompressibleFluids",
    "CompressibleFluidsParameters",
    "CompressibleFluidsPhysicsConfig",
    "CompressibleFluidsPhysicsParameters",
    "CompressibleMhd",
    "CompressibleMhdParameters",
    "CompressibleMhdPhysicsConfig",
    "CompressibleMhdPhysicsParameters",
    "CompressibleMhdReferenceSpec",
    "CompressibleMhdReferenceState",
    "CompressibleReferenceSpec",
    "CompressibleReferenceState",
    "FiniteVolumeCompressibleFluids",
    "FiniteVolumeCompressibleMhd",
    "FiniteVolumePhysics",
    "FiniteVolumeShallowWater",
    "FiniteVolumeWeaklyCompressibleIsothermalFluids",
    "FreestreamContext",
    "GRID_OPTIMIZER_REGISTRY",
    "HeatFlux",
    "IsothermalPhysics",
    "IsothermalPhysicsParameters",
    "LBMAcoustic",
    "LBMCompressibleFluids",
    "LBMCompressibleMhd",
    "LBMMHD",
    "LBMPhysics",
    "LBMPorousPhysics",
    "LBMShallowWater",
    "LBMWeaklyCompressibleIsothermalFluids",
    "MHD",
    "MhdParameters",
    "MhdPhysicsConfig",
    "MhdPhysicsParameters",
    "MhdReferenceSpec",
    "MhdReferenceState",
    "MomentSource",
    "PHYSICS_CONFIGS",
    "PHYSICS_FAMILIES",
    "PHYSICS_REGISTRY",
    "POROUS_PHYSICS",
    "ParametersHookContext",
    "PhysicsBlockConfig",
    "PhysicsRunPolicies",
    "PorousMedium",
    "PorousMediumConfig",
    "PorousPhysics",
    "PressureConvention",
    "Realizability",
    "ReferenceState",
    "ShallowWater",
    "ShallowWaterParameters",
    "ShallowWaterPhysicsConfig",
    "ShallowWaterPhysicsParameters",
    "ShallowWaterReferenceSpec",
    "ShallowWaterReferenceState",
    "SolverFamily",
    "StatedByPressure",
    "ViscousPhysics",
    "ViscousPhysicsParameters",
    "WeaklyCompressibleFluidsPhysicsParameters",
    "WeaklyCompressibleIsothermalFluids",
    "WeaklyCompressibleParameters",
    "WeaklyCompressiblePhysicsConfig",
    "WeaklyCompressibleReferenceSpec",
    "WeaklyCompressibleReferenceState",
    "apply_freestream_closure",
    "build_optimal_plan",
    "build_porous_medium",
    "constant_temperature",
    "freestream_speed",
    "get_grid_optimizer",
    "get_physics_class",
    "get_physics_family",
    "lattice_variance",
    "obstacle_characteristic_radius",
    "register_grid_optimizer",
    "register_physics",
    "register_physics_family",
    "register_porous_physics",
    "resolve_N",
    "with_reference_length",
]
