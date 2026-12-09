# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define PhysicsConfig, the type of a ``physics:`` block, and its built-in configs.

The file imports the built-in physics configs so that they register with
``PHYSICS_CONFIGS``. It is separate from the physics package because base.py cannot
import the subclasses that register into it.

Each physics has its config model beside its parameters, in
``neurde/config/physics/<name>.py``. ``PhysicsConfig`` selects among them by ``type``.
"""

from __future__ import annotations

from typing import Annotated

from pydantic import BeforeValidator, SerializeAsAny

from neurde.config.physics import (  # noqa: F401
    acoustic,
    compressible_fluids,
    compressible_mhd,
    mhd,
    shallow_water,
    weakly_compressible_isothermal_fluids,
)
from neurde.config.physics.base import PHYSICS_CONFIGS, PhysicsBlockConfig

PhysicsConfig = Annotated[
    SerializeAsAny[PhysicsBlockConfig], BeforeValidator(PHYSICS_CONFIGS.validate)
]
"""A ``physics:`` block: the model its ``type`` selects among :data:`PHYSICS_CONFIGS`,
which the modules imported above fill with the built-in ones and a plugin adds to."""
