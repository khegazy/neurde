# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Effective-viscosity closures of a homogenized medium (``case.subgrid.effective``).

Volume-averaging a flow through a medium whose grains the grid does not resolve leaves
three terms. They are the drag of the solid (a forcing law, ``darcy_forchheimer``), the
porosity in the inertia, and an effective viscosity in the viscous term. A closure here
supplies the last. It gives a viscosity ratio per cell from the ``porosity`` of
``case.porous_medium``, applied to the relaxation time of the population the collision
relaxes. It is not a collision, because it scales the relaxation time that every
collision reads. It is not an eddy closure, because those add what eddies dissipate. It sits beside both,
and the three compose. The package offers ``get_effective_viscosity``, which builds the
closure that a configuration names.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from neurde.config.components.subgrid import EffectiveViscosityConfig
from neurde.config.plugins import ensure_package_plugins, unknown_tag_message

from .base_effective_viscosity import EffectiveViscosity
from .registry import EFFECTIVE_VISCOSITY_REGISTRY

if TYPE_CHECKING:
    from neurde.context.numeric import Numeric


def get_effective_viscosity(
    config: EffectiveViscosityConfig, numeric: Numeric
) -> EffectiveViscosity[Any]:
    """
    Build the closure that *config* names, on the device and precision of *numeric*.

    The first call loads the plugins that are not Neurde's.

    Args:
        config: The closure type and its settings.
        numeric: The device and the precision of the run.

    Returns:
        The closure.

    Raises:
        ValueError: If no closure is registered under ``config.type``.
    """
    ensure_package_plugins(__name__)
    closure = EFFECTIVE_VISCOSITY_REGISTRY.get(config.type)
    if closure is None:
        raise ValueError(
            unknown_tag_message(
                "effective viscosity", config.type, EFFECTIVE_VISCOSITY_REGISTRY
            )
        )
    return closure(config, numeric)


__all__ = ["EffectiveViscosity", "get_effective_viscosity"]

# The built-in entries register as the package is imported, so a registry that a
# caller reads is full (neurde/config/plugins.py).
from neurde.solver.lbm.subgrid.effective_viscosity import (  # noqa: E402
    plugins as _plugins,
)
