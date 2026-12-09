# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Subgrid-scale closures of the LBM (``neurde.solver.lbm.subgrid.eddy``).

A closure raises the relaxation time of a population by what the unresolved scales
dissipate, so any collision carries it. It reads the stress that the populations hold off
equilibrium and settles the time scale that the collision then relaxes by. The package
offers ``get_eddy_closure``, which builds the closure that a configuration names, and
``eddy_closure_class``, which finds the class that a name stands for.
"""

from typing import TYPE_CHECKING

from neurde.config.components.subgrid import EddyConfig
from neurde.config.plugins import ensure_package_plugins, unknown_tag_message

from .gradient import adopt_gradient_operators
from .registry import EDDY_CLOSURE_REGISTRY

if TYPE_CHECKING:
    from neurde.context.numeric import Numeric
    from neurde.lattice import Lattice

    from .base_eddy_closure import BaseEddyClosure


def eddy_closure_class(name: str) -> "type[BaseEddyClosure]":
    """
    Find the eddy closure class that *name* stands for.

    The first call loads the plugins that are not Neurde's. A gradient operator
    that a plugin registers is a closure of the lattice too.

    Args:
        name: The ``type`` of an eddy closure.

    Returns:
        The class registered under *name*.

    Raises:
        ValueError: If no closure is registered under *name*. The message lists the
            registered names.
    """
    ensure_package_plugins(__name__)
    adopt_gradient_operators()
    closure = EDDY_CLOSURE_REGISTRY.get(name)
    if closure is None:
        raise ValueError(
            unknown_tag_message("eddy closure", name, EDDY_CLOSURE_REGISTRY)
        )
    return closure


def get_eddy_closure(
    config: EddyConfig, numeric: "Numeric", lattice: "Lattice"
) -> "BaseEddyClosure":
    """
    Build the eddy closure that a configuration names.

    The first call loads the plugins that are not Neurde's. A name that no closure is registered
    under is refused as :func:`eddy_closure_class` refuses it.

    Args:
        config: The closure type and its settings.
        numeric: The device and the precision of the run.
        lattice: The lattice of the solver.

    Returns:
        The closure.
    """
    return eddy_closure_class(config.type)(config, numeric, lattice)


# The built-in entries register as the package is imported, so a registry that a
# caller reads is full (neurde/config/plugins.py).
from neurde.solver.lbm.subgrid.eddy import plugins as _plugins  # noqa: E402, F401
