# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The physics of the supported systems and the factory that builds one from a config.

Each physics encodes the equations of state of one physical system, such as compressible
fluids, shallow water, acoustics or MHD. It defines the macroscopic projection of the
populations, the equilibrium and collision structure, and the collision time-scale. The
``solver`` package in ``neurde/solver/`` owns the integration loop (collide, advect, record)
and the shared collision, equilibrium, stabilizer and advection sub-modules. The solver
drives the physics.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any, NoReturn

if TYPE_CHECKING:
    from neurde.config.components.physics import PhysicsConfig
    from neurde.context.context import NeurdeContext
    from neurde.kinetic.populations import SolverFamily
    from neurde.lattice import Lattice
    from neurde.logging import NeurdeProcessLog

    from .base.physics import BasePhysics


def load_plugins() -> None:
    """
    Import the physics modules once, so that the registration decorators run.

    The shared classes are in this package. The classes of the solver families are in
    the ``physics`` package of each family, which the solver layer owns.
    """
    from neurde.config.plugins import ensure_package_plugins

    ensure_package_plugins(__name__)
    ensure_package_plugins("neurde.solver.lbm.physics")
    ensure_package_plugins("neurde.solver.finite_volume.physics")


def _raise_unknown_physics_type(physics_type: str) -> NoReturn:
    """Raise a ``ValueError`` that lists the registered physics types."""
    from neurde.config.plugins import unknown_tag_message

    from .registry import PHYSICS_REGISTRY

    raise ValueError(
        unknown_tag_message("physics type", physics_type, PHYSICS_REGISTRY)
    )


def get_physics(
    physics_config: PhysicsConfig,
    *,
    logger: NeurdeProcessLog,
    lattice: Lattice,
    context: NeurdeContext,
    solver_family: SolverFamily,
    variant: Callable[[type[BasePhysics[Any]]], type[BasePhysics[Any]]] | None = None,
) -> BasePhysics[Any]:
    """
    Build the physics that ``physics_config.type`` names.

    The function loads the physics plugins first. If the type is not registered, the
    function raises a ``ValueError`` that lists the registered types.

    Args:
        physics_config: The ``physics`` block of the composed case. Its ``type``
            selects the class.
        logger: The process log of the run. The function logs the physics it builds.
        lattice: The lattice the physics advects on.
        context: The run's ``NeurdeContext``, which owns the ``Numeric`` of the physics.
        solver_family: The solver family that steps the physics, which sets its populations.
        variant: A function that maps the family class to the class of a variant of the
            physics, such as the one that runs in a medium. ``None`` builds the family
            class.

    Returns:
        The physics instance.
    """
    from .registry import PHYSICS_REGISTRY, get_physics_family

    load_plugins()

    typed = physics_config
    if typed.type not in PHYSICS_REGISTRY:
        _raise_unknown_physics_type(typed.type)

    logger.info(f"Building physics {typed.type}")
    physics_class = get_physics_family(typed.type, solver_family)
    return (physics_class if variant is None else variant(physics_class))(
        physics_config=typed,
        lattice=lattice,
        context=context,
        logger=logger,
    )
