# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Collision operators of the LBM solver, by family, and the factory that builds them.

A family is a folder: ``bgk/``, ``mrt/``, ``entropic/``, ``kbc/``,
``learned_relaxation_rate/`` and ``learned/``. The entry file of a family holds its base
class. A family whose missing piece can be computed in several ways (the scale of the
entropic collision and of KBC) holds one realization per file: the closed-form ones in
``numeric/`` and the networks in ``learned/``. The folder ``common/`` holds what the
families share: the base class, the registry, the chart of a learned scale and the moment
bases. The folder ``learned/`` at this level holds the networks that replace the
relaxation of a population altogether.

The factory :func:`get_collision` finds what the families register through
``plugins.py``, by the ``(type, method)`` of the run's collision block.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from neurde.checkpoints.site import NO_CHECKPOINTS, CheckpointSite
from neurde.config.collisions.common.base_collision import CollisionConfigBase
from neurde.config.common.lattice import LatticeConfig
from neurde.config.plugins import ensure_package_plugins, unknown_tag_message
from neurde.lattice import Lattice
from neurde.solver.base.input_spec import with_resolved_observables
from neurde.solver.lbm.collisions.common.base_collision import BaseCollision
from neurde.solver.lbm.collisions.common.collision_registry import (
    COLLISION_REGISTRY,
    list_collision_types,
)
from neurde.solver.lbm.collisions.entropic.entropic import LearnedEntropicBGK
from neurde.solver.lbm.collisions.kbc.kbc import LearnedKBC
from neurde.solver.lbm.collisions.learned.learned_collisions import LearnedCollisionBase
from neurde.solver.lbm.collisions.learned_relaxation_rate.learned_relaxation_rate import (
    LearnedRelaxationRate,
)

if TYPE_CHECKING:
    from neurde.context.context import NeurdeContext
    from neurde.logging import NeurdeProcessLog


def get_collision(
    config: CollisionConfigBase,
    *,
    context: NeurdeContext,
    logger: NeurdeProcessLog,
    lattices: Mapping[str, Lattice] | None = None,
    lattice_config: LatticeConfig | None = None,
    site: CheckpointSite = NO_CHECKPOINTS,
) -> BaseCollision[Any]:
    """
    Build the collision that a config names, the class of its ``(type, method)``.

    The value ``input_observables: all`` resolves to ``context.core_observables``. A
    learned collision keeps its weights in the directory that ``site`` names and records
    ``lattice_config`` in its checkpoints; a numeric one takes neither. A pair that names
    no collision raises ``ValueError``. The message lists the registered pairs.

    Args:
        config: The run's ``collision:`` block.
        context: The context of the run. The collision computes on its device and
            declares its variables in it.
        logger: The process logger.
        lattices: The lattice of each population, by label. ``None`` for a collision
            that needs none.
        lattice_config: The configuration of the lattice. A learned collision needs it.
        site: Where a learned collision keeps its checkpoints. The default keeps none.

    Returns:
        The collision, on the device of ``context``.

    Raises:
        ValueError: If no collision is registered under the pair, or a learned collision
            is given no ``lattice_config``.
    """
    ensure_package_plugins(__name__)
    config = with_resolved_observables(config, context.core_observables)
    key = (config.type, config.method)
    cls = COLLISION_REGISTRY.get(key)
    if cls is None:
        raise ValueError(
            unknown_tag_message(
                "collision (type, method)",
                key,
                [f"({t}, {m})" for t, m in list_collision_types()],
            )
        )
    if not issubclass(
        cls,
        LearnedEntropicBGK | LearnedKBC | LearnedRelaxationRate | LearnedCollisionBase,
    ):
        return cls(config, context=context, logger=logger, lattices=lattices)
    if lattice_config is None:
        raise ValueError(
            f"the learned collision {key} records the lattice in its checkpoints: "
            "pass lattice_config"
        )
    logger.info(f"Building learned collision {key}")
    return cls(
        config,
        context=context,
        logger=logger,
        lattices=lattices,
        lattice_config=lattice_config,
        site=site,
    )


# The built-in entries register as the package is imported, so a registry that a
# caller reads is full (neurde/config/plugins.py).
from neurde.solver.lbm.collisions import plugins as _plugins  # noqa: E402, F401
