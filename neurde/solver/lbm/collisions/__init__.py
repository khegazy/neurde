# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Collision operators of the LBM solver, by family, and the factories that build them.

A family is a folder: ``bgk/``, ``entropic/``, ``kbc/`` or ``mrt/``. It holds the
collision and what sets the scale that the collision relaxes with, its stabilizer. The
folder ``numeric/`` holds the closed-form parts. The folder ``learned/`` holds the
networks that predict the scale. The folder ``common/`` holds what the families share:
the two base classes, the registries, the null stabilizer and the moment bases. The
folder ``learned/`` at this level holds the networks that replace the relaxation of a
population altogether (``model.collision``).

The two factories, :func:`get_collision` and :func:`get_stabilizer`, find what the
families register through ``plugins.py``.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Never

import torch

from neurde.checkpoints.site import NO_CHECKPOINTS, CheckpointSite
from neurde.config.common.collision import CollisionConfigBase
from neurde.config.common.lattice import LatticeConfig
from neurde.config.components.stabilizer import BGKStabilizerConfig, StabilizerConfig
from neurde.config.plugins import ensure_package_plugins, unknown_tag_message
from neurde.lattice import Lattice
from neurde.solver.base.input_spec import with_resolved_observables
from neurde.solver.base.learned import LearnedComponent
from neurde.solver.lbm.collisions.common.collision_registry import (
    COLLISION_REGISTRY,
    list_collision_types,
)
from neurde.solver.lbm.collisions.common.numeric_bgk import NumericBGK
from neurde.solver.lbm.collisions.common.stabilizer_registry import (
    STABILIZER_REGISTRY,
    list_stabilizer_types,
)
from neurde.utils.fs import PathLike

if TYPE_CHECKING:
    from pydantic import BaseModel

    from neurde.config.components.training import ComponentTrainConfig
    from neurde.context.context import NeurdeContext
    from neurde.context.numeric import Numeric
    from neurde.logging import NeurdeProcessLog
    from neurde.solver.lbm.collisions.common.base_collision import BaseCollision
    from neurde.solver.lbm.collisions.common.base_stabilizer import BaseStabilizer


def _load_plugins() -> None:
    """Import ``plugins.py`` once, so that its register decorators run."""
    ensure_package_plugins(__name__)


def _raise_unknown_collision_type(collision_type: str) -> Never:
    raise ValueError(
        unknown_tag_message("collision type", collision_type, list_collision_types())
    )


def get_collision(
    collision_config: CollisionConfigBase,
    numeric: Numeric,
    lattices: Mapping[str, Lattice] | None = None,
) -> BaseCollision[Any]:
    """
    Build the collision operator that a config names.

    An unknown ``collision_config.type`` raises ``ValueError``. The message lists the
    registered types.

    Args:
        collision_config: The ``collision:`` block.
        numeric: The device, precision and guards of the run.
        lattices: The lattice of each population, by label. ``None`` for a collision
            that needs none.

    Returns:
        The collision.
    """
    _load_plugins()
    collision_class = COLLISION_REGISTRY.get(collision_config.type)
    if collision_class is None:
        _raise_unknown_collision_type(collision_config.type)
    return collision_class(config=collision_config, numeric=numeric, lattices=lattices)


def _raise_unknown_stabilizer_type(stabilizer_type: str) -> Never:
    learned_types, numeric_types = list_stabilizer_types()
    raise ValueError(
        unknown_tag_message(
            "stabilizer type", stabilizer_type, [*learned_types, *numeric_types]
        )
    )


def get_stabilizer(
    stabilizer_config: StabilizerConfig | None,
    lattice_config: LatticeConfig,
    *,
    logger: NeurdeProcessLog,
    context: NeurdeContext,
    lattice: Lattice | None = None,
    site: CheckpointSite = NO_CHECKPOINTS,
) -> BaseStabilizer[Any]:
    """
    Build a stabilizer from its config.

    With ``stabilizer_config`` set to ``None``, the model is :class:`NumericBGK`, the
    scale of plain BGK. The component sizes itself from ``context.grid``. The value
    ``input_observables: all`` resolves to ``context.core_observables``. A learned model
    keeps its weights in the directory that ``site`` names. A numeric model has none. An
    unknown stabilizer type raises ``ValueError``. The message lists the registered
    types.

    Args:
        stabilizer_config: The ``stabilizer:`` block. ``None`` selects plain BGK.
        lattice_config: The configuration of the lattice.
        logger: The process logger.
        context: The context of the run. The model computes on its device.
        lattice: The velocity set. ``None`` makes the component build one from
            ``lattice_config``.
        site: Where a learned model keeps its checkpoints. The default keeps none.

    Returns:
        The model, on the device of ``context``.
    """
    from neurde.solver.lbm.collisions.common.base_stabilizer import LearnedStabilizer

    _load_plugins()
    if stabilizer_config is None:
        return NumericBGK(
            BGKStabilizerConfig(type="bgk"),
            lattice_config,
            lattice=lattice,
            logger=logger,
            context=context,
        )

    stabilizer_cfg = with_resolved_observables(
        stabilizer_config, context.core_observables
    )
    stabilizer_type = stabilizer_cfg.type
    cls = STABILIZER_REGISTRY.get(stabilizer_type)
    if cls is None:
        _raise_unknown_stabilizer_type(stabilizer_type)
    if issubclass(cls, LearnedStabilizer):
        logger.info(f"Building learned stabilizer {stabilizer_type}")
        built = cls(
            model_config=stabilizer_cfg,
            lattice_config=lattice_config,
            lattice=lattice,
            site=site,
            logger=logger,
            context=context,
        )
    else:
        logger.info(f"Building numeric stabilizer {stabilizer_type}")
        built = cls(
            model_config=stabilizer_cfg,
            lattice_config=lattice_config,
            lattice=lattice,
            logger=logger,
            context=context,
        )
    return built


# The built-in entries register as the package is imported, so a registry that a
# caller reads is full (neurde/config/plugins.py).
from neurde.solver.lbm.collisions import plugins as _plugins  # noqa: E402, F401
