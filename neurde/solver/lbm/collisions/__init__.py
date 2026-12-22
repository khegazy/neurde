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
families register through ``plugins.py``, by the ``(type, method)`` of the run's
collision block.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Never

import torch

from neurde.checkpoints.site import NO_CHECKPOINTS, CheckpointSite
from neurde.config.collisions.common.base_collision import CollisionConfigBase
from neurde.config.common.lattice import LatticeConfig
from neurde.config.components.stabilizer import BGKStabilizerConfig
from neurde.config.plugins import ensure_package_plugins, unknown_tag_message
from neurde.lattice import Lattice
from neurde.solver.base.input_spec import with_resolved_observables
from neurde.solver.base.learned import LearnedComponent
from neurde.solver.lbm.collisions.common.base_collision import BaseCollision
from neurde.solver.lbm.collisions.common.base_stabilizer import (
    BaseStabilizer,
    LearnedStabilizer,
)
from neurde.solver.lbm.collisions.common.collision_registry import (
    COLLISION_REGISTRY,
    list_collision_types,
)
from neurde.solver.lbm.collisions.common.numeric_bgk import NumericBGK
from neurde.solver.lbm.collisions.entropic.entropic import EntropicBGK
from neurde.solver.lbm.collisions.kbc.kbc import KBC
from neurde.utils.fs import PathLike

if TYPE_CHECKING:
    from pydantic import BaseModel

    from neurde.config.components.training import ComponentTrainConfig
    from neurde.context.context import NeurdeContext
    from neurde.logging import NeurdeProcessLog


def _load_plugins() -> None:
    """Import ``plugins.py`` once, so that its register decorators run."""
    ensure_package_plugins(__name__)


def _raise_unknown_collision(key: tuple[str, str | None], kind: str) -> Never:
    raise ValueError(
        unknown_tag_message(
            f"{kind} (type, method)",
            key,
            [f"({t}, {m})" for t, m in list_collision_types()],
        )
    )


def get_collision(
    collision_config: CollisionConfigBase,
    *,
    context: NeurdeContext,
    logger: NeurdeProcessLog,
    lattices: Mapping[str, Lattice] | None = None,
) -> BaseCollision[Any]:
    """
    Build the collision operator that a config names.

    A block of ``type: entropic`` or ``KBC`` builds :class:`EntropicBGK` or :class:`KBC`,
    whatever its method: the method is the stabilizer, which :func:`get_stabilizer`
    builds. Any other block builds the class registered under ``(type, None)``. An
    unknown ``type`` raises ``ValueError``. The message lists the registered pairs.

    Args:
        collision_config: The run's ``collision:`` block.
        context: The context of the run. The collision computes on its device and
            declares its variables in it.
        logger: The process logger.
        lattices: The lattice of each population, by label. ``None`` for a collision
            that needs none.

    Returns:
        The collision.
    """
    _load_plugins()
    key = (collision_config.type, None)
    collision_class = {"entropic": EntropicBGK, "KBC": KBC}.get(
        collision_config.type, COLLISION_REGISTRY.get(key)
    )
    if collision_class is None or not issubclass(collision_class, BaseCollision):
        _raise_unknown_collision(key, "collision")
    return collision_class(
        collision_config, context=context, logger=logger, lattices=lattices
    )


def get_stabilizer(
    collision_config: CollisionConfigBase | None,
    lattice_config: LatticeConfig,
    *,
    logger: NeurdeProcessLog,
    context: NeurdeContext,
    lattice: Lattice | None = None,
    site: CheckpointSite = NO_CHECKPOINTS,
) -> BaseStabilizer[Any]:
    """
    Build the stabilizer of a collision block, the class of its ``(type, method)``.

    A block with no method, or ``None``, gives :class:`NumericBGK`, the scale of plain
    BGK. The component sizes itself from ``context.grid``. The value
    ``input_observables: all`` resolves to ``context.core_observables``. A learned model
    keeps its weights in the directory that ``site`` names. A numeric model has none. A
    pair that names no stabilizer raises ``ValueError``. The message lists the
    registered pairs.

    Args:
        collision_config: The run's ``collision:`` block. ``None`` selects plain BGK.
        lattice_config: The configuration of the lattice.
        logger: The process logger.
        context: The context of the run. The model computes on its device.
        lattice: The velocity set. ``None`` makes the component build one from
            ``lattice_config``.
        site: Where a learned model keeps its checkpoints. The default keeps none.

    Returns:
        The model, on the device of ``context``.
    """
    _load_plugins()
    if collision_config is None or collision_config.method is None:
        return NumericBGK(
            BGKStabilizerConfig(),
            lattice_config,
            lattice=lattice,
            logger=logger,
            context=context,
        )

    stabilizer_cfg = with_resolved_observables(
        collision_config, context.core_observables
    )
    key = (stabilizer_cfg.type, stabilizer_cfg.method)
    cls = COLLISION_REGISTRY.get(key)
    if cls is None or not issubclass(cls, BaseStabilizer):
        _raise_unknown_collision(key, "stabilizer")
    if issubclass(cls, LearnedStabilizer):
        logger.info(f"Building learned stabilizer {key}")
        built = cls(
            model_config=stabilizer_cfg,
            lattice_config=lattice_config,
            lattice=lattice,
            site=site,
            logger=logger,
            context=context,
        )
    else:
        logger.info(f"Building numeric stabilizer {key}")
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
