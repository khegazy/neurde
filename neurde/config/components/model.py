# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define ModelConfig, the schema of ``models/<name>.yaml``.

A model holds closures keyed by population, plus a collision block. This file is separate
because a model names no case, and :mod:`neurde.runtime.hydra.task_recipe` lays it over
any case.

A model file lists the closures it learns, per population, and the collision it deploys.
Every other closure of a case stays the case's own, and the case's collision stands when
the model states none. A run is therefore the case's numerics with the learned parts of
the model laid over them.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict

from neurde.config.collisions.common.base_collision import CollisionConfig
from neurde.config.components.closure_base import ClosureConfig


class ModelConfig(BaseModel):
    """The learned part of a run, as ``models/<name>.yaml`` defines it."""

    model_config = ConfigDict(extra="forbid")

    equilibrium_closure: dict[str, ClosureConfig] | None = None
    """Closures keyed by the population label (``F``, ``G``, ``Gmag``) they replace."""
    collision: CollisionConfig | None = None
    """
    The collision that the model deploys, ``{type, method, ...}``, which replaces the
    case's. A fully learned collision (``type: learned``) names the populations it
    relaxes, and the case's collision relaxes the others.
    """
