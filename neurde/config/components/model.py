# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define ModelConfig, the schema of ``models/<name>.yaml``.

A model holds closures and learned collisions keyed by population, plus the stabilizer.
This file is separate because a model names no case, and
:mod:`neurde.runtime.hydra.task_recipe` lays it over any case.

A model file lists the closures and the collisions it learns, per population, and the
stabilizer it deploys. Every other closure, collision and stabilizer of a case stays
the case's own (its ``simulate_*`` and ``collision``). A run is therefore the case's
numerics with the learned parts of the model laid over them.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict

from neurde.config.components.closure_base import ClosureConfig
from neurde.config.components.learned_collision import LearnedCollisionConfig
from neurde.config.components.stabilizer import StabilizerConfig


class ModelConfig(BaseModel):
    """The learned part of a run, as ``models/<name>.yaml`` defines it."""

    model_config = ConfigDict(extra="forbid")

    equilibrium_closure: dict[str, ClosureConfig] | None = None
    """Closures keyed by the population label (``F``, ``G``, ``Gmag``) they replace."""
    collision: dict[str, LearnedCollisionConfig] | None = None
    """Learned collisions keyed by the population label (``F``, ``G``) they replace."""
    stabilizer: StabilizerConfig | None = None
    """The stabilizer, which replaces the case's collision stabilizer."""
