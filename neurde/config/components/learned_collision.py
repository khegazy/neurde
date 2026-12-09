# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define LearnedCollisionConfig and learned_collision_name for a learned collision.

``LearnedCollisionConfig`` is the ``model.collision.<label>`` block, and
``learned_collision_name`` names its weights. The file is separate so that the LBM
solver and the learned collision import it without loading ModelConfig.

The network is the symmetric, conserving MLP of [@Corbetta2023]. See
:mod:`neurde.solver.lbm.collisions.learned.relaxation` for what each choice does.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


def learned_collision_name(label: str) -> str:
    """
    Name the learned collision of a population.

    A run's ``weights``, a checkpoint directory and an interface use the name.

    Args:
        label: The label of the population, such as ``F``.

    Returns:
        The name ``collision_<label>``.
    """
    return f"collision_{label}"


class LearnedCollisionConfig(BaseModel):
    """
    The learned collision of one unsigned scalar population.

    It replaces the collision of the case.
    """

    model_config = ConfigDict(extra="forbid")

    hidden: list[int] = Field(default=[50, 50, 50], min_length=1)
    """
    The widths of the hidden layers.

    The input and output have the lattice's ``Q``.
    """
    # The activation after each hidden layer. The output layer has none.
    activation: Literal["relu", "gelu", "tanh", "selu"] = "relu"
    bias: bool = True
    """
    Whether the layers have biases.

    The reference has none. The parameter count of learned closure includes them.
    """
    softmax: bool = False
    """A softmax output (positive, sums to one) in place of a linear one."""
    correct: bool = True
    """Restore the conserved moments by the smallest change to the output."""
    symmetrize: bool = True
    """Average the network over the isometries that map the velocity set onto itself."""
