# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define CorbettaCollision, registered as ``("learned", "corbetta")``.

The network is the symmetric, conserving MLP of [@Corbetta2023]. See
:mod:`neurde.solver.lbm.collisions.learned.relaxation` for what each choice does. One set
of settings holds for every population that the block names.
"""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from neurde.config.collisions.common.base_collision import COLLISION_CONFIGS
from neurde.config.collisions.learned.learned_collisions import FullyLearnedCollision


@COLLISION_CONFIGS.register
class CorbettaCollision(FullyLearnedCollision):
    """The learned collision of unsigned scalar populations, one network each."""

    # The method that selects this class in ``COLLISION_CONFIGS``, with its type.
    method: Literal["corbetta"] = "corbetta"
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
