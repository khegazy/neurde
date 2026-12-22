# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define learned_collision_name, the name of the weights of a learned collision.

The file is separate so that the LBM solver and the run config import it without loading
ModelConfig.
"""

from __future__ import annotations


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
