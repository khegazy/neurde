# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define GeometricAugmentationConfig, the symmetries that move a train sample.

The flags are separate because DatasetTrainConfig embeds them and
:mod:`neurde.data.augmentation` reads them. Neither owns the other.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict


class GeometricAugmentationConfig(BaseModel):
    """
    The symmetries that randomly move a train sample, each a symmetry of the *case*.

    One random element of the group that these flags enable moves a sample and its
    target together. The pair stays a solution of the same equations.

    The case decides what is allowed, and the flags do not. An axis moves only where it
    is periodic. Axes exchange only where they are periodic and have the same number of
    cells. A forcing, an obstacle or a physics that singles out a direction or a place
    removes the operations it breaks (:mod:`neurde.data.augmentation`). The transform
    drops and logs an enabled operation that the case does not allow. A block that
    leaves nothing to sample is an error.
    """

    model_config = ConfigDict(extra="forbid")

    translate: bool = True
    """Shift by a random number of cells along each periodic axis."""
    flip: bool = True
    """Mirror each periodic axis with probability one half."""
    permute: bool = True
    """Exchange periodic axes of equal size, uniformly over their permutations."""
