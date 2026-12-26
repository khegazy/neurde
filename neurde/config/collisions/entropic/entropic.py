# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define EntropicBGKCollision and LearnedEntropicBGKCollision, the entropic config bases.

Neither is registered: an entropic block names its method, and each method's config
subclasses one of them. The numeric methods (``numeric/``) subclass
``EntropicBGKCollision``. The learned methods (``learned/``) subclass
``LearnedEntropicBGKCollision``, which holds the fields that every learned scale shares.
"""

from __future__ import annotations

from typing import ClassVar, Literal

from neurde.config.collisions.common.base_collision import (
    CollisionConfigBase,
    LearnedScaleCollision,
)


class EntropicBGKCollision(CollisionConfigBase):
    """The BGK collision with the rate ``alpha / (2 tau)`` that its method sets."""

    # The family that selects this config in ``COLLISION_CONFIGS``, with the method.
    type: Literal["entropic"] = "entropic"


class LearnedEntropicBGKCollision(EntropicBGKCollision, LearnedScaleCollision):
    """
    The fields that every learned entropic collision shares.

    They are those of every learned scale (:class:`LearnedScaleCollision`) and the
    interval of the scale ``alpha``. The network of most models writes the
    normalized departure of ``alpha`` from ``alpha_init``. The ``deq`` and
    ``paper_entropy_root_deq`` models iterate on ``alpha`` itself. They start at
    ``alpha_init``, clamp each iterate to the interval, and fix ``denormalize_output`` to
    ``False``.
    """

    SCALE_FIELDS = ("alpha_min", "alpha_init", "alpha_max")

    reads_equilibrium: ClassVar[bool] = False
    """
    Whether the model solves the entropy balance of its first population.

    Such a model reads the first population of ``input_dists`` and its equilibrium
    (``Feq`` of ``F``) from each batch, whether or not the equilibrium is one of its
    features.
    """

    # The lower end of the interval of the scale ``alpha``, which is dimensionless. It
    # lies below ``alpha_init``.
    alpha_min: float = 1.0
    # The scale where the model output is zero. The DEQ types start their solve there.
    # A value of 2 is plain BGK, which the cells outside a filter take whatever this
    # value is. It lies strictly inside the interval.
    alpha_init: float = 2.0
    # The upper end of the interval of the scale. It lies above ``alpha_init``.
    alpha_max: float = 3.0
