# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define LearnedRelaxationRateCollision, the base of the configs of a learned rate.

It is not registered: a block names its method, such as ``tau_net``, and the method's
config subclasses it.
"""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from neurde.config.collisions.common.base_collision import CollisionConfigBase
from neurde.config.common.normalization import (
    NoNormalizationConfig,
    NormalizationConfig,
)
from neurde.config.components.calculators import DistRef


class LearnedRelaxationRateCollision(CollisionConfigBase):
    """
    A collision that relaxes as BGK does, at a rate a network predicts per cell.

    The rate replaces BGK's ``1 / tau``. The fields are the inputs of the network and the
    normalization of its features.
    """

    # The family that selects this config in ``COLLISION_CONFIGS``, with the method.
    type: Literal["learned_relaxation_rate"] = "learned_relaxation_rate"
    # The populations that form the features, as stored labels or calculators, in
    # channel order. ``None`` adds none.
    input_dists: list[DistRef] | None = None
    # The observables that form the features, after the populations. ``"all"`` takes
    # every observable except the time keys. A name that is no observable falls back to
    # the scalar of that name in ``physics.parameters``, such as the ``porosity`` of a
    # homogenized medium. ``None`` adds none.
    input_observables: list[DistRef] | str | None = None
    # The normalization of the features that the network reads. The collision cannot train
    # alone, so no pre-pass fits a scheme that needs one.
    feature_normalization: NormalizationConfig = Field(
        default_factory=NoNormalizationConfig
    )
