# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define KBCCollision, the base of the configs of the KBC collision.

It is not registered: a KBC block names its method, and each method's config subclasses
it (``numeric/``).
"""

from __future__ import annotations

from typing import Literal

from neurde.config.collisions.common.base_collision import CollisionConfigBase
from neurde.config.collisions.common.moment_bases import MRTBasis


class KBCCollision(CollisionConfigBase):
    """The entropic multi-relaxation collision, which relaxes at the rate ``gamma``."""

    # The family that selects this config in ``COLLISION_CONFIGS``, with the method.
    type: Literal["KBC"] = "KBC"
    # The moment basis: ``hermite``, the frame of the lattice, or ``central_hermite``.
    basis: Literal[MRTBasis.HERMITE, MRTBasis.CENTRAL_HERMITE]
