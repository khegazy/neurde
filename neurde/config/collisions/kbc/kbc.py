# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define KBCCollision and LearnedKBCCollision, the bases of the configs of KBC.

Neither is registered: a KBC block names its method, and each method's config subclasses
one of them. The closed form (``numeric/``) subclasses ``KBCCollision``. The learned
methods (``learned/``) subclass ``LearnedKBCCollision``, which holds the fields that every
learned ``gamma`` shares.
"""

from __future__ import annotations

from typing import Literal

from neurde.config.collisions.common.base_collision import (
    CollisionConfigBase,
    LearnedScaleCollision,
)
from neurde.config.collisions.common.moment_bases import MRTBasis


class KBCCollision(CollisionConfigBase):
    """The entropic multi-relaxation collision, which relaxes at the rate ``gamma``."""

    # The family that selects this config in ``COLLISION_CONFIGS``, with the method.
    type: Literal["KBC"] = "KBC"
    # The moment basis: ``hermite``, the frame of the lattice, or ``central_hermite``.
    basis: Literal[MRTBasis.HERMITE, MRTBasis.CENTRAL_HERMITE]


class LearnedKBCCollision(KBCCollision, LearnedScaleCollision):
    """
    The fields that every learned KBC collision shares.

    They are those of every learned scale (:class:`LearnedScaleCollision`) and the
    interval of ``gamma``. The network writes the normalized departure of ``gamma`` from
    ``gamma_init``, and ``gamma`` stays between ``gamma_min`` and ``gamma_max``.
    """

    SCALE_FIELDS = ("gamma_min", "gamma_init", "gamma_max")

    # The lower end of the interval of ``gamma``, which is a rate in units of ``beta``.
    # It lies below ``gamma_init``.
    gamma_min: float = 1.0
    # The ``gamma`` where the network output is zero. A value of 2 is BGK. It lies
    # strictly inside the interval.
    gamma_init: float = 2.0
    # The upper end of the interval of ``gamma``. It lies above ``gamma_init``.
    gamma_max: float = 3.0
