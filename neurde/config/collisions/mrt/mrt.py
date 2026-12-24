# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define MRTCollision, the config of the MRT collision.

It registers with ``COLLISION_CONFIGS`` as ``("MRT", None)``. Each ``(type, method)`` has its
own module, so that the config tree mirrors the solver's ``collisions/`` tree.
"""

from __future__ import annotations

from typing import Literal, Self

from pydantic import model_validator

from neurde.config.collisions.common.base_collision import (
    COLLISION_CONFIGS,
    CollisionConfigBase,
    NumericCollision,
)
from neurde.config.collisions.common.moment_bases import MRTBasis


@COLLISION_CONFIGS.register
class MRTCollision(CollisionConfigBase, NumericCollision):
    """The collision that relaxes the moments of the populations at their own rates."""

    # The tag that selects this config in ``COLLISION_CONFIGS``.
    type: Literal["MRT"] = "MRT"
    # The moment basis.
    basis: MRTBasis
    # The relaxation rate of the ghost modes, in ``(0, 2)``. Unset means 1, which
    # projects them out (the regularized collision). ``"shear"`` relaxes them like the
    # stress, which is BGK. Unset fields stay out of the config's hash.
    ghost_rate: float | Literal["shear"] | None = None
    # Hermite bases: the rate of every ghost mode of a Hermite order, over
    # ``ghost_rate`` ([@Shan2007]: one relaxation time per order). The modes of
    # an order are equivalent on an isotropic lattice and relax together, so no mode of
    # an order can differ from another. Each rate lies in ``(0, 2)``. The physics sets
    # the rate of the orders up to 2.
    order_rates: dict[int, float] | None = None
    # Orthogonal basis: the rate of single modes by name, over ``ghost_rate``. The
    # modes are the ghost modes and the bulk mode ``e``. Each rate lies in ``(0, 2)``.
    rates: dict[str, float] | None = None
    # Central Hermite basis: the weight, in ``[0, 1]``, of the stress of the
    # populations against the stress of the finite-difference strain rate. The blend is
    # the stress that the collision relaxes (the hybrid recursive regularized collision
    # of [@Jacob2018, Eq. 31]). A value of 1 is the collision
    # without the finite-difference part. That part adds a k^4 damping that stays finite
    # as ``time_scale`` tends to 1/2. The damping is negative above 1
    # (``docs/lattice-boltzmann/collisions.qmd``). The part needs a periodic domain
    # without obstacles.
    sigma: float | None = None

    @model_validator(mode="after")
    def _rates_and_weight_belong_to_their_basis(self) -> Self:
        orthogonal = self.basis == MRTBasis.ORTHOGONAL
        if self.rates is not None and not orthogonal:
            raise ValueError(
                "collision.rates names single modes and is for the orthogonal basis; "
                "the Hermite bases take collision.order_rates."
            )
        if self.order_rates is not None and orthogonal:
            raise ValueError(
                "collision.order_rates is for the Hermite bases; the orthogonal basis "
                "takes collision.rates."
            )
        if self.sigma is not None:
            if self.basis != MRTBasis.CENTRAL_HERMITE:
                raise ValueError(
                    "collision.sigma hybridises the stress the central Hermite basis "
                    "regularizes (recursive regularized): set basis: central_hermite."
                )
            if not 0.0 <= self.sigma <= 1.0:
                raise ValueError(
                    f"collision.sigma must lie in [0, 1]; got {self.sigma}."
                )
        stated = [] if self.ghost_rate in (None, "shear") else [self.ghost_rate]
        stated += list((self.rates or {}).values())
        stated += list((self.order_rates or {}).values())
        if any(not 0.0 < rate < 2.0 for rate in stated):
            raise ValueError(f"MRT rates must lie in (0, 2); got {stated}.")
        return self
