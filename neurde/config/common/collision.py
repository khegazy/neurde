# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define CollisionConfigBase, its models and CollisionConfig, the ``collision:`` block.

A collision has one config model, registered with ``COLLISION_CONFIGS`` under its
``type``: ``BGK``, ``entropic_BGK``, ``MRT`` or ``KBC``. A model holds the fields that
its collision reads, so a key that the collision does not read is refused. Each model
lists the stabilizers that it takes in ``STABILIZERS_TAKEN``. A plugin adds a collision
by registering its config model there, beside its class.

The collision classes in ``neurde.solver.lbm.collisions`` and ``case_models`` import the
schema. It sits in the config layer, below the solver.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Annotated, ClassVar, Literal, Self

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    SerializeAsAny,
    model_validator,
)

from neurde.config.components.stabilizer import NumericStabilizerConfig
from neurde.config.variants import Variants


class MRTBasis(StrEnum):
    """
    The moments that an MRT or KBC collision relaxes.

    ``neurde/solver/lbm/collisions/common/moment_bases.py`` builds them.
    """

    HERMITE = "hermite"
    CENTRAL_HERMITE = "central_hermite"
    ORTHOGONAL = "orthogonal"


class CollisionConfigBase(BaseModel):
    """
    The fields that every collision config has: the tag that names it and a stabilizer.

    The stabilizer is the rule that sets the scale the collision relaxes with, from the
    departure of the populations from equilibrium. Only a collision that reads a scale
    takes one, and a model lists the types it takes in ``STABILIZERS_TAKEN``.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    STABILIZERS_TAKEN: ClassVar[frozenset[str]] = frozenset()
    """
    The stabilizer types that this collision takes.

    A collision that reads no scale takes none. It relaxes with the time scale of the
    physics, so a stabilizer would be discarded. The scale of another collision would
    run and give a wrong result. An entropic ``alpha`` read as the ``gamma`` of KBC is
    the relaxation of the whole departure. A collision that states no scale relaxes at
    the scale of plain BGK, ``alpha = gamma = 2``.
    """

    type: str
    """Which collision: the tag of the class that reads the block."""
    # The rule that sets the scale the collision relaxes with (the entropic ``alpha`` of
    # ``entropic_BGK``, the ``gamma`` of KBC). Absent means the scale of plain BGK, 2.
    # It is one of ``STABILIZERS_TAKEN``.
    stabilizer: NumericStabilizerConfig | None = None

    @model_validator(mode="after")
    def _a_collision_takes_the_stabilizer_it_is_given(self) -> Self:
        if self.stabilizer is None:
            return self
        kind = self.stabilizer.type
        if not self.STABILIZERS_TAKEN:
            raise ValueError(
                f"The {self.type} collision relaxes with the physics' time scale and "
                f"discards a stabilizer ({kind!r}). Use the entropic_BGK or KBC "
                "collision with it."
            )
        if kind not in self.STABILIZERS_TAKEN:
            raise ValueError(
                f"The {self.type} collision takes its stabilizer from "
                f"{sorted(self.STABILIZERS_TAKEN)}, and {kind!r} computes the scale of "
                "another collision (collision.stabilizer)."
            )
        return self


COLLISION_CONFIGS = Variants("collision", CollisionConfigBase)
"""The models of ``case.collision`` by ``type``: a collision registers its own."""


@COLLISION_CONFIGS.register
class BGKCollision(CollisionConfigBase):
    """The collision that relaxes each population toward equilibrium at ``1 / tau``."""

    # The tag that selects this config in ``COLLISION_CONFIGS``.
    type: Literal["BGK"] = "BGK"


@COLLISION_CONFIGS.register
class EntropicBGKCollision(CollisionConfigBase):
    """The BGK collision with the rate ``alpha / (2 tau)`` that its stabilizer sets."""

    STABILIZERS_TAKEN: ClassVar[frozenset[str]] = frozenset(
        {"entropic", "piecewise", "entropy_limiter"}
    )

    # The tag that selects this config in ``COLLISION_CONFIGS``.
    type: Literal["entropic_BGK"] = "entropic_BGK"


@COLLISION_CONFIGS.register
class KBCCollision(CollisionConfigBase):
    """The entropic multi-relaxation collision, which relaxes at the rate ``gamma``."""

    STABILIZERS_TAKEN: ClassVar[frozenset[str]] = frozenset({"kbc"})

    # The tag that selects this config in ``COLLISION_CONFIGS``.
    type: Literal["KBC"] = "KBC"
    # The moment basis: ``hermite``, the frame of the lattice, or ``central_hermite``.
    basis: Literal[MRTBasis.HERMITE, MRTBasis.CENTRAL_HERMITE]


@COLLISION_CONFIGS.register
class MRTCollision(CollisionConfigBase):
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


CollisionConfig = Annotated[
    SerializeAsAny[CollisionConfigBase],
    BeforeValidator(COLLISION_CONFIGS.validate),
]
"""
The ``collision:`` block of a case.

The collision is the model that its ``type`` selects among :data:`COLLISION_CONFIGS`,
which the built-in collisions fill and a plugin adds to.
"""
