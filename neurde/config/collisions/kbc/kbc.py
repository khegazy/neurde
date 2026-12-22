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

from typing import ClassVar, Literal

from pydantic import Field, model_validator

from neurde.config.collisions.common.base_collision import CollisionConfigBase
from neurde.config.collisions.common.moment_bases import MRTBasis
from neurde.config.common.normalization import FrontEndConfig
from neurde.config.components.calculators import DistRef


class KBCCollision(CollisionConfigBase):
    """The entropic multi-relaxation collision, which relaxes at the rate ``gamma``."""

    # The family that selects this config in ``COLLISION_CONFIGS``, with the method.
    type: Literal["KBC"] = "KBC"
    # The moment basis: ``hermite``, the frame of the lattice, or ``central_hermite``.
    basis: Literal[MRTBasis.HERMITE, MRTBasis.CENTRAL_HERMITE]


class LearnedKBCCollision(KBCCollision):
    """
    The fields that every learned KBC collision shares.

    They are its inputs, the front end of its features and the interval of ``gamma``.
    The network outputs a point ``y`` of an unbounded chart of the departure of ``gamma``
    from ``gamma_init`` (``neurde.solver.lbm.collisions.common.chart``). The chart
    saturates at ``gamma_min`` and ``gamma_max``. Its slope at the origin is fitted to the
    ``gamma`` of the teacher, as the centres and scales of the front end are.
    """

    INTERFACE_EXEMPT: ClassVar[frozenset[str]] = frozenset(
        {"front_end.fit_batches", "front_end.cells_per_batch"}
    )
    """
    The settings that a checkpoint can load under a different value of.

    How the front end was fitted does not change the function of the parameters the model
    holds (``neurde.checkpoints.interface``).
    """

    # The populations that form the features, as stored labels or calculators, in
    # channel order. ``None`` adds none.
    input_dists: list[DistRef] | None = None
    # The observables that form the features, after the populations. ``"all"`` takes
    # every observable except the time keys. A name that is no observable falls back to
    # the scalar of that name in ``physics.parameters``. ``None`` adds none.
    input_observables: list[DistRef] | str | None = None
    # The transform of the features before the network, with the size of its fit on the
    # train split. The fit of the chart takes its ``cells_per_batch`` too.
    front_end: FrontEndConfig = Field(default_factory=FrontEndConfig)
    # The lower end of the interval of ``gamma``, which is a rate in units of ``beta``.
    # It lies below ``gamma_init``.
    gamma_min: float = 1.0
    # The ``gamma`` where the network output is zero. A value of 2 is BGK. It lies
    # strictly inside the interval.
    gamma_init: float = 2.0
    # The upper end of the interval of ``gamma``. It lies above ``gamma_init``.
    gamma_max: float = 3.0

    @model_validator(mode="after")
    def _interval_surrounds_the_centre(self) -> LearnedKBCCollision:
        if not self.gamma_min < self.gamma_init < self.gamma_max:
            raise ValueError(
                "gamma_init must lie strictly inside [gamma_min, gamma_max], "
                f"got {self.gamma_min}, {self.gamma_init}, {self.gamma_max}"
            )
        return self
