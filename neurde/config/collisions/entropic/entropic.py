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

from pydantic import Field, model_validator

from neurde.config.collisions.common.base_collision import CollisionConfigBase
from neurde.config.common.normalization import FrontEndConfig
from neurde.config.components.calculators import DistRef


class EntropicBGKCollision(CollisionConfigBase):
    """The BGK collision with the rate ``alpha / (2 tau)`` that its method sets."""

    # The family that selects this config in ``COLLISION_CONFIGS``, with the method.
    type: Literal["entropic"] = "entropic"


class LearnedEntropicBGKCollision(EntropicBGKCollision):
    """
    The fields that every learned entropic collision shares.

    They are its inputs, the front end of its features and the interval of its scale.
    Most models output a point ``y`` of an unbounded chart of the departure of the scale
    from ``alpha_init`` (``neurde.solver.lbm.collisions.common.chart``). The chart
    saturates at ``alpha_min`` and ``alpha_max``. Its slope at the origin is fitted to
    the scale of the teacher, as the centres and scales of the front end are. The
    ``deq`` and ``paper_entropy_root_deq`` models build the chart but do not use it.
    They start at ``alpha_init`` and clamp each iterate to the interval. The chart is
    built in one place, the common base class, so that every learned model holds one and
    the code that fits it needs no case for a model without it. These two ignore it.
    """

    INTERFACE_EXEMPT: ClassVar[frozenset[str]] = frozenset(
        {"front_end.fit_batches", "front_end.cells_per_batch"}
    )
    """
    The settings that a checkpoint can load under a different value of.

    How the front end was fitted does not change the function of the parameters the model
    holds (``neurde.checkpoints.interface``).
    """

    reads_equilibrium: ClassVar[bool] = False
    """
    Whether the model solves the entropy balance of its first population.

    Such a model reads the equilibrium of that population (``Feq`` of ``F``) from each
    batch, whether or not the equilibrium is one of its features.
    """

    # The populations that form the features, as stored labels or calculators, in
    # channel order. ``None`` adds none. The DEQ types read the first one and its
    # equilibrium.
    input_dists: list[DistRef] | None = None
    # The observables that form the features, after the populations. ``"all"`` takes
    # every observable except the time keys. A name that is no observable falls back to
    # the scalar of that name in ``physics.parameters``. ``None`` adds none.
    input_observables: list[DistRef] | str | None = None
    # The transform of the features before the network, with the size of its fit on the
    # train split. The fit of the chart takes its ``cells_per_batch`` too.
    front_end: FrontEndConfig = Field(default_factory=FrontEndConfig)
    # The lower end of the interval of the scale ``alpha``, which is dimensionless. It
    # lies below ``alpha_init``.
    alpha_min: float = 1.0
    # The scale where the model output is zero. The DEQ types start their solve there,
    # and the ``mlp`` type with a filter keeps it in the cells outside the filter. A
    # value of 2 is plain BGK. It lies strictly inside the interval.
    alpha_init: float = 2.0
    # The upper end of the interval of the scale. It lies above ``alpha_init``.
    alpha_max: float = 3.0

    @model_validator(mode="after")
    def _interval_surrounds_the_centre(self) -> LearnedEntropicBGKCollision:
        if not self.alpha_min < self.alpha_init < self.alpha_max:
            raise ValueError(
                "alpha_init must lie strictly inside [alpha_min, alpha_max], "
                f"got {self.alpha_min}, {self.alpha_init}, {self.alpha_max}"
            )
        return self
