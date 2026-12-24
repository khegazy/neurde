# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define the collision config bases, COLLISION_CONFIGS and CollisionConfig.

A collision block is ``{type, method, <the method's fields>}``. ``type`` names the
collision family and ``method`` the way its missing piece is computed, such as the Newton
solve of the entropic scale. BGK and MRT have no method. Each config class registers with
``COLLISION_CONFIGS`` under its pair ``(type, method)``, so a pair that no class has is
refused, and a key that the class does not read is refused. A plugin adds a collision by
registering its config there, beside its class.

The collision classes in ``neurde.solver.lbm.collisions``, ``case_models`` and the model
file import the schema. It sits in the config layer, below the solver.
"""

from __future__ import annotations

from typing import Annotated, ClassVar, Self

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    SerializeAsAny,
    model_validator,
)

from neurde.config.collisions.filters.base_filter import FilterConfig
from neurde.config.common.normalization import FrontEndConfig
from neurde.config.components.calculators import DistRef
from neurde.config.variants import Variants


class CollisionConfigBase(BaseModel):
    """The fields that every collision config has: its pair of tags and its filter."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    INTERFACE_EXEMPT: ClassVar[frozenset[str]] = frozenset({"filter"})
    """
    The settings that a checkpoint can load under a different value of.

    Where a network acts does not change the function of the parameters it holds
    (``neurde.checkpoints.interface``).
    """

    type: str
    """Which collision: the family of the class that reads the block."""
    method: str | None = None
    """
    How the collision computes what it needs, such as its scale.

    ``None`` for a collision that has one way only (BGK, MRT).
    """
    filter: FilterConfig | None = None
    """
    The cells where the collision computes what departs from BGK.

    The other cells take the value of the collision type without being computed.
    ``None`` means every cell. A collision class that cannot skip a cell refuses a filter
    (``BaseCollision.check_filter``).
    """


class LearnedScaleCollision(CollisionConfigBase):
    """
    The fields that every learned collision with a bounded scale shares.

    The learned entropic BGK and KBC configs extend it, after their family's config, so
    that the family's ``type`` is theirs. They are its inputs, the front end of its
    features and the check of the interval of its scale. Each family names its own fields
    of the interval in :attr:`SCALE_FIELDS`. Most models output a point ``y`` of an
    unbounded chart of the departure of the scale from its initial value
    (``neurde.solver.lbm.collisions.common.learned_scale``). The chart saturates at the
    ends of the interval. Its slope at the origin is fitted to the scale of the teacher,
    as the centres and scales of the front end are.
    """

    INTERFACE_EXEMPT: ClassVar[frozenset[str]] = (
        CollisionConfigBase.INTERFACE_EXEMPT
        | {
            "front_end.fit_batches",
            "front_end.cells_per_batch",
        }
    )
    """
    The settings that a checkpoint can load under a different value of.

    How the front end was fitted does not change the function of the parameters the model
    holds, nor does the filter (``neurde.checkpoints.interface``).
    """

    SCALE_FIELDS: ClassVar[tuple[str, str, str]]
    """The names of the fields of the lower end, initial value and upper end of the scale."""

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

    @property
    def scale_bounds(self) -> tuple[float, float, float]:
        """The lower end, the initial value and the upper end of the scale interval."""
        lower, init, upper = (getattr(self, name) for name in self.SCALE_FIELDS)
        return lower, init, upper

    @model_validator(mode="after")
    def _interval_surrounds_the_centre(self) -> Self:
        lower, init, upper = self.scale_bounds
        if not lower < init < upper:
            lower_name, init_name, upper_name = self.SCALE_FIELDS
            raise ValueError(
                f"{init_name} must lie strictly inside [{lower_name}, {upper_name}], "
                f"got {lower}, {init}, {upper}"
            )
        return self


class NumericCollision:
    """
    Marks a collision config that a case may state.

    A numeric collision has no learned parameters, so it describes a simulation. A
    learned one is a model's (``model.collision``). A config joins the case's block by
    extending the marker.
    """


COLLISION_CONFIGS = Variants("collision", CollisionConfigBase, tags=("type", "method"))
"""The models of a ``collision:`` block by ``(type, method)``: a collision registers its own."""


CollisionConfig = Annotated[
    SerializeAsAny[CollisionConfigBase],
    BeforeValidator(COLLISION_CONFIGS.validate),
]
"""
A ``collision:`` block of any kind, numeric or learned.

The collision is the model that its ``(type, method)`` selects among
:data:`COLLISION_CONFIGS`, which the built-in collisions fill and a plugin adds to.
"""
