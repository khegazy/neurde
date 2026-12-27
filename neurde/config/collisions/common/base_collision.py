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
from neurde.config.common.normalization import (
    NormalizationConfig,
    RobustAsinhConfig,
)
from neurde.config.components.calculators import DistRef
from neurde.config.variants import Variants


class CollisionConfigBase(BaseModel):
    """The fields that every collision config has: its pair of tags and its filter."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    INTERFACE_EXEMPT: ClassVar[frozenset[str]] = frozenset(
        {"filter", "evaluate_on_filtered"}
    )
    """
    The settings that a checkpoint can load under a different value of.

    Where a network acts, and whether it is handed those cells alone, does not change
    the function of the parameters it holds (``neurde.checkpoints.interface``).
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
    evaluate_on_filtered: bool = False
    """
    Whether the collision computes its acting cells alone, gathered from the grid.

    ``False`` computes every cell and keeps the values of the acting cells, which gives
    the same result. ``True`` does less work under a filter that keeps few cells, but
    the number of acting cells is known only at run time, so a compiled step splits
    there. A method that runs outside the compiler defaults to ``True``. A class that
    never accepts a filter refuses ``True``. A class that refuses a filter for some
    configs only (MRT with ``sigma``, the limiter in the ``median`` mode) computes every
    cell for them, whatever the field says.
    """


class LearnedScaleCollision(CollisionConfigBase):
    """
    The fields that every learned collision with a bounded scale shares.

    The learned entropic BGK and KBC configs extend it, after their family's config, so
    that the family's ``type`` is theirs. They are its inputs, the feature normalization
    of its network and the check of the interval of its scale. Each family names its own
    fields of the interval in :attr:`SCALE_FIELDS`. The network of most models writes the
    normalized departure of the scale from its initial value. The feature normalization
    maps it back to the departure, with statistics that are fitted to the scale of the
    teacher, and ``neurde.utils.ml.layers.bound_to_interval`` keeps the scale inside the
    interval.
    """

    INTERFACE_EXEMPT: ClassVar[frozenset[str]] = (
        CollisionConfigBase.INTERFACE_EXEMPT
        | {
            "fit_batches",
            "cells_per_batch",
        }
    )
    """
    The settings that a checkpoint can load under a different value of.

    The size of the fit of the feature normalization does not change the function of the parameters the model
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
    # The normalization of the features that the network reads, and of what it writes.
    feature_normalization: NormalizationConfig = Field(
        default_factory=RobustAsinhConfig
    )
    denormalize_output: bool = True
    """
    Whether the feature normalization also denormalizes what the network writes.

    If ``False``, the network writes the departure of the scale as it is.
    """
    # The number of train batches that the fit of the feature normalization reads.
    fit_batches: int = Field(default=16, ge=1)
    # The number of random cells that the fit keeps of each of these batches.
    cells_per_batch: int = Field(default=1 << 16, ge=1)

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
