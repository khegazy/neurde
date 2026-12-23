# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define FilterConfigBase, FILTER_CONFIGS and FilterConfig, the configs of a collision filter.

A filter block is ``{type, <the filter's fields>}``. Each filter config registers with
``FILTER_CONFIGS`` under its ``type``, so a type that no class has is refused, and a key
that the class does not read is refused. Every collision config holds one optional
``filter`` block (:class:`~neurde.config.collisions.common.base_collision.CollisionConfigBase`).
"""

from __future__ import annotations

from typing import Annotated

from pydantic import BaseModel, BeforeValidator, ConfigDict, SerializeAsAny

from neurde.config.components.calculators import DistRef
from neurde.config.variants import Variants


class FilterConfigBase(BaseModel):
    """The field that every filter config has: the tag that names it."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    type: str
    """Which filter: the tag of the class that reads the block."""

    @property
    def input_dists(self) -> list[DistRef]:
        """
        The population entries that the filter reads, for the dataset of a collision task.

        The recipe of a collision task keeps those that are population labels of the
        physics (``neurde.runtime.hydra.task_recipe``). The default reads none.
        """
        return []


FILTER_CONFIGS = Variants("filter", FilterConfigBase)
"""The models of a ``filter:`` block by ``type``: a filter registers its own."""


FilterConfig = Annotated[
    SerializeAsAny[FilterConfigBase], BeforeValidator(FILTER_CONFIGS.validate)
]
"""A ``filter:`` block of any kind: the model that its ``type`` selects."""
