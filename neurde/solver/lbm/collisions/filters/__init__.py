# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The filters of a collision: one class per file, registered by name.

A filter selects the cells where a collision keeps what departs from BGK; the others take
the value of its type (``BaseCollision.acting_cells``). The collision's config says
whether it computes the selected cells alone (``evaluate_on_filtered``). The general filters live
here, and ``plugins.py`` imports them. A filter written for one collision family lives in
``collisions/<family>/filters/``, sets ``applies_to`` to the family's base, and registers
with the same decorator; ``collisions/plugins.py`` imports it. The configs are in
``neurde/config/collisions/filters/``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from neurde.config.collisions.filters.base_filter import FilterConfigBase
from neurde.config.plugins import ensure_package_plugins, unknown_tag_message
from neurde.solver.lbm.collisions.filters.base_filter import BaseFilter
from neurde.solver.lbm.collisions.filters.filter_registry import (
    FILTER_REGISTRY,
    list_filter_types,
)

if TYPE_CHECKING:
    from neurde.solver.lbm.collisions.common.base_collision import BaseCollision


def filter_class(config: FilterConfigBase) -> type[BaseFilter[Any]]:
    """
    Find the class of the filter that a config names, by its ``type``.

    The lookup loads the collision package's plugins first, which import the filters
    written for one collision family, and the plugins that are not Neurde's.

    Args:
        config: A ``filter:`` block.

    Returns:
        The registered class.

    Raises:
        ValueError: If no filter is registered under the type. The message lists the
            registered types.
    """
    ensure_package_plugins("neurde.solver.lbm.collisions")
    cls = FILTER_REGISTRY.get(config.type)
    if cls is None:
        raise ValueError(
            unknown_tag_message("filter type", config.type, list_filter_types())
        )
    return cls


def build_filter(
    config: FilterConfigBase, *, collision: BaseCollision[Any]
) -> BaseFilter[Any]:
    """
    Build the filter that a config names, for *collision*.

    Args:
        config: A ``filter:`` block.
        collision: The collision the filter serves.

    Returns:
        The filter.
    """
    return filter_class(config)(config, collision=collision)


# The general filters register as the package is imported, so a registry that a caller
# reads is full (neurde/config/plugins.py).
from neurde.solver.lbm.collisions.filters import plugins as _plugins  # noqa: E402, F401
