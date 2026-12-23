# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define BaseFilter, the interface of a filter of the cells a collision computes.

A collision holds at most one filter (``BaseCollision.filter``), built from the
``filter`` block of its config. The filter returns the cells where the collision computes
what departs from BGK; the collision gives the other cells the value of its type without
computing them. The file imports no collision at run time, so that ``base_collision.py``
can import the filters.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING, Any, ClassVar

from torch import Tensor

from neurde.config.collisions.filters.base_filter import FilterConfigBase
from neurde.fields.variables.reads import ReadsVariables

if TYPE_CHECKING:
    from neurde.fields import Fields
    from neurde.solver.lbm.collisions.common.base_collision import BaseCollision


STEP_OUTPUTS = frozenset({"momentum_time_scale"})
"""What the collide step writes after the collision, which a filter cannot read."""


class BaseFilter[ConfigT: FilterConfigBase](ReadsVariables):
    """
    Select the cells where a collision departs from BGK.

    A filter is built once per collision and holds no tensor, so it adds nothing to a
    state dict and needs no cast or device move. It reads populations, observables and
    mesoscopic variables of the carrier. It reads nothing that its collision or the
    collide step writes (:meth:`refuse_collision_outputs`): the mask is computed before
    the collision writes, so such a read would see the last step's value in a run and
    nothing in a batch trained alone. A filter lists in ``reads`` the observables and
    mesoscopic variables it reads, which join its collision's.

    Args:
        config: The filter's ``filter:`` block.
        collision: The collision the filter serves. The filter keeps no reference to it.
    """

    applies_to: ClassVar[type[BaseCollision[Any]] | None] = None
    """
    The collision family that a collision-specific filter is written for, or ``None``
    for every family. ``BaseCollision.check_filter`` refuses the filter on another one.
    """

    config: ConfigT

    def __init__(self, config: ConfigT, *, collision: BaseCollision[Any]) -> None:
        del collision
        self.config = config

    def refuse_collision_outputs(
        self, read: Iterable[str], collision: BaseCollision[Any]
    ) -> None:
        """
        Refuse a read of what the collision or the collide step writes.

        That is a variable that the collision declares in its ``variables`` (its scale,
        for example), a collided population ``<label>_collided``, and the
        ``momentum_time_scale`` that the collide step writes after the collision.

        Args:
            read: The names the filter reads.
            collision: The collision the filter serves.

        Raises:
            ValueError: If the filter reads any of them.
        """
        written = STEP_OUTPUTS | {
            spec.name for spec in type(collision).variables(collision.context.grid.D)
        }
        refused = sorted(
            name for name in read if name in written or name.endswith("_collided")
        )
        if refused:
            raise ValueError(
                f"the {self.config.type!r} filter reads {refused}, which the "
                f"{type(collision).__name__} collision or the collide step writes "
                "after the filter has selected its cells: a filter reads the "
                "populations, observables and mesoscopic variables the collision reads"
            )

    def mask(self, fields: Fields, collision: BaseCollision[Any]) -> Tensor:
        """
        Return the cells inside the filter.

        Args:
            fields: The carrier, in the solver's units.
            collision: The collision the filter serves, the host of a calculator.

        Returns:
            A boolean tensor that broadcasts to ``(batch, 1, *grid)``, on the collision's
            device.

        Raises:
            NotImplementedError: Always. A filter overrides the method.
        """
        raise NotImplementedError
